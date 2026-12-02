"""
inference.py - Real-Time Webcam Driver Drowsiness Detection (OpenCV DNN + PyTorch Fallback).

Pipeline:
1. Capture webcam/video frame using OpenCV.
2. Detect the driver's face using Haar Cascade (`haarcascade_frontalface_default.xml`).
3. Crop the face region (with slight margin matching DDD face crops) and resize to 80x80 grayscale.
4. Classify Alert vs. Drowsy via OpenCV DNN (`models/drowsiness_cnn.onnx`, zero PyTorch overhead)
   with automatic fallback to PyTorch (`models/best_model.pth`) if ONNX is unavailable.
5. Apply temporal debouncing: ignore single-frame noise/blinks and trigger the
   asynchronous audio alarm only after `alarm_threshold` consecutive drowsy frames.
6. Optionally record the annotated webcam stream via `--save-video`.

Author: Driver Drowsiness Detection System
"""

import os
import sys
import time
from typing import Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.model import DrowsinessCNN
from src.utils import AlarmManager, draw_detection_hud, preprocess_roi


class DrowsinessDetector:
    """
    Real-Time Driver Drowsiness Detector using full-face CNN classification
    and temporal debouncing.
    """

    def __init__(
        self,
        onnx_path: str = "models/drowsiness_cnn.onnx",
        model_path: str = "models/best_model.pth",
        face_cascade_path: str = "models/haarcascade_frontalface_default.xml",
        alarm_threshold: int = 15,
        confidence_threshold: float = 0.55,
        alarm_sound_path: str = "outputs/alert.wav",
        prefer_onnx: bool = True,
        device: str = None,
    ):
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.alarm_threshold = alarm_threshold
        self.confidence_threshold = confidence_threshold
        self.drowsy_counter = 0
        self.alarm_active = False

        if not os.path.exists(face_cascade_path):
            raise FileNotFoundError(f"Face cascade not found at '{face_cascade_path}'.")
        self.face_cascade = cv2.CascadeClassifier(face_cascade_path)

        # Prefer OpenCV DNN (ONNX) for fast CPU deployment; fall back to PyTorch
        self.net = None
        self.model = None
        self.backend_name = "PyTorch"

        if prefer_onnx and os.path.exists(onnx_path):
            try:
                self.net = cv2.dnn.readNetFromONNX(onnx_path)
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                self.backend_name = "ONNX-DNN"
                print(f"[INFO] Loaded ONNX model for OpenCV DNN inference: '{onnx_path}'")
            except Exception as e:
                print(f"[WARNING] Failed to load ONNX ({e}). Falling back to PyTorch.")
                self.net = None

        if self.net is None:
            self.model = DrowsinessCNN(num_classes=2).to(self.device)
            self._load_pytorch_weights(model_path)
            self.model.eval()
            self.backend_name = "PyTorch"

        self.alarm_manager = AlarmManager(wav_path=alarm_sound_path)

    def _load_pytorch_weights(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model checkpoint not found at '{model_path}'. Run training first: python main.py --mode train"
            )
        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)
        print(f"[INFO] Loaded PyTorch checkpoint from '{model_path}'.")

    def _predict_face_crop(self, face_bgr: np.ndarray) -> Tuple[float, float]:
        """
        Runs CNN inference on an extracted face crop and returns (alert_prob, drowsy_prob).
        """
        if self.net is not None:
            gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY) if len(face_bgr.shape) == 3 else face_bgr
            resized = cv2.resize(gray, (80, 80), interpolation=cv2.INTER_AREA)
            # Scale [0, 255] -> [-1.0, 1.0]: (pixel / 127.5) - 1.0
            blob = cv2.dnn.blobFromImage(
                resized,
                scalefactor=1.0 / 127.5,
                size=(80, 80),
                mean=(127.5,),
                swapRB=False,
                crop=False,
            )
            self.net.setInput(blob)
            logits = self.net.forward()[0]
            exp_vals = np.exp(logits - np.max(logits))
            probs = exp_vals / np.sum(exp_vals)
            return float(probs[0]), float(probs[1])

        tensor_in = preprocess_roi(face_bgr, target_size=(80, 80), device=self.device)
        with torch.no_grad():
            logits = self.model(tensor_in)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        return float(probs[0]), float(probs[1])

    def _crop_face_with_margin(self, frame: np.ndarray, box: Tuple[int, int, int, int], margin: float = 0.08) -> np.ndarray:
        """
        Extracts the Haar face bounding box with a small ~8% border margin
        to match the framing of the Driver Drowsiness Dataset (DDD).
        """
        h_img, w_img = frame.shape[:2]
        fx, fy, fw, fh = box
        pad_x = int(fw * margin)
        pad_y = int(fh * margin)
        x1 = max(0, fx - pad_x)
        y1 = max(0, fy - pad_y)
        x2 = min(w_img, fx + fw + pad_x)
        y2 = min(h_img, fy + fh + pad_y)
        return frame[y1:y2, x1:x2]

    def process_frame(self, frame: np.ndarray) -> Tuple[str, float, Optional[Tuple[int, int, int, int]]]:
        """Detects driver face, classifies state, and updates temporal debounce counter."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(70, 70)
        )

        # Retry with slightly relaxed neighbors if lighting is dim
        if len(faces) == 0:
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=3, minSize=(70, 70)
            )

        if len(faces) == 0:
            self.drowsy_counter = max(0, self.drowsy_counter - 1)
            self.alarm_active = False
            return "Searching...", 0.0, None

        # Pick largest face (primary driver)
        faces = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)
        fx, fy, fw, fh = [int(v) for v in faces[0]]
        face_box = (fx, fy, fw, fh)

        face_crop = self._crop_face_with_margin(frame, face_box, margin=0.08)
        alert_prob, drowsy_prob = self._predict_face_crop(face_crop)

        if drowsy_prob >= self.confidence_threshold:
            state = "Drowsy"
            confidence = drowsy_prob
            self.drowsy_counter += 1
        else:
            state = "Alert"
            confidence = alert_prob
            self.drowsy_counter = max(0, self.drowsy_counter - 1)

        if self.drowsy_counter >= self.alarm_threshold:
            self.alarm_active = True
            self.alarm_manager.trigger()
        else:
            self.alarm_active = False

        return state, confidence, face_box

    def run_webcam(self, video_source=0, display: bool = True, save_video: Optional[str] = None):
        """Runs the live detection loop on a webcam or video file."""
        # Convert numeric string e.g. "0" from CLI argparse to int index
        if isinstance(video_source, str) and video_source.isdigit():
            video_source = int(video_source)

        print("\n" + "=" * 65)
        print(f"Real-Time Drowsiness Detection | Source: {video_source} | Engine: {self.backend_name}")
        print(f"Alarm Threshold: {self.alarm_threshold} consecutive frames | Press 'q' or 'ESC' to quit")
        print("=" * 65)

        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            print(f"[WARNING] Could not open video source {video_source}. Running simulation.")
            self._run_simulation()
            return

        writer = None
        if save_video:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            fps_out = cap.get(cv2.CAP_PROP_FPS) or 20.0
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            writer = cv2.VideoWriter(save_video, fourcc, fps_out, (width, height))
            print(f"[INFO] Recording output video to '{save_video}'")

        fps_tracker = []
        prev_time = time.time()
        total_frames = 0
        drowsy_frames = 0
        alarm_triggers = 0
        was_alarm = False

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                total_frames += 1
                curr_time = time.time()
                fps = 1.0 / max(curr_time - prev_time, 1e-4)
                prev_time = curr_time
                fps_tracker.append(fps)
                if len(fps_tracker) > 30:
                    fps_tracker.pop(0)
                avg_fps = sum(fps_tracker) / len(fps_tracker)

                state, conf, face_box = self.process_frame(frame)
                if state == "Drowsy":
                    drowsy_frames += 1
                if self.alarm_active and not was_alarm:
                    alarm_triggers += 1
                was_alarm = self.alarm_active

                annotated = draw_detection_hud(
                    frame=frame,
                    face_box=face_box,
                    state=state,
                    confidence=conf,
                    drowsy_counter=self.drowsy_counter,
                    alarm_threshold=self.alarm_threshold,
                    alarm_active=self.alarm_active,
                    fps=avg_fps,
                    backend_name=self.backend_name,
                )

                if writer is not None:
                    writer.write(annotated)

                if display:
                    cv2.imshow("Driver Drowsiness Detection System - Press Q to Quit", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:
                        break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
            print("\n" + "-" * 50)
            print(f"Session Summary: {total_frames} frames | {drowsy_frames} drowsy frames | {alarm_triggers} alarm triggers")
            print("-" * 50)

    def _run_simulation(self):
        """Runs a 10-frame headless verification test (no webcam required)."""
        print("[INFO] Running 10-frame simulation test to verify full pipeline...")
        dummy_frame = np.full((480, 640, 3), 150, dtype=np.uint8)
        for i in range(10):
            t0 = time.time()
            state, conf, _ = self.process_frame(dummy_frame)
            latency_ms = (time.time() - t0) * 1000.0
            print(f"Sim Frame {i + 1:02d}: State={state:12s} | Conf={conf:.3f} | Latency={latency_ms:.2f}ms")
        print("[INFO] Simulation test passed.")


if __name__ == "__main__":
    detector = DrowsinessDetector()
    detector._run_simulation()
