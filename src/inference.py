"""
inference.py - Real-Time Driver Drowsiness Detection (MediaPipe EAR + ONNX/PyTorch CNN).

Simplified Version 2 Pipeline:
1. MediaPipe Face Landmarker detects the driver's face and extracts eye landmarks
   (blendshapes and facial transformation matrices are disabled).
2. Calculates Eye Aspect Ratio (EAR) from the 6-point eye contours.
3. Crops the face region (+8% margin) and runs ONNX CNN inference via OpenCV DNN
   (with PyTorch fallback if ONNX is unavailable).
4. Combines both signals with simple OR logic:
     eyes_closed = ear < ear_threshold
     cnn_drowsy  = drowsy_probability >= cnn_threshold
     is_drowsy   = eyes_closed or cnn_drowsy
5. Applies a temporal debounce counter (default: 15 frames) and triggers a
   non-blocking audio alarm (`AlarmManager`).

Author: Driver Drowsiness Detection System
"""

import os
import sys
import time
from typing import Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import torch
import torch.nn.functional as F

from src.model import DrowsinessCNN
from src.utils import (
    AlarmManager,
    compute_eye_aspect_ratio,
    draw_detection_hud,
    preprocess_roi,
)


# 6-point EAR landmark indices in MediaPipe's 478-point Face Landmarker
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]


class DrowsinessDetector:
    """
    Real-Time Driver Drowsiness Detector combining MediaPipe EAR
    and ONNX/PyTorch CNN classification.
    """

    def __init__(
        self,
        onnx_path: str = "models/drowsiness_cnn.onnx",
        model_path: str = "models/best_model.pth",
        landmarker_path: str = "models/face_landmarker.task",
        alarm_threshold: int = 15,
        ear_threshold: float = 0.21,
        cnn_threshold: float = 0.85,
        alarm_sound_path: str = "outputs/alert.wav",
        prefer_onnx: bool = True,
        device: str = None,
    ):
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.alarm_threshold = alarm_threshold
        self.ear_threshold = ear_threshold
        self.cnn_threshold = cnn_threshold

        self.drowsy_counter = 0
        self.alarm_active = False

        # 1. Initialize MediaPipe Face Landmarker (landmarks only; no blendshapes/matrices)
        if not os.path.exists(landmarker_path):
            raise FileNotFoundError(f"MediaPipe Face Landmarker model not found at '{landmarker_path}'.")

        base_options = mp_python.BaseOptions(model_asset_path=landmarker_path)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        print(f"[INFO] Loaded MediaPipe Face Landmarker: '{landmarker_path}'")

        # 2. Load CNN model (OpenCV DNN ONNX preferred, PyTorch fallback)
        self.net = None
        self.model = None
        self.cnn_backend = "PyTorch"

        if prefer_onnx and os.path.exists(onnx_path):
            try:
                self.net = cv2.dnn.readNetFromONNX(onnx_path)
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                self.cnn_backend = "ONNX"
                print(f"[INFO] Loaded ONNX CNN model: '{onnx_path}'")
            except Exception as e:
                print(f"[WARNING] Failed to load ONNX ({e}). Falling back to PyTorch.")
                self.net = None

        if self.net is None:
            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    f"Neither ONNX ('{onnx_path}') nor PyTorch checkpoint ('{model_path}') could be loaded."
                )
            self.model = DrowsinessCNN(num_classes=2).to(self.device)
            checkpoint = torch.load(model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model.load_state_dict(checkpoint)
            self.model.eval()
            self.cnn_backend = "PyTorch"
            print(f"[INFO] Loaded PyTorch CNN checkpoint: '{model_path}'")

        self.backend_name = f"MP+{self.cnn_backend}"
        self.alarm_manager = AlarmManager(wav_path=alarm_sound_path)

    def _predict_cnn_face(self, face_bgr: np.ndarray) -> Tuple[float, float]:
        """Returns (alert_probability, drowsy_probability) from the ONNX or PyTorch CNN."""
        if face_bgr is None or face_bgr.size == 0:
            return 0.5, 0.5

        if self.net is not None:
            gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY) if len(face_bgr.shape) == 3 else face_bgr
            resized = cv2.resize(gray, (80, 80), interpolation=cv2.INTER_AREA)
            blob = cv2.dnn.blobFromImage(
                resized, scalefactor=1.0 / 127.5, size=(80, 80), mean=(127.5,), swapRB=False, crop=False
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

    def _crop_face_box(self, frame: np.ndarray, box: Tuple[int, int, int, int], margin: float = 0.08) -> np.ndarray:
        """Crops the detected face bounding box with a small margin matching DDD framing."""
        h_img, w_img = frame.shape[:2]
        fx, fy, fw, fh = box
        px, py = int(fw * margin), int(fh * margin)
        x1, y1 = max(0, fx - px), max(0, fy - py)
        x2, y2 = min(w_img, fx + fw + px), min(h_img, fy + fh + py)
        return frame[y1:y2, x1:x2]

    def _evaluate_cues(self, ear: float, drowsy_probability: float) -> Tuple[bool, str]:
        """
        Simple OR-based hybrid decision logic combining EAR and CNN probability.
        Returns (is_drowsy, reason_text).
        """
        eyes_closed = ear < self.ear_threshold
        cnn_drowsy = drowsy_probability >= self.cnn_threshold
        is_drowsy = eyes_closed or cnn_drowsy

        if eyes_closed and cnn_drowsy:
            reason = "Eyes Closed + CNN Detection"
        elif eyes_closed:
            reason = "Eyes Closed"
        elif cnn_drowsy:
            reason = "CNN Detection"
        else:
            reason = ""
        return is_drowsy, reason

    def _update_counter_and_alarm(self, is_drowsy: Optional[bool]):
        """
        Updates the temporal debounce counter and triggers/stops the audio alarm.
        - Drowsy frame: +1 (capped at alarm_threshold so recovery responds cleanly)
        - Alert frame: -4 (clamped at 0)
        - No face (None): -4 (stops accumulating drowsiness and clears alarm)
        """
        if is_drowsy is True:
            self.drowsy_counter = min(self.drowsy_counter + 1, self.alarm_threshold)
        else:
            self.drowsy_counter = max(0, self.drowsy_counter - 4)

        if self.drowsy_counter >= self.alarm_threshold:
            self.alarm_active = True
            self.alarm_manager.trigger()
        else:
            self.alarm_active = False
            self.alarm_manager.stop()

    def process_frame(self, frame: np.ndarray):
        """
        Analyzes one BGR frame and returns:
          (state, reason, confidence, face_box, ear, cnn_drowsy_prob, eye_contours)
        """
        h_img, w_img = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect(mp_img)

        if not res.face_landmarks:
            self._update_counter_and_alarm(None)
            return "No Face Detected", "", 0.0, None, None, None, None

        lms = res.face_landmarks[0]
        xs = [lm.x * w_img for lm in lms]
        ys = [lm.y * h_img for lm in lms]
        x1, y1 = max(0, int(min(xs))), max(0, int(min(ys)))
        x2, y2 = min(w_img, int(max(xs))), min(h_img, int(max(ys)))
        fw, fh = max(x2 - x1, 1), max(y2 - y1, 1)
        face_box = (x1, y1, fw, fh)

        # Eye contours & EAR
        left_pts = np.array([(lms[i].x * w_img, lms[i].y * h_img) for i in LEFT_EYE_IDX])
        right_pts = np.array([(lms[i].x * w_img, lms[i].y * h_img) for i in RIGHT_EYE_IDX])
        ear = 0.5 * (compute_eye_aspect_ratio(left_pts) + compute_eye_aspect_ratio(right_pts))

        # CNN inference on aligned face crop
        face_crop = self._crop_face_box(frame, face_box, margin=0.08)
        alert_prob, drowsy_prob = self._predict_cnn_face(face_crop)

        is_drowsy, reason = self._evaluate_cues(ear, drowsy_prob)
        self._update_counter_and_alarm(is_drowsy)

        if is_drowsy:
            state = "Drowsy"
            confidence = float(drowsy_prob if drowsy_prob >= self.cnn_threshold else max(0.75, 1.0 - ear))
        else:
            state = "Alert"
            confidence = float(alert_prob)

        return state, reason, confidence, face_box, ear, drowsy_prob, [left_pts, right_pts]

    def run_webcam(self, video_source=0, display: bool = True, save_video: Optional[str] = None):
        """Runs the live detection loop on a webcam or video file."""
        if isinstance(video_source, str) and video_source.isdigit():
            video_source = int(video_source)

        print("\n" + "=" * 70)
        print(f"Real-Time Drowsiness Detection | Source: {video_source} | Engine: {self.backend_name}")
        print(f"Thresholds -> Alarm: {self.alarm_threshold} frames | EAR: < {self.ear_threshold:.2f} | CNN: >= {self.cnn_threshold:.2f}")
        print("Press 'q' or 'ESC' to quit.")
        print("=" * 70)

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
        total_frames, drowsy_frames, alarm_triggers = 0, 0, 0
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

                state, reason, conf, face_box, ear, cnn_prob, eye_contours = self.process_frame(frame)
                if state == "Drowsy":
                    drowsy_frames += 1
                if self.alarm_active and not was_alarm:
                    alarm_triggers += 1
                was_alarm = self.alarm_active

                annotated = draw_detection_hud(
                    frame=frame,
                    face_box=face_box,
                    state=state,
                    reason=reason,
                    confidence=conf,
                    drowsy_counter=self.drowsy_counter,
                    alarm_threshold=self.alarm_threshold,
                    alarm_active=self.alarm_active,
                    fps=avg_fps,
                    ear=ear,
                    cnn_drowsy_prob=cnn_prob,
                    eye_contours=eye_contours,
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
            self.alarm_manager.stop()
            cap.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
            print("\n" + "-" * 55)
            print(f"Session Summary: {total_frames} frames | {drowsy_frames} drowsy frames | {alarm_triggers} alarm triggers")
            print("-" * 55)

    def close(self):
        """Releases alarm and MediaPipe resources cleanly."""
        self.alarm_manager.stop()
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

    def _run_simulation(self):
        """
        Headless verification covering:
        1. Missing-face handling ("No Face Detected")
        2. Hybrid OR decision logic (EAR vs CNN)
        3. Blink suppression vs persistent drowsiness alarm activation
        4. Alert-frame counter decay and immediate alarm stop
        """
        print("[INFO] Running simplified Version 2 headless simulation...")

        # 1. Missing-face frames
        blank_frame = np.full((480, 640, 3), 150, dtype=np.uint8)
        for i in range(3):
            t0 = time.perf_counter()
            state, reason, conf, *_ = self.process_frame(blank_frame)
            ms = (time.perf_counter() - t0) * 1000.0
            assert state == "No Face Detected", f"Expected 'No Face Detected', got {state}"
            print(f"  No-Face Frame {i + 1:02d}: State={state} | Counter={self.drowsy_counter} | Latency={ms:.2f}ms")

        # 2. Hybrid OR logic + temporal debounce verification
        assert self._evaluate_cues(0.30, 0.10) == (False, "")
        assert self._evaluate_cues(0.18, 0.10) == (True, "Eyes Closed")
        assert self._evaluate_cues(0.30, 0.90) == (True, "CNN Detection")
        assert self._evaluate_cues(0.18, 0.90) == (True, "Eyes Closed + CNN Detection")

        # Quick blink (4 drowsy frames < 15 threshold) should NOT trigger alarm
        self.drowsy_counter = 0
        for _ in range(4):
            self._update_counter_and_alarm(True)
        assert not self.alarm_active and self.drowsy_counter == 4

        # Persistent drowsiness reaches threshold and activates alarm
        for _ in range(self.alarm_threshold):
            self._update_counter_and_alarm(True)
        assert self.alarm_active and self.drowsy_counter == self.alarm_threshold

        # Alert frame reduces counter by 4 and stops alarm immediately
        self._update_counter_and_alarm(False)
        assert not self.alarm_active and self.drowsy_counter == self.alarm_threshold - 4
        print("  Hybrid OR logic & temporal counter checks: PASSED")
        print("[INFO] Simulation test passed.")


if __name__ == "__main__":
    detector = DrowsinessDetector()
    try:
        detector._run_simulation()
    finally:
        detector.close()
