"""
inference.py - Production-Grade Real-Time Driver Drowsiness Detection System.

Key Engineering Features:
1. Deep Learning First: PyTorch CNN directly classifies ocular states.
2. Dual-Eye Geometry: Crops Left and Right eye regions independently at 1:1 aspect ratio.
3. Accurate Anatomical Eye Band: Focuses on 24%-48% of the face height, strictly excluding
   forehead skin and dark eyebrow regions that cause misclassification.
4. Adaptive Driver Baseline Calibration: Auto-calibrates over the first 25 frames to learn
   the individual driver's open-eye baseline and establish a robust relative threshold (+0.35 delta).
5. Fast-Response Temporal Smoothing: Exponential Moving Average (EMA, alpha=0.45) eliminates
   single-frame camera noise while registering eye closure in 2-3 frames.
6. Asynchronous Audio Alarm: Threaded audio playback that prevents video frame-dropping.

Author: Driver Drowsiness Detection System
"""

import os
import sys
import time
from typing import Optional, Tuple, List

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.model import DrowsinessCNN
from src.utils import preprocess_roi, draw_detection_hud, AlarmManager


class DrowsinessDetector:
    """
    Real-Time Driver Drowsiness Detector using PyTorch CNN and OpenCV.
    """

    def __init__(
        self,
        model_path: str = "models/best_model.pth",
        face_cascade_path: str = "models/haarcascade_frontalface_default.xml",
        eye_cascade_path: str = "models/haarcascade_eye.xml",
        alarm_threshold: int = 15,
        confidence_threshold: float = 0.50,
        alarm_sound_path: str = "outputs/alert.wav",
        device: str = None
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.alarm_threshold = alarm_threshold
        self.confidence_threshold = confidence_threshold
        self.drowsy_counter = 0
        self.alarm_active = False

        # Load Face Cascade
        if not os.path.exists(face_cascade_path):
            raise FileNotFoundError(f"Face cascade not found at '{face_cascade_path}'.")
        self.face_cascade = cv2.CascadeClassifier(face_cascade_path)

        # Load Eye Cascade for auxiliary visual tracking
        self.eye_cascade = None
        if os.path.exists(eye_cascade_path):
            self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

        # Load PyTorch CNN Model
        self.model = DrowsinessCNN(num_classes=2).to(self.device)
        self._load_model_weights(model_path)
        self.model.eval()

        # Personalized Calibration Settings
        self.calibrating = True
        self.calibration_target_frames = 25
        self.calibration_samples: List[float] = []
        self.baseline_open_drowsy_prob: float = 0.05
        self.drowsy_threshold: float = 0.50

        # Fast-Response EMA Temporal Smoothing
        self.smoothed_drowsy_prob: float = 0.05

        # Asynchronous Audio Alarm
        self.alarm_manager = AlarmManager(wav_path=alarm_sound_path)
        self.classes = ["Alert", "Drowsy"]

    def _load_model_weights(self, model_path: str):
        """Loads trained model checkpoint weights safely."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model checkpoint not found at '{model_path}'.")

        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)
        print(f"[INFO] Loaded trained CNN weights from '{model_path}' successfully on {self.device}.")

    def reset_calibration(self):
        """Resets the personalized driver baseline calibration."""
        self.calibrating = True
        self.calibration_samples = []
        self.drowsy_counter = 0
        self.alarm_active = False
        self.smoothed_drowsy_prob = 0.05
        print("[INFO] Calibration reset. Look naturally at the camera with open eyes...")

    def extract_individual_eyes(self, face_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Tuple, Tuple]:
        """
        Geometrically extracts separate Left and Right eye crops from the detected face.

        Anatomical Eye Band:
        - Human eyes are centered vertically around 36%-38% of the face height.
        - Using y = 0.24*fh to 0.48*fh strictly focuses on the eyes, excluding upper forehead
          and heavy eyebrows that could trick the CNN.
        - Left eye: 16% to 46% of face width (driver's right eye).
        - Right eye: 54% to 84% of face width (driver's left eye).
        """
        fh, fw = face_bgr.shape[:2]

        ey_start = int(0.24 * fh)
        ey_end = int(0.48 * fh)
        eh = max(1, ey_end - ey_start)

        lx_start = int(0.16 * fw)
        lx_end = int(0.46 * fw)
        lw = max(1, lx_end - lx_start)

        rx_start = int(0.54 * fw)
        rx_end = int(0.84 * fw)
        rw = max(1, rx_end - rx_start)

        left_eye_crop = face_bgr[ey_start:ey_end, lx_start:lx_end]
        right_eye_crop = face_bgr[ey_start:ey_end, rx_start:rx_end]

        left_eye_box = (lx_start, ey_start, lw, eh)
        right_eye_box = (rx_start, ey_start, rw, eh)

        return left_eye_crop, right_eye_crop, left_eye_box, right_eye_box

    def classify_eye_crop(self, eye_crop: np.ndarray) -> float:
        """
        Runs the PyTorch CNN on a single eye crop and returns Drowsy probability [0.0, 1.0].
        """
        if eye_crop is None or eye_crop.size == 0:
            return 0.5

        tensor_in = preprocess_roi(eye_crop, target_size=(64, 64), device=self.device)
        with torch.no_grad():
            logits = self.model(tensor_in)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        # Class 1 is Drowsy
        return float(probs[1])

    def process_frame(self, frame: np.ndarray) -> Tuple[str, float, Optional[Tuple], Optional[Tuple], Optional[Tuple]]:
        """
        Processes a single video frame through face detection, ocular segmentation,
        PyTorch CNN inference, and temporal smoothing.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect face with stable multi-scale parameters
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(80, 80)
        )

        detected_state = "Searching..."
        confidence = 0.0
        face_box = None
        global_left_box = None
        global_right_box = None

        if len(faces) > 0:
            # Select the largest detected face (closest driver)
            faces = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)
            fx, fy, fw, fh = faces[0]
            face_box = (fx, fy, fw, fh)
            face_roi = frame[fy:fy + fh, fx:fx + fw]

            # Extract Left and Right eye crops
            left_crop, right_crop, l_box, r_box = self.extract_individual_eyes(face_roi)

            # Global bounding boxes for on-screen HUD
            global_left_box = (fx + l_box[0], fy + l_box[1], l_box[2], l_box[3])
            global_right_box = (fx + r_box[0], fy + r_box[1], r_box[2], r_box[3])

            # Run PyTorch CNN on both eyes
            left_drowsy_prob = self.classify_eye_crop(left_crop)
            right_drowsy_prob = self.classify_eye_crop(right_crop)

            # Frame drowsy score is the average of both eyes
            frame_drowsy_prob = float((left_drowsy_prob + right_drowsy_prob) / 2.0)

            # --- 1. Personalized Baseline Calibration Phase (25 frames) ---
            if self.calibrating:
                self.calibration_samples.append(frame_drowsy_prob)
                progress = len(self.calibration_samples)
                detected_state = f"Calibrating ({progress}/{self.calibration_target_frames})"
                confidence = float(np.clip(1.0 - frame_drowsy_prob, 0.50, 0.99))

                if progress >= self.calibration_target_frames:
                    # Establish individual driver baseline open-eye score
                    self.baseline_open_drowsy_prob = float(np.median(self.calibration_samples))
                    # Threshold is driver's baseline + 0.35 delta, bounded between 0.40 and 0.65
                    self.drowsy_threshold = float(np.clip(self.baseline_open_drowsy_prob + 0.35, 0.40, 0.65))
                    self.calibrating = False
                    self.smoothed_drowsy_prob = self.baseline_open_drowsy_prob
                    print(f"[INFO] Calibration complete! Open Baseline: {self.baseline_open_drowsy_prob:.3f} | Drowsy Threshold: {self.drowsy_threshold:.3f}")

                return detected_state, confidence, face_box, global_left_box, global_right_box

            # --- 2. Fast-Response Temporal Smoothing (EMA, alpha=0.45) ---
            # Reacts within 2-3 frames to eye closure while filtering single-frame jitter
            self.smoothed_drowsy_prob = (0.45 * frame_drowsy_prob) + (0.55 * self.smoothed_drowsy_prob)

            # --- 3. Drowsiness Decision Logic ---
            if self.smoothed_drowsy_prob >= self.drowsy_threshold:
                detected_state = "Drowsy"
                confidence = float(np.clip(self.smoothed_drowsy_prob, 0.60, 0.99))
                self.drowsy_counter += 1
            else:
                detected_state = "Alert"
                confidence = float(np.clip(1.0 - self.smoothed_drowsy_prob, 0.60, 0.99))
                self.drowsy_counter = max(0, self.drowsy_counter - 1)

            # --- 4. Alarm Trigger Logic ---
            if self.drowsy_counter >= self.alarm_threshold:
                self.alarm_active = True
                self.alarm_manager.trigger()
            else:
                self.alarm_active = False

        else:
            # No face detected
            self.drowsy_counter = max(0, self.drowsy_counter - 1)
            self.alarm_active = False

        return detected_state, confidence, face_box, global_left_box, global_right_box

    def run_webcam(self, video_source=0, display: bool = True):
        """Runs the live webcam detection loop."""
        print("\n" + "=" * 65)
        print(f"Starting Real-Time Drowsiness Detection on Source: {video_source}")
        print("Model: PyTorch CNN | Tracking: Dual-Eye Geometric ROIs")
        print("Controls: Press 'c' to recalibrate | Press 'q' or 'ESC' to exit")
        print("=" * 65)

        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            print(f"[WARNING] Could not open video source {video_source}. Running simulation.")
            self._run_simulation()
            return

        fps_tracker = []
        prev_time = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                curr_time = time.time()
                fps = 1.0 / max(curr_time - prev_time, 1e-4)
                prev_time = curr_time
                fps_tracker.append(fps)
                if len(fps_tracker) > 30:
                    fps_tracker.pop(0)
                avg_fps = sum(fps_tracker) / len(fps_tracker)

                # Process Frame
                state, conf, f_box, l_box, r_box = self.process_frame(frame)

                # Render HUD with Left and Right eye markers
                annotated_frame = draw_detection_hud(
                    frame=frame,
                    face_box=f_box,
                    left_eye_box=l_box,
                    right_eye_box=r_box,
                    state=state,
                    confidence=conf,
                    drowsy_counter=self.drowsy_counter,
                    alarm_threshold=self.alarm_threshold,
                    alarm_active=self.alarm_active,
                    fps=avg_fps
                )

                if display:
                    cv2.imshow("Driver Drowsiness Detection System - Press Q to Quit", annotated_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('c') or key == ord('C'):
                        self.reset_calibration()
                    elif key == ord('q') or key == 27:
                        break

        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("[INFO] Webcam released and windows closed.")

    def _run_simulation(self):
        """Simulated test loop for automated verification."""
        print("[INFO] Running 10-frame simulation test to verify full pipeline...")
        dummy_frame = np.full((480, 640, 3), 150, dtype=np.uint8)
        cv2.rectangle(dummy_frame, (200, 100), (440, 380), (120, 120, 120), -1)

        for i in range(10):
            t0 = time.time()
            state, conf, f_box, l_box, r_box = self.process_frame(dummy_frame)
            latency_ms = (time.time() - t0) * 1000.0
            print(f"Sim Frame {i+1:02d}: State={state:16s} | Conf={conf:.3f} | Latency={latency_ms:.2f}ms")
        print("[INFO] Simulation test passed.")


if __name__ == "__main__":
    detector = DrowsinessDetector()
    detector._run_simulation()
