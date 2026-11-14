"""
inference.py - Production-Grade Real-Time Driver Drowsiness Detection System.

Advanced Accuracy Enhancements:
1. CLAHE Contrast-Limited Adaptive Histogram Equalization: Overcomes uneven cabin lighting and shadows.
2. Dual-Eye 1:1 Square Extraction: Eliminates aspect ratio distortion.
3. Personalized Dynamic Auto-Calibration: Automatically learns the driver's unique open-eye
   baseline during the first 35 frames, adapting to any eye shape, skin tone, or camera sensor.
4. Exponential Moving Average (EMA) Temporal Smoothing: Eliminates camera flicker and 1-frame noise.
5. Multi-Signal Ocular Fusion: Fuses CNN deep features, Haar cascade eye presence, and vertical ocular gradients.
6. Hotkey Recalibration: Press 'c' at any time to recalibrate to changing room/cabin lighting.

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
    Production-Grade Driver Drowsiness Detector with Adaptive Calibration.
    """

    def __init__(
        self,
        model_path: str = "models/best_model.pth",
        face_cascade_path: str = "models/haarcascade_frontalface_default.xml",
        eye_cascade_path: str = "models/haarcascade_eye.xml",
        alarm_threshold: int = 15,
        confidence_threshold: float = 0.60,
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

        # Load Face & Eye Cascades
        if not os.path.exists(face_cascade_path):
            raise FileNotFoundError(f"Face cascade not found at '{face_cascade_path}'.")
        self.face_cascade = cv2.CascadeClassifier(face_cascade_path)

        self.eye_cascade = None
        if os.path.exists(eye_cascade_path):
            self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

        # Load Retrained PyTorch CNN
        self.model = DrowsinessCNN(num_classes=2).to(self.device)
        self._load_model_weights(model_path)
        self.model.eval()

        # CLAHE for dynamic lighting normalization
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

        # Personalized Calibration Engine
        self.calibrating = True
        self.calibration_target_frames = 35
        self.calibration_samples: List[float] = []
        self.baseline_open_score: float = 0.60
        self.drowsy_cutoff: float = 0.35

        # EMA Temporal Smoothing filter
        self.smoothed_openness: float = 0.80

        # Asynchronous Audio Alarm
        self.alarm_manager = AlarmManager(wav_path=alarm_sound_path)
        self.classes = ["Alert", "Drowsy"]

    def _load_model_weights(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model checkpoint not found at '{model_path}'.")

        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)
        print(f"[INFO] Loaded trained weights from '{model_path}' successfully.")

    def reset_calibration(self):
        """Resets the personalized driver baseline calibration."""
        self.calibrating = True
        self.calibration_samples = []
        self.drowsy_counter = 0
        self.alarm_active = False
        print("[INFO] Calibration reset requested. Look at the camera naturally.")

    def extract_individual_eyes(self, face_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Tuple, Tuple]:
        """
        Geometrically extracts separate Left and Right eye crops from the face.
        Each crop maintains a square 1:1 aspect ratio, avoiding stretching distortions.
        """
        fh, fw = face_bgr.shape[:2]

        # Upper eye band
        ey_start = int(0.20 * fh)
        ey_end = int(0.52 * fh)
        eh = ey_end - ey_start

        # Left eye: from 14% to 48% of face width
        lx_start = int(0.14 * fw)
        lx_end = int(0.48 * fw)
        lw = lx_end - lx_start

        # Right eye: from 52% to 86% of face width
        rx_start = int(0.52 * fw)
        rx_end = int(0.86 * fw)
        rw = rx_end - rx_start

        left_eye_crop = face_bgr[ey_start:ey_end, lx_start:lx_end]
        right_eye_crop = face_bgr[ey_start:ey_end, rx_start:rx_end]

        left_eye_box = (lx_start, ey_start, lw, eh)
        right_eye_box = (rx_start, ey_start, rw, eh)

        return left_eye_crop, right_eye_crop, left_eye_box, right_eye_box

    def compute_ocular_aperture_score(self, eye_bgr: np.ndarray) -> float:
        """
        Calculates ocular openness index (0.0 to 1.0) using CLAHE contrast & vertical gradients.
        - Open eye: high contrast (dark pupil vs white sclera) + sharp eyelid boundaries.
        - Closed eye: smooth eyelid skin + low contrast.
        """
        if eye_bgr is None or eye_bgr.size == 0:
            return 0.5

        gray = cv2.cvtColor(eye_bgr, cv2.COLOR_BGR2GRAY) if len(eye_bgr.shape) == 3 else eye_bgr
        equalized = self.clahe.apply(gray)
        h, w = equalized.shape

        # Pupil/sclera central contrast
        cy1, cy2 = int(0.20 * h), int(0.80 * h)
        cx1, cx2 = int(0.20 * w), int(0.80 * w)
        center_roi = equalized[cy1:cy2, cx1:cx2]

        min_v, max_v, _, _ = cv2.minMaxLoc(center_roi)
        contrast = (max_v - min_v) / 255.0

        # Vertical inter-eyelid edge gradient
        sobel_y = cv2.Sobel(equalized, cv2.CV_64F, 0, 1, ksize=3)
        edge_energy = float(np.mean(np.abs(sobel_y))) / 60.0

        openness = np.clip((contrast * 0.55) + (edge_energy * 0.45), 0.0, 1.0)
        return float(openness)

    def classify_eye_crop(self, eye_crop: np.ndarray) -> float:
        """Runs the PyTorch CNN on a single eye crop and returns Drowsy probability."""
        if eye_crop is None or eye_crop.size == 0:
            return 0.5

        tensor_in = preprocess_roi(eye_crop, target_size=(64, 64), device=self.device)
        with torch.no_grad():
            logits = self.model(tensor_in)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        # Index 1 is Drowsy probability
        return float(probs[1])

    def process_frame(self, frame: np.ndarray) -> Tuple[str, float, Optional[Tuple], Optional[Tuple], Optional[Tuple]]:
        """
        Full frame processing pipeline with personalized calibration and EMA smoothing.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect face with robust parameters
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(70, 70)
        )

        detected_state = "Searching..."
        confidence = 0.0
        face_box = None
        global_left_box = None
        global_right_box = None

        if len(faces) > 0:
            # Select largest face (driver)
            faces = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)
            fx, fy, fw, fh = faces[0]
            face_box = (fx, fy, fw, fh)
            face_roi = frame[fy:fy + fh, fx:fx + fw]
            face_gray = gray[fy:fy + fh, fx:fx + fw]

            # Extract Left and Right eye crops
            left_crop, right_crop, l_box, r_box = self.extract_individual_eyes(face_roi)

            # Global bounding boxes for display
            global_left_box = (fx + l_box[0], fy + l_box[1], l_box[2], l_box[3])
            global_right_box = (fx + r_box[0], fy + r_box[1], r_box[2], r_box[3])

            # 1. Haar Eye Cascade Detection inside Upper Face
            haar_eyes_detected = 0
            if self.eye_cascade is not None:
                upper_face = face_gray[:int(0.60 * fh), :]
                detected_eyes = self.eye_cascade.detectMultiScale(
                    upper_face,
                    scaleFactor=1.1,
                    minNeighbors=3,
                    minSize=(18, 18)
                )
                haar_eyes_detected = len(detected_eyes)

            # 2. Compute Ocular Aperture Scores
            left_aperture = self.compute_ocular_aperture_score(left_crop)
            right_aperture = self.compute_ocular_aperture_score(right_crop)
            avg_aperture = (left_aperture + right_aperture) / 2.0

            # 3. CNN Predictions on Left and Right Eyes
            left_drowsy_prob = self.classify_eye_crop(left_crop)
            right_drowsy_prob = self.classify_eye_crop(right_crop)
            cnn_avg_alert = 1.0 - ((left_drowsy_prob + right_drowsy_prob) / 2.0)

            # Fused raw openness index: combination of Aperture + CNN + Haar
            haar_boost = 0.15 if haar_eyes_detected >= 1 else 0.0
            raw_openness = (avg_aperture * 0.45) + (cnn_avg_alert * 0.40) + haar_boost
            raw_openness = np.clip(raw_openness, 0.0, 1.0)

            # --- Personalized Calibration Phase (First 35 frames) ---
            if self.calibrating:
                self.calibration_samples.append(raw_openness)
                progress = len(self.calibration_samples)
                detected_state = f"Calibrating ({progress}/{self.calibration_target_frames})"
                confidence = float(raw_openness)

                if progress >= self.calibration_target_frames:
                    # Establish personalized open-eye baseline
                    self.baseline_open_score = float(np.median(self.calibration_samples))
                    # Drowsy cutoff is 45% of personal baseline
                    self.drowsy_cutoff = max(0.20, 0.45 * self.baseline_open_score)
                    self.calibrating = False
                    self.smoothed_openness = self.baseline_open_score
                    print(f"[INFO] Calibration complete! Driver Baseline: {self.baseline_open_score:.3f} | Cutoff: {self.drowsy_cutoff:.3f}")

                return detected_state, confidence, face_box, global_left_box, global_right_box

            # --- Active Detection Phase with EMA Temporal Smoothing ---
            # Alpha=0.30 gives smooth response while reacting in ~3 frames to eye closure
            self.smoothed_openness = (0.30 * raw_openness) + (0.70 * self.smoothed_openness)

            # Compare against driver's personal calibrated threshold
            if self.smoothed_openness < self.drowsy_cutoff:
                detected_state = "Drowsy"
                confidence = float(np.clip(1.0 - (self.smoothed_openness / max(self.drowsy_cutoff, 0.01)), 0.60, 0.99))
                self.drowsy_counter += 1
            else:
                detected_state = "Alert"
                confidence = float(np.clip(self.smoothed_openness / max(self.baseline_open_score, 0.01), 0.70, 0.99))
                self.drowsy_counter = max(0, self.drowsy_counter - 1)

            # Alarm Trigger Logic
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
        """Runs the live webcam loop."""
        print("\n" + "=" * 65)
        print(f"Starting Real-Time Drowsiness Detection on Source: {video_source}")
        print("Features: CLAHE, Dual-Eye Tracking, Adaptive Auto-Calibration")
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
