"""
inference.py - Real-Time Driver Drowsiness Detection (MediaPipe EAR + PyTorch CNN).

Version 3 Pipeline:
1. Capture frame from webcam via OpenCV.
2. Detect one driver's face and landmarks with MediaPipe Face Landmarker.
3. Compute average Eye Aspect Ratio (EAR) from 6 landmarks per eye.
4. Crop the face region (+8% margin) and classify with PyTorch `DrowsinessCNN`
   using `model.eval()` and `torch.inference_mode()`.
5. Combine signals with OR logic:
     eyes_closed = ear < ear_threshold      (default: 0.21)
     cnn_drowsy  = drowsy_prob >= cnn_threshold  (default: 0.85)
     is_drowsy   = eyes_closed or cnn_drowsy
6. Update a frame-based debounce counter (+1 drowsy capped at alarm_threshold,
   -4 on alert or missing face clamped at 0; default alarm_threshold=15) and
   control the background audio alarm.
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
    Real-Time Driver Drowsiness Detector using MediaPipe EAR + PyTorch CNN.
    """

    def __init__(
        self,
        model_path: str = "models/best_model.pth",
        landmarker_path: str = "models/face_landmarker.task",
        alarm_threshold: int = 15,
        ear_threshold: float = 0.21,
        cnn_threshold: float = 0.85,
        alarm_sound_path: str = "outputs/alert.wav",
        device: str = None,
    ):
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.alarm_threshold = alarm_threshold
        self.ear_threshold = ear_threshold
        self.cnn_threshold = cnn_threshold

        self.drowsy_counter = 0
        self.alarm_active = False

        # 1. Load MediaPipe Face Landmarker once (single face, landmarks only)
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

        # 2. Load PyTorch CNN model once into memory for evaluation
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"PyTorch model checkpoint not found at '{model_path}'. "
                "Train the model first with: python main.py --mode train"
            )

        self.model = DrowsinessCNN(num_classes=2).to(self.device)
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)
        self.model.eval()
        print(f"[INFO] Loaded PyTorch DrowsinessCNN checkpoint: '{model_path}' (device={self.device})")

        self.alarm_manager = AlarmManager(wav_path=alarm_sound_path)

    def _predict_cnn_face(self, face_bgr: np.ndarray) -> Tuple[float, float]:
        """Runs PyTorch inference on a face crop and returns (alert_prob, drowsy_prob)."""
        if face_bgr is None or face_bgr.size == 0:
            return 0.5, 0.5

        tensor_in = preprocess_roi(face_bgr, target_size=(80, 80), device=self.device)
        with torch.inference_mode():
            logits = self.model(tensor_in)               # Shape: (1, 2)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        return float(probs[0]), float(probs[1])

    def _crop_face_box(self, frame: np.ndarray, box: Tuple[int, int, int, int], margin: float = 0.08) -> np.ndarray:
        """Crops the detected face bounding box with a small margin to match DDD framing."""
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
            reason = "Alert"
        return is_drowsy, reason

    def _update_counter_and_alarm(self, is_drowsy: Optional[bool]):
        """
        Updates the frame-based debounce counter and audio alarm:
          - Drowsy frame (True)      : +1 (capped at alarm_threshold)
          - Alert frame (False)      : -4 (clamped at 0)
          - No face detected (None)  : -4 (clamped at 0)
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
        Processes one BGR frame and returns:
          (state, reason, confidence, face_box, ear, cnn_drowsy_prob, eye_contours)
        """
        if frame is None or frame.size == 0:
            self._update_counter_and_alarm(None)
            return "No Face Detected", "No Face Detected", 0.0, None, None, None, None

        h_img, w_img = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect(mp_img)

        if not res.face_landmarks:
            self._update_counter_and_alarm(None)
            return "No Face Detected", "No Face Detected", 0.0, None, None, None, None

        lms = res.face_landmarks[0]
        xs = [lm.x * w_img for lm in lms]
        ys = [lm.y * h_img for lm in lms]
        x1, y1 = max(0, int(min(xs))), max(0, int(min(ys)))
        x2, y2 = min(w_img, int(max(xs))), min(h_img, int(max(ys)))
        fw, fh = max(x2 - x1, 1), max(y2 - y1, 1)
        face_box = (x1, y1, fw, fh)

        # Compute 6-point EAR averaged across left and right eyes
        left_pts = np.array([(lms[i].x * w_img, lms[i].y * h_img) for i in LEFT_EYE_IDX], dtype=np.float32)
        right_pts = np.array([(lms[i].x * w_img, lms[i].y * h_img) for i in RIGHT_EYE_IDX], dtype=np.float32)
        ear = 0.5 * (compute_eye_aspect_ratio(left_pts) + compute_eye_aspect_ratio(right_pts))

        # Run PyTorch CNN classification on the cropped face
        face_crop = self._crop_face_box(frame, face_box, margin=0.08)
        alert_prob, drowsy_prob = self._predict_cnn_face(face_crop)

        # Combine signals with OR logic and update temporal counter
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
        """Runs live drowsiness detection from a webcam or video file."""
        if isinstance(video_source, str) and video_source.isdigit():
            video_source = int(video_source)

        print("\n" + "=" * 70)
        print(f"Real-Time Drowsiness Detection (PyTorch) | Source: {video_source}")
        print(
            f"Thresholds -> Alarm: {self.alarm_threshold} frames | "
            f"EAR: < {self.ear_threshold:.2f} | CNN: >= {self.cnn_threshold:.2f}"
        )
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
        """Releases audio alarm and MediaPipe resources."""
        self.alarm_manager.stop()
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

    def _run_simulation(self):
        """
        Headless verification covering:
          1. PyTorch model output shape & softmax probability check
          2. EAR valid and invalid coordinate safeguards
          3. Missing-face handling ("No Face Detected")
          4. Hybrid OR logic ("Eyes Closed", "CNN Detection", both, "Alert")
          5. Blink suppression, counter non-negativity, alarm activation & stop
        """
        print("[INFO] Running Version 3 headless verification simulation...")

        # 1. PyTorch CNN face forward check
        dummy_face = np.full((120, 120, 3), 140, dtype=np.uint8)
        p_alert, p_drowsy = self._predict_cnn_face(dummy_face)
        assert abs((p_alert + p_drowsy) - 1.0) < 1e-4, f"Softmax sum mismatch: {p_alert + p_drowsy}"

        # 2. EAR safeguards
        open_eye = np.array([[0, 0], [1, 3], [2, 3], [4, 0], [2, -3], [1, -3]], dtype=np.float32)
        closed_eye = np.array([[0, 0], [1, 0.2], [2, 0.2], [4, 0], [2, -0.2], [1, -0.2]], dtype=np.float32)
        degenerate_eye = np.zeros((6, 2), dtype=np.float32)
        nan_eye = np.full((6, 2), np.nan, dtype=np.float32)
        assert compute_eye_aspect_ratio(open_eye) > 0.21
        assert compute_eye_aspect_ratio(closed_eye) < 0.21
        assert compute_eye_aspect_ratio(degenerate_eye) == 0.0
        assert compute_eye_aspect_ratio(nan_eye) == 0.0
        assert compute_eye_aspect_ratio(None) == 0.0

        # 3. Missing-face handling
        self.drowsy_counter = 6
        blank_frame = np.full((480, 640, 3), 150, dtype=np.uint8)
        for i in range(3):
            t0 = time.perf_counter()
            state, reason, conf, *_ = self.process_frame(blank_frame)
            ms = (time.perf_counter() - t0) * 1000.0
            assert state == "No Face Detected" and reason == "No Face Detected"
            print(f"  No-Face Frame {i + 1:02d}: State={state} | Counter={self.drowsy_counter} | Latency={ms:.2f}ms")
        assert self.drowsy_counter == 0, "Counter did not clamp to 0 cleanly"

        # 4. Hybrid OR logic
        assert self._evaluate_cues(0.30, 0.10) == (False, "Alert")
        assert self._evaluate_cues(0.18, 0.10) == (True, "Eyes Closed")
        assert self._evaluate_cues(0.30, 0.90) == (True, "CNN Detection")
        assert self._evaluate_cues(0.18, 0.90) == (True, "Eyes Closed + CNN Detection")

        # 5. Debounce counter & alarm transitions
        self.drowsy_counter = 0
        for _ in range(4):
            self._update_counter_and_alarm(True)
        assert not self.alarm_active and self.drowsy_counter == 4

        self.alarm_manager_triggered = False
        for _ in range(self.alarm_threshold):
            self._update_counter_and_alarm(True)
        assert self.alarm_active and self.drowsy_counter == self.alarm_threshold

        self._update_counter_and_alarm(False)
        assert not self.alarm_active and self.drowsy_counter == self.alarm_threshold - 4
        self.alarm_manager.stop()

        print("  PyTorch CNN, EAR safeguards, hybrid OR logic, & counter checks: PASSED")
        print("[INFO] Simulation test passed.")


if __name__ == "__main__":
    detector = DrowsinessDetector()
    try:
        detector._run_simulation()
    finally:
        detector.close()
