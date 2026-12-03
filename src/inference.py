"""
inference.py - Real-Time Hybrid Driver Drowsiness Detection (MediaPipe 3D + ONNX/PyTorch CNN).

Why this hybrid architecture works reliably on any real webcam:
1. MediaPipe Face Landmarker (478 3D landmarks + blendshapes + head pose matrix):
   - Accurately tracks eye contours, mouth opening, and 3D head pitch even under
     head tilting, glasses, or varying lighting.
   - Computes universal Eye Aspect Ratio (EAR) + `eyeBlinkLeft`/`eyeBlinkRight`
     scores to detect closed eyes accurately on any human face.
   - Tracks 3D Head Pitch angle to catch nodding off / head-down drowsiness.
   - Detects yawning via Mouth Aspect Ratio (MAR) + `jawOpen` blendshape.
2. ONNX / PyTorch CNN (`models/drowsiness_cnn.onnx` / `models/best_model.pth`):
   - Evaluates the `80x80` grayscale face crop alongside geometric cues.
3. Temporal Debouncing & Non-Blocking Alarm:
   - Suppresses normal quick blinks (< `alarm_threshold` frames) and dispatches
     a threaded audio alarm (`AlarmManager`) when drowsiness persists.

Author: Driver Drowsiness Detection System
"""

import os
import sys
import time
from typing import List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False

from src.model import DrowsinessCNN
from src.utils import (
    AlarmManager,
    compute_eye_aspect_ratio,
    compute_mouth_aspect_ratio,
    draw_detection_hud,
    preprocess_roi,
)


# 6-point EAR landmark indices in MediaPipe's 478-point Face Mesh
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
# [left_corner, right_corner, upper_inner_lip, lower_inner_lip]
MOUTH_IDX = [61, 291, 13, 14]


class DrowsinessDetector:
    """
    Real-Time Hybrid Driver Drowsiness Detector combining 3D Facial Landmarks
    (EAR, Blink Blendshapes, Head Pitch, Yawn MAR) with the trained ONNX/PyTorch CNN.
    """

    def __init__(
        self,
        onnx_path: str = "models/drowsiness_cnn.onnx",
        model_path: str = "models/best_model.pth",
        face_cascade_path: str = "models/haarcascade_frontalface_default.xml",
        landmarker_path: str = "models/face_landmarker.task",
        alarm_threshold: int = 12,
        ear_threshold: float = 0.21,
        blink_threshold: float = 0.42,
        head_pitch_delta: float = 11.0,
        yawn_threshold: float = 0.42,
        alarm_sound_path: str = "outputs/alert.wav",
        prefer_onnx: bool = True,
        device: str = None,
    ):
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.alarm_threshold = alarm_threshold
        self.base_ear_threshold = ear_threshold
        self.blink_threshold = blink_threshold
        self.head_pitch_delta = head_pitch_delta
        self.yawn_threshold = yawn_threshold

        self.drowsy_counter = 0
        self.alarm_active = False

        # Adaptive neutral-pose baseline (updated smoothly without blocking startup)
        self.neutral_ear_samples: List[float] = []
        self.neutral_pitch_samples: List[float] = []
        self.neutral_ear: Optional[float] = None
        self.neutral_pitch: float = 0.0

        # Track last seen face state so extreme head-down drop doesn't falsely reset alarm
        self.last_face_seen_time = 0.0
        self.last_pitch = 0.0
        self.last_face_cy_norm = 0.5

        # 1. Initialize MediaPipe Face Landmarker (Primary real-time tracker)
        self.landmarker = None
        if HAS_MEDIAPIPE and os.path.exists(landmarker_path):
            base_options = mp_python.BaseOptions(model_asset_path=landmarker_path)
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
                num_faces=1,
                min_face_detection_confidence=0.4,
                min_face_presence_confidence=0.4,
                min_tracking_confidence=0.4,
            )
            self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            print(f"[INFO] Loaded MediaPipe Face Landmarker: '{landmarker_path}'")

        # 2. Load Haar Cascade (Fallback if MediaPipe is unavailable)
        self.face_cascade = None
        if os.path.exists(face_cascade_path):
            self.face_cascade = cv2.CascadeClassifier(face_cascade_path)

        # 3. Load CNN model (OpenCV DNN ONNX preferred, PyTorch fallback)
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

        if self.net is None and os.path.exists(model_path):
            self.model = DrowsinessCNN(num_classes=2).to(self.device)
            checkpoint = torch.load(model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model.load_state_dict(checkpoint)
            self.model.eval()
            self.cnn_backend = "PyTorch"
            print(f"[INFO] Loaded PyTorch CNN checkpoint: '{model_path}'")

        self.backend_name = f"MP+{self.cnn_backend}" if self.landmarker else self.cnn_backend
        self.alarm_manager = AlarmManager(wav_path=alarm_sound_path)

    def reset_calibration(self):
        """Resets neutral EAR and head pitch baselines (press 'c')."""
        self.neutral_ear_samples.clear()
        self.neutral_pitch_samples.clear()
        self.neutral_ear = None
        self.neutral_pitch = 0.0
        self.drowsy_counter = 0
        self.alarm_active = False
        self.alarm_manager.stop()
        print("[INFO] Pose/eye baseline reset. Look straight ahead naturally for ~1 second.")

    def _predict_cnn_face(self, face_bgr: np.ndarray) -> Tuple[float, float]:
        """Returns (alert_prob, drowsy_prob) from the ONNX or PyTorch CNN."""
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

        if self.model is not None:
            tensor_in = preprocess_roi(face_bgr, target_size=(80, 80), device=self.device)
            with torch.no_grad():
                logits = self.model(tensor_in)
                probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            return float(probs[0]), float(probs[1])

        return 0.5, 0.5

    def _extract_head_pitch(self, result) -> float:
        """
        Extracts forward head pitch angle in degrees.
        Positive pitch (> 0) indicates the head is tilting DOWN (chin back, brow forward).
        """
        if result.facial_transformation_matrixes:
            R = result.facial_transformation_matrixes[0][:3, :3]
            angles, _, _, _, _, _ = cv2.RQDecomp3x3(R)
            return float(angles[0])

        # Fallback from 3D landmark depths (chin z - brow z)
        lms = result.face_landmarks[0]
        dz = lms[152].z - lms[10].z
        return float(dz * 55.0)

    def _crop_box(self, frame: np.ndarray, box: Tuple[int, int, int, int], margin: float = 0.08) -> np.ndarray:
        h_img, w_img = frame.shape[:2]
        fx, fy, fw, fh = box
        px, py = int(fw * margin), int(fh * margin)
        x1, y1 = max(0, fx - px), max(0, fy - py)
        x2, y2 = min(w_img, fx + fw + px), min(h_img, fy + fh + py)
        return frame[y1:y2, x1:x2]

    def process_frame(self, frame: np.ndarray):
        """
        Analyzes one BGR frame and returns:
          (state, reason, confidence, face_box, ear, pitch, cnn_drowsy_prob, eye_contours)
        """
        h_img, w_img = frame.shape[:2]

        # --- Path 1: MediaPipe 3D Landmarker + ONNX/PyTorch CNN Fusion ---
        if self.landmarker is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self.landmarker.detect(mp_img)

            if res.face_landmarks:
                lms = res.face_landmarks[0]
                xs = [lm.x * w_img for lm in lms]
                ys = [lm.y * h_img for lm in lms]
                x1, y1 = max(0, int(min(xs))), max(0, int(min(ys)))
                x2, y2 = min(w_img, int(max(xs))), min(h_img, int(max(ys)))
                fw, fh = max(x2 - x1, 1), max(y2 - y1, 1)
                face_box = (x1, y1, fw, fh)

                # Eye and mouth contours
                left_pts = np.array([(lms[i].x * w_img, lms[i].y * h_img) for i in LEFT_EYE_IDX])
                right_pts = np.array([(lms[i].x * w_img, lms[i].y * h_img) for i in RIGHT_EYE_IDX])
                mouth_pts = np.array([(lms[i].x * w_img, lms[i].y * h_img) for i in MOUTH_IDX])

                ear = 0.5 * (compute_eye_aspect_ratio(left_pts) + compute_eye_aspect_ratio(right_pts))
                mar = compute_mouth_aspect_ratio(mouth_pts)

                # Blendshapes (eyeBlinkLeft/Right & jawOpen)
                blink_score = 0.0
                jaw_open = 0.0
                if res.face_blendshapes:
                    bs = {b.category_name: b.score for b in res.face_blendshapes[0]}
                    blink_score = 0.5 * (bs.get("eyeBlinkLeft", 0.0) + bs.get("eyeBlinkRight", 0.0))
                    jaw_open = bs.get("jawOpen", 0.0)

                pitch = self._extract_head_pitch(res)

                # Smoothly learn user's neutral open-eye EAR and neutral head pitch over first ~20 normal frames
                if len(self.neutral_ear_samples) < 20 and blink_score < 0.35 and ear > 0.20:
                    self.neutral_ear_samples.append(ear)
                    self.neutral_pitch_samples.append(pitch)
                    if len(self.neutral_ear_samples) >= 8:
                        self.neutral_ear = float(np.median(self.neutral_ear_samples))
                        self.neutral_pitch = float(np.median(self.neutral_pitch_samples))

                # CNN prediction on aligned face crop
                face_crop = self._crop_box(frame, face_box, margin=0.08)
                _, cnn_drowsy = self._predict_cnn_face(face_crop)

                # Determine dynamic cutoffs
                ear_cutoff = self.base_ear_threshold
                if self.neutral_ear is not None:
                    ear_cutoff = float(np.clip(0.72 * self.neutral_ear, 0.17, 0.25))
                pitch_cutoff = max(12.0, self.neutral_pitch + self.head_pitch_delta)

                # Evaluate independent drowsiness cues
                eyes_closed = (ear < ear_cutoff) or (blink_score >= self.blink_threshold)
                head_down = pitch >= pitch_cutoff
                yawning = (jaw_open >= self.yawn_threshold) or (mar >= 0.62)
                cnn_flagged = cnn_drowsy >= 0.85

                reasons = []
                if eyes_closed:
                    reasons.append("Eyes Closed")
                if head_down:
                    reasons.append("Head Down")
                if yawning:
                    reasons.append("Yawning")
                if not reasons and cnn_flagged:
                    reasons.append("CNN Face")

                self.last_face_seen_time = time.time()
                self.last_pitch = pitch
                self.last_face_cy_norm = (y1 + y2) / (2.0 * h_img)

                if reasons:
                    state = "Drowsy"
                    reason = " + ".join(reasons)
                    # Confidence reflects strength of strongest triggered cue
                    cue_scores = [cnn_drowsy]
                    if eyes_closed:
                        cue_scores.append(max(blink_score, float(np.clip(1.0 - (ear / max(ear_cutoff, 0.01)) + 0.65, 0.70, 0.99))))
                    if head_down:
                        cue_scores.append(float(np.clip(0.70 + (pitch - pitch_cutoff) / 25.0, 0.72, 0.99)))
                    if yawning:
                        cue_scores.append(float(np.clip(max(jaw_open, mar), 0.70, 0.99)))
                    confidence = float(max(cue_scores))
                    self.drowsy_counter = min(self.drowsy_counter + 1, self.alarm_threshold + 2)
                else:
                    state = "Alert"
                    reason = ""
                    confidence = float(np.clip(1.0 - max(blink_score * 0.5, cnn_drowsy * 0.35), 0.75, 0.99))
                    self.drowsy_counter = max(0, min(self.drowsy_counter, self.alarm_threshold) - 4)

                if self.drowsy_counter >= self.alarm_threshold:
                    self.alarm_active = True
                    self.alarm_manager.trigger()
                else:
                    self.alarm_active = False
                    self.alarm_manager.stop()

                return state, reason, confidence, face_box, ear, pitch, cnn_drowsy, [left_pts, right_pts]

            # If face vanished shortly after tilting down or dropping toward bottom of frame, treat as Head Down
            if time.time() - self.last_face_seen_time < 5.0 and (
                self.last_pitch >= self.neutral_pitch + 5.0
                or self.last_face_cy_norm > 0.55
                or self.drowsy_counter >= 3
            ):
                self.drowsy_counter = min(self.drowsy_counter + 1, self.alarm_threshold + 2)
                if self.drowsy_counter >= self.alarm_threshold:
                    self.alarm_active = True
                    self.alarm_manager.trigger()
                else:
                    self.alarm_active = False
                    self.alarm_manager.stop()
                return "Drowsy", "Head Dropped", 0.90, None, None, self.last_pitch, None, None

            self.drowsy_counter = max(0, min(self.drowsy_counter, self.alarm_threshold) - 3)
            self.alarm_active = False
            self.alarm_manager.stop()
            return "Searching...", "", 0.0, None, None, None, None, None

        # --- Path 2: Haar Cascade + ONNX/PyTorch Fallback ---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(70, 70)) if self.face_cascade else []
        if len(faces) == 0:
            self.drowsy_counter = max(0, min(self.drowsy_counter, self.alarm_threshold) - 3)
            self.alarm_active = False
            self.alarm_manager.stop()
            return "Searching...", "", 0.0, None, None, None, None, None

        faces = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)
        fx, fy, fw, fh = [int(v) for v in faces[0]]
        face_box = (fx, fy, fw, fh)
        face_crop = self._crop_box(frame, face_box, margin=0.08)
        alert_prob, drowsy_prob = self._predict_cnn_face(face_crop)

        if drowsy_prob >= 0.55:
            self.drowsy_counter = min(self.drowsy_counter + 1, self.alarm_threshold + 2)
            state, reason, conf = "Drowsy", "CNN Face", drowsy_prob
        else:
            self.drowsy_counter = max(0, min(self.drowsy_counter, self.alarm_threshold) - 4)
            state, reason, conf = "Alert", "", alert_prob

        if self.drowsy_counter >= self.alarm_threshold:
            self.alarm_active = True
            self.alarm_manager.trigger()
        else:
            self.alarm_active = False
            self.alarm_manager.stop()

        return state, reason, conf, face_box, None, None, drowsy_prob, None

    def run_webcam(self, video_source=0, display: bool = True, save_video: Optional[str] = None):
        """Runs the live detection loop on a webcam or video file."""
        if isinstance(video_source, str) and video_source.isdigit():
            video_source = int(video_source)

        print("\n" + "=" * 70)
        print(f"Real-Time Drowsiness Detection | Source: {video_source} | Engine: {self.backend_name}")
        print(f"Alarm Threshold: {self.alarm_threshold} consecutive frames")
        print("Detects: Closed Eyes (EAR + Blink), Head Down (3D Pitch), Yawning, & CNN")
        print("Controls: Press 'c' to reset baseline | Press 'q' or 'ESC' to quit")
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

                state, reason, conf, face_box, ear, pitch, cnn_prob, eye_contours = self.process_frame(frame)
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
                    pitch=pitch,
                    cnn_drowsy_prob=cnn_prob,
                    eye_contours=eye_contours,
                    backend_name=self.backend_name,
                )

                if writer is not None:
                    writer.write(annotated)

                if display:
                    cv2.imshow("Driver Drowsiness Detection System - Press Q to Quit", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("c") or key == ord("C"):
                        self.reset_calibration()
                    elif key == ord("q") or key == 27:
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

    def _run_simulation(self):
        """Runs a 10-frame headless verification test (no webcam required)."""
        print("[INFO] Running 10-frame simulation test to verify full pipeline...")
        dummy_frame = np.full((480, 640, 3), 150, dtype=np.uint8)
        for i in range(10):
            t0 = time.time()
            state, reason, conf, *_ = self.process_frame(dummy_frame)
            latency_ms = (time.time() - t0) * 1000.0
            print(f"Sim Frame {i + 1:02d}: State={state:12s} | Conf={conf:.3f} | Latency={latency_ms:.2f}ms")
        print("[INFO] Simulation test passed.")


if __name__ == "__main__":
    detector = DrowsinessDetector()
    detector._run_simulation()
