"""
utils.py - Preprocessing, EAR Calculation, HUD Overlay, and Audio Alarm.

Provides shared helper utilities for the real-time PyTorch pipeline:
1. `preprocess_roi`: Formats an OpenCV face crop into a (1, 1, 80, 80) PyTorch
   tensor matching training preprocessing (Grayscale -> 80x80 -> [-1, 1]).
2. `compute_eye_aspect_ratio`: Computes Eye Aspect Ratio (EAR) from 6 eye landmarks
   with safeguards against invalid coordinates and division by zero.
3. `draw_detection_hud`: Draws the face box, eye contours, EAR, CNN probability,
   debounce bar, FPS, and drowsiness warning banner.
4. `AlarmManager`: Non-blocking background audio warning controller.
"""

import os
import threading
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False


def preprocess_roi(
    roi: np.ndarray,
    target_size: Tuple[int, int] = (80, 80),
    device: str = "cpu",
) -> torch.Tensor:
    """
    Converts an OpenCV face crop (H, W, C) or (H, W) into a normalized PyTorch
    tensor of shape (1, 1, 80, 80) with values in [-1.0, 1.0].

    Steps intentionally match `src/dataset.py`:
      1. Convert to grayscale
      2. Resize to 80x80 using INTER_AREA
      3. Scale pixel values from [0, 255] to [0.0, 1.0]
      4. Normalize to [-1.0, 1.0] via (x - 0.5) / 0.5
    """
    if roi is None or roi.size == 0:
        raise ValueError("Cannot preprocess an empty face ROI.")

    if len(roi.shape) == 3:
        if roi.shape[2] == 4:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi

    resized = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).float() / 255.0
    tensor = (tensor - 0.5) / 0.5
    return tensor.unsqueeze(0).unsqueeze(0).to(device)


def compute_eye_aspect_ratio(eye_points: Optional[np.ndarray]) -> float:
    """
    Computes geometric Eye Aspect Ratio (EAR) from 6 ordered (x, y) eye points:
      EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)

    Safeguards:
    - Returns 0.0 safely if coordinates are missing, wrong shape, non-finite (NaN/Inf),
      or if the horizontal eye distance is zero/degenerate.
    """
    if eye_points is None:
        return 0.0

    pts = np.asarray(eye_points, dtype=np.float32)
    if pts.shape != (6, 2) or not np.all(np.isfinite(pts)):
        return 0.0

    v1 = float(np.linalg.norm(pts[1] - pts[5]))
    v2 = float(np.linalg.norm(pts[2] - pts[4]))
    horiz = float(np.linalg.norm(pts[0] - pts[3]))

    if horiz <= 1e-6:
        return 0.0

    return float((v1 + v2) / (2.0 * horiz))


def draw_detection_hud(
    frame: np.ndarray,
    face_box: Optional[Tuple[int, int, int, int]],
    state: str,
    reason: str,
    confidence: float,
    drowsy_counter: int,
    alarm_threshold: int,
    alarm_active: bool,
    fps: float,
    ear: Optional[float] = None,
    cnn_drowsy_prob: Optional[float] = None,
    eye_contours: Optional[List[np.ndarray]] = None,
) -> np.ndarray:
    """
    Draws real-time status, face bounding box, eye contours, EAR, CNN probability,
    temporal debounce bar, FPS, and warning banner onto the display frame.
    """
    h, w, _ = frame.shape
    overlay = frame.copy()

    if alarm_active:
        theme_color = (0, 0, 240)       # Red
        status_label = "!!! DROWSY !!!"
    elif state == "Drowsy":
        theme_color = (0, 200, 255)     # Yellow/Amber
        status_label = f"DROWSY ({drowsy_counter})"
    elif state == "Alert":
        theme_color = (0, 220, 50)      # Green
        status_label = "ALERT"
    else:
        theme_color = (200, 200, 200)   # Neutral gray ("No Face Detected")
        status_label = state.upper()

    # Draw 6-point eye landmark polygons
    if eye_contours:
        for pts in eye_contours:
            pts_int = pts.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts_int], isClosed=True, color=theme_color, thickness=1)

    # Draw face bounding box and label
    if face_box is not None:
        fx, fy, fw, fh = face_box
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), theme_color, 2)
        c_len = min(fw // 5, 22)
        cv2.line(frame, (fx, fy), (fx + c_len, fy), theme_color, 4)
        cv2.line(frame, (fx, fy), (fx, fy + c_len), theme_color, 4)
        cv2.line(frame, (fx + fw, fy), (fx + fw - c_len, fy), theme_color, 4)
        cv2.line(frame, (fx + fw, fy), (fx + fw, fy + c_len), theme_color, 4)

        if state == "Drowsy" and reason:
            box_text = f"{reason} ({confidence * 100:.0f}%)"
        else:
            box_text = f"{state} ({confidence * 100:.0f}%)"
        cv2.putText(
            frame,
            box_text,
            (fx, max(fy - 10, 100)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            theme_color,
            2,
        )

    # Semi-transparent top dashboard bar
    cv2.rectangle(overlay, (0, 0), (w, 88), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    cv2.putText(frame, "STATUS:", (14, 28), cv2.FONT_HERSHEY_DUPLEX, 0.52, (200, 200, 200), 1)
    status_full = f"{status_label}" + (f" [{reason}]" if reason and state == "Drowsy" else "")
    cv2.putText(frame, status_full, (92, 28), cv2.FONT_HERSHEY_DUPLEX, 0.62, theme_color, 2)

    # Temporal debounce progress bar
    deb_x, deb_y, deb_w, deb_h = 14, 46, 180, 13
    cv2.rectangle(frame, (deb_x, deb_y), (deb_x + deb_w, deb_y + deb_h), (85, 85, 85), 1)
    progress = min(drowsy_counter / max(alarm_threshold, 1), 1.0)
    fill_w = int(progress * deb_w)
    bar_color = (0, 220, 50) if progress < 0.4 else ((0, 200, 255) if progress < 1.0 else (0, 0, 255))
    cv2.rectangle(frame, (deb_x + 1, deb_y + 1), (deb_x + fill_w, deb_y + deb_h - 1), bar_color, -1)
    cv2.putText(
        frame,
        f"DROWSY FRAMES: {drowsy_counter}/{alarm_threshold}",
        (deb_x, deb_y + 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (220, 220, 220),
        1,
    )

    # EAR & CNN telemetry
    ear_txt = f"EAR: {ear:.2f}" if ear is not None else "EAR: --"
    cnn_txt = f"CNN Drowsy: {cnn_drowsy_prob * 100:.0f}%" if cnn_drowsy_prob is not None else "CNN: --"
    cv2.putText(frame, f"{ear_txt}  |  {cnn_txt}", (215, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 230, 240), 1)

    # FPS & quit hint
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 110, 28), cv2.FONT_HERSHEY_DUPLEX, 0.56, (0, 255, 255), 1)
    cv2.putText(frame, "PyTorch | [Q] Quit", (w - 155, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)

    # Bottom alarm warning banner when active
    if alarm_active:
        banner_h = 56
        sub_overlay = frame.copy()
        cv2.rectangle(sub_overlay, (0, h - banner_h), (w, h), (0, 0, 220), -1)
        cv2.addWeighted(sub_overlay, 0.85, frame, 0.15, 0, frame)
        warn_msg = (
            f"*** WAKE UP! DROWSINESS DETECTED ({reason.upper()}) ***"
            if reason
            else "*** WAKE UP! DROWSINESS DETECTED! ***"
        )
        cv2.putText(
            frame,
            warn_msg,
            (max(15, w // 2 - 285), h - 20),
            cv2.FONT_HERSHEY_DUPLEX,
            0.62,
            (255, 255, 255),
            2,
        )

    return frame


class AlarmManager:
    """
    Plays non-blocking audio warnings in the background so webcam frame capture,
    MediaPipe landmarking, PyTorch CNN inference, and UI rendering never freeze.
    """

    def __init__(self, wav_path: str = "outputs/alert.wav", beep_freq: int = 2000, beep_dur_ms: int = 300):
        self.wav_path = wav_path
        self.beep_freq = beep_freq
        self.beep_dur_ms = beep_dur_ms
        self.is_playing = False
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None

    def _beep_loop(self):
        """Repeats audible warning on a background thread until stop() sets the event."""
        try:
            while not self._stop_event.is_set():
                if HAS_WINSOUND:
                    winsound.Beep(self.beep_freq, self.beep_dur_ms)
                    self._stop_event.wait(0.05)
                else:
                    print("\a", end="", flush=True)
                    self._stop_event.wait(0.35)
        finally:
            with self._lock:
                self.is_playing = False
                self._worker = None

    def trigger(self):
        """Starts the alarm once if not already playing (prevents duplicate threads)."""
        with self._lock:
            if self.is_playing:
                return
            self.is_playing = True
            self._stop_event.clear()

            if HAS_WINSOUND and os.path.exists(self.wav_path):
                winsound.PlaySound(
                    self.wav_path,
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP,
                )
            else:
                self._worker = threading.Thread(target=self._beep_loop, daemon=True)
                self._worker.start()

    def stop(self):
        """Stops alarm playback immediately."""
        with self._lock:
            if not self.is_playing:
                return
            self._stop_event.set()
            if HAS_WINSOUND:
                try:
                    winsound.PlaySound(None, winsound.SND_PURGE)
                except Exception:
                    pass
            self.is_playing = False
