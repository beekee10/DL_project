"""
utils.py - Preprocessing, Real-Time HUD Overlay, and Asynchronous Audio Alarm.

Provides:
1. `preprocess_roi`: Formats an OpenCV face crop into a (1, 1, 80, 80) PyTorch
   tensor matching the exact training normalization (Grayscale -> 80x80 -> [-1, 1]).
2. `compute_eye_aspect_ratio`: Computes geometric Eye Aspect Ratio (EAR) from 6 eye landmarks.
3. `compute_mouth_aspect_ratio`: Computes geometric Mouth Aspect Ratio (MAR) from mouth landmarks.
4. `draw_detection_hud`: Draws face bounding box, eye contours, EAR, Head Pitch, CNN %,
   temporal debounce counter, FPS telemetry, and flashing drowsiness alert banner.
5. `AlarmManager`: Non-blocking threaded audio alert player.

Author: Driver Drowsiness Detection System
"""

import os
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False


# =====================================================================
# Face ROI Preprocessing (Matches Training Pipeline)
# =====================================================================
def preprocess_roi(
    roi: np.ndarray,
    target_size: Tuple[int, int] = (80, 80),
    device: str = "cpu"
) -> torch.Tensor:
    """
    Converts an OpenCV BGR or grayscale face crop into a normalized tensor
    of shape (1, 1, 80, 80) with pixel values in [-1.0, 1.0].
    """
    if len(roi.shape) == 3:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi

    resized = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).float() / 255.0
    tensor = (tensor - 0.5) / 0.5
    return tensor.unsqueeze(0).unsqueeze(0).to(device)


# =====================================================================
# Geometric Ocular & Mouth Aspect Ratios
# =====================================================================
def compute_eye_aspect_ratio(eye_points: np.ndarray) -> float:
    """
    Computes Eye Aspect Ratio (EAR) from 6 ordered (x, y) eye contour points:
      EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    Open eye: ~0.25 - 0.38 | Closed eye: < 0.20
    """
    if eye_points is None or len(eye_points) != 6:
        return 0.30
    v1 = np.linalg.norm(eye_points[1] - eye_points[5])
    v2 = np.linalg.norm(eye_points[2] - eye_points[4])
    horiz = np.linalg.norm(eye_points[0] - eye_points[3])
    return float((v1 + v2) / (2.0 * max(horiz, 1e-6)))


def compute_mouth_aspect_ratio(mouth_points: np.ndarray) -> float:
    """
    Computes Mouth Aspect Ratio (MAR) from 4 ordered points [left, right, top, bottom].
    Normal mouth: ~0.05 - 0.25 | Yawning: > 0.55
    """
    if mouth_points is None or len(mouth_points) != 4:
        return 0.10
    vert = np.linalg.norm(mouth_points[2] - mouth_points[3])
    horiz = np.linalg.norm(mouth_points[0] - mouth_points[1])
    return float(vert / max(horiz, 1e-6))


# =====================================================================
# Real-Time HUD Overlay
# =====================================================================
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
    pitch: Optional[float] = None,
    cnn_drowsy_prob: Optional[float] = None,
    eye_contours: Optional[List[np.ndarray]] = None,
    backend_name: str = "Hybrid"
) -> np.ndarray:
    """
    Draws clean, high-contrast telemetry overlays on the webcam frame:
    - Green: Alert
    - Yellow/Amber: Drowsy frames accumulating (1 <= n < threshold)
    - Red: Persistent drowsiness (n >= threshold) + warning banner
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
        theme_color = (200, 200, 200)
        status_label = state.upper()

    # 1. Eye landmark contours
    if eye_contours:
        for pts in eye_contours:
            pts_int = pts.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts_int], isClosed=True, color=theme_color, thickness=1)

    # 2. Face Bounding Box + Label
    if face_box is not None:
        fx, fy, fw, fh = face_box
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), theme_color, 2)
        c_len = min(fw // 5, 22)
        cv2.line(frame, (fx, fy), (fx + c_len, fy), theme_color, 4)
        cv2.line(frame, (fx, fy), (fx, fy + c_len), theme_color, 4)
        cv2.line(frame, (fx + fw, fy), (fx + fw - c_len, fy), theme_color, 4)
        cv2.line(frame, (fx + fw, fy), (fx + fw, fy + c_len), theme_color, 4)

        box_text = f"{state} ({confidence * 100:.0f}%)"
        if reason and state == "Drowsy":
            box_text = f"{reason} ({confidence * 100:.0f}%)"
        cv2.putText(
            frame, box_text, (fx, max(fy - 10, 100)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, theme_color, 2
        )

    # 3. Semi-Transparent Top Dashboard Bar
    cv2.rectangle(overlay, (0, 0), (w, 88), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    # Status text & reason
    cv2.putText(frame, "STATUS:", (14, 28), cv2.FONT_HERSHEY_DUPLEX, 0.52, (200, 200, 200), 1)
    status_full = f"{status_label}" + (f" [{reason}]" if reason and state == "Drowsy" else "")
    cv2.putText(frame, status_full, (92, 28), cv2.FONT_HERSHEY_DUPLEX, 0.65, theme_color, 2)

    # Debounce Progress Bar
    deb_x, deb_y, deb_w, deb_h = 14, 46, 180, 13
    cv2.rectangle(frame, (deb_x, deb_y), (deb_x + deb_w, deb_y + deb_h), (85, 85, 85), 1)
    progress = min(drowsy_counter / max(alarm_threshold, 1), 1.0)
    fill_w = int(progress * deb_w)
    bar_color = (0, 220, 50) if progress < 0.4 else ((0, 200, 255) if progress < 1.0 else (0, 0, 255))
    cv2.rectangle(frame, (deb_x + 1, deb_y + 1), (deb_x + fill_w, deb_y + deb_h - 1), bar_color, -1)
    cv2.putText(
        frame, f"DROWSY FRAMES: {drowsy_counter}/{alarm_threshold}",
        (deb_x, deb_y + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1
    )

    # Live Telemetry (EAR, Pitch, CNN)
    ear_txt = f"EAR: {ear:.2f}" if ear is not None else "EAR: --"
    pitch_txt = f"Pitch: {pitch:+.1f} deg" if pitch is not None else "Pitch: --"
    cnn_txt = f"CNN Drowsy: {cnn_drowsy_prob * 100:.0f}%" if cnn_drowsy_prob is not None else "CNN: --"
    cv2.putText(frame, f"{ear_txt}  |  {pitch_txt}  |  {cnn_txt}", (215, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 230, 240), 1)

    # FPS & Controls (Top Right)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 110, 28), cv2.FONT_HERSHEY_DUPLEX, 0.56, (0, 255, 255), 1)
    cv2.putText(frame, f"{backend_name} | [C] Recalibrate [Q] Quit", (w - 255, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)

    # 4. Bottom Flashing Alarm Warning Banner
    if alarm_active:
        banner_h = 56
        sub_overlay = frame.copy()
        cv2.rectangle(sub_overlay, (0, h - banner_h), (w, h), (0, 0, 220), -1)
        cv2.addWeighted(sub_overlay, 0.85, frame, 0.15, 0, frame)
        warn_msg = f"*** WAKE UP! DROWSINESS DETECTED ({reason.upper()}) ***" if reason else "*** WAKE UP! DROWSINESS DETECTED! ***"
        cv2.putText(
            frame,
            warn_msg,
            (max(15, w // 2 - 285), h - 20),
            cv2.FONT_HERSHEY_DUPLEX,
            0.65,
            (255, 255, 255),
            2
        )

    return frame


# =====================================================================
# Threaded Asynchronous Audio Alarm (Starts & Stops Immediately)
# =====================================================================
class AlarmManager:
    """
    Plays non-blocking audio alerts ONLY while drowsiness is active,
    and stops playback immediately when the driver becomes Alert.
    """

    def __init__(self, wav_path: str = "outputs/alert.wav", beep_freq: int = 2000, beep_dur_ms: int = 300):
        self.wav_path = wav_path
        self.beep_freq = beep_freq
        self.beep_dur_ms = beep_dur_ms
        self.is_playing = False
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

    def _fallback_beep_loop(self):
        """Loop short beeps on non-Windows platforms until stop() is called."""
        try:
            while not self._stop_event.is_set():
                print("\a", end="", flush=True)
                self._stop_event.wait(0.35)
        finally:
            with self._lock:
                self.is_playing = False

    def trigger(self):
        """Starts looping the alarm sound if not already playing."""
        with self._lock:
            if self.is_playing:
                return
            self.is_playing = True
            self._stop_event.clear()
            if HAS_WINSOUND:
                if os.path.exists(self.wav_path):
                    winsound.PlaySound(
                        self.wav_path,
                        winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP,
                    )
                else:
                    def _beep_loop():
                        try:
                            while not self._stop_event.is_set():
                                winsound.Beep(self.beep_freq, self.beep_dur_ms)
                                self._stop_event.wait(0.05)
                        finally:
                            with self._lock:
                                self.is_playing = False
                    threading.Thread(target=_beep_loop, daemon=True).start()
            else:
                threading.Thread(target=self._fallback_beep_loop, daemon=True).start()

    def stop(self):
        """Stops the alarm sound immediately when drowsiness clears or app exits."""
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
