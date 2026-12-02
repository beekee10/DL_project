"""
utils.py - Preprocessing, Real-Time HUD Overlay, and Asynchronous Audio Alarm.

This module provides:
1. `preprocess_roi`: Formats an OpenCV face crop into a (1, 1, 80, 80) PyTorch
   tensor matching the exact training normalization (Grayscale -> 80x80 -> [-1, 1]).
2. `draw_detection_hud`: Draws face bounding boxes, status panel, confidence bar,
   temporal debounce counter, FPS telemetry, and flashing drowsiness warning banner.
3. `AlarmManager`: Non-blocking threaded audio alert player so the webcam stream
   stays responsive without dropping frames.

Author: Driver Drowsiness Detection System
"""

import os
import threading
import time
from typing import Optional, Tuple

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
# Real-Time HUD Overlay
# =====================================================================
def draw_detection_hud(
    frame: np.ndarray,
    face_box: Optional[Tuple[int, int, int, int]],
    state: str,
    confidence: float,
    drowsy_counter: int,
    alarm_threshold: int,
    alarm_active: bool,
    fps: float,
    backend_name: str = "ONNX"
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
        theme_color = (200, 200, 200)   # Neutral gray
        status_label = state.upper()

    # 1. Face Bounding Box + Label
    if face_box is not None:
        fx, fy, fw, fh = face_box
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), theme_color, 2)
        c_len = min(fw // 5, 22)
        cv2.line(frame, (fx, fy), (fx + c_len, fy), theme_color, 4)
        cv2.line(frame, (fx, fy), (fx, fy + c_len), theme_color, 4)
        cv2.line(frame, (fx + fw, fy), (fx + fw - c_len, fy), theme_color, 4)
        cv2.line(frame, (fx + fw, fy), (fx + fw, fy + c_len), theme_color, 4)

        box_text = f"{state} ({confidence * 100:.1f}%)"
        cv2.putText(
            frame, box_text, (fx, max(fy - 10, 95)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, theme_color, 2
        )

    # 2. Semi-Transparent Top Dashboard Bar
    cv2.rectangle(overlay, (0, 0), (w, 82), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Status text & confidence
    cv2.putText(frame, "STATUS:", (15, 30), cv2.FONT_HERSHEY_DUPLEX, 0.55, (200, 200, 200), 1)
    conf_text = f"{status_label} ({confidence * 100:.1f}%)" if face_box is not None else status_label
    cv2.putText(frame, conf_text, (98, 30), cv2.FONT_HERSHEY_DUPLEX, 0.7, theme_color, 2)

    # Confidence Bar
    bar_cx, bar_cy, bar_cw, bar_ch = 15, 48, 150, 12
    cv2.putText(frame, "CONFIDENCE", (bar_cx, bar_cy + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
    cv2.rectangle(frame, (bar_cx, bar_cy), (bar_cx + bar_cw, bar_cy + bar_ch), (80, 80, 80), 1)
    conf_fill = int(np.clip(confidence, 0.0, 1.0) * bar_cw)
    cv2.rectangle(frame, (bar_cx + 1, bar_cy + 1), (bar_cx + conf_fill, bar_cy + bar_ch - 1), theme_color, -1)

    # Consecutive Drowsy Debounce Counter Bar
    deb_x, deb_y, deb_w, deb_h = 195, 48, 170, 12
    cv2.putText(
        frame, f"DROWSY COUNTER: {drowsy_counter}/{alarm_threshold}",
        (deb_x, deb_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1
    )
    cv2.rectangle(frame, (deb_x, deb_y), (deb_x + deb_w, deb_y + deb_h), (80, 80, 80), 1)
    progress = min(drowsy_counter / max(alarm_threshold, 1), 1.0)
    fill_w = int(progress * deb_w)
    bar_color = (0, 220, 50) if progress < 0.4 else ((0, 200, 255) if progress < 1.0 else (0, 0, 255))
    cv2.rectangle(frame, (deb_x + 1, deb_y + 1), (deb_x + fill_w, deb_y + deb_h - 1), bar_color, -1)

    # FPS & Runtime Engine Telemetry (Top Right)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 115, 28), cv2.FONT_HERSHEY_DUPLEX, 0.58, (0, 255, 255), 1)
    cv2.putText(frame, f"Engine: {backend_name} | [Q] Quit", (w - 195, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

    # 3. Bottom Flashing Alarm Warning Banner
    if alarm_active:
        banner_h = 56
        sub_overlay = frame.copy()
        cv2.rectangle(sub_overlay, (0, h - banner_h), (w, h), (0, 0, 220), -1)
        cv2.addWeighted(sub_overlay, 0.85, frame, 0.15, 0, frame)
        cv2.putText(
            frame,
            "*** WARNING: DROWSINESS DETECTED! WAKE UP! ***",
            (max(20, w // 2 - 270), h - 20),
            cv2.FONT_HERSHEY_DUPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    return frame


# =====================================================================
# Threaded Asynchronous Audio Alarm
# =====================================================================
class AlarmManager:
    """Plays non-blocking audio alerts in a daemon thread so video FPS stays high."""

    def __init__(self, wav_path: str = "outputs/alert.wav", beep_freq: int = 2000, beep_dur_ms: int = 450):
        self.wav_path = wav_path
        self.beep_freq = beep_freq
        self.beep_dur_ms = beep_dur_ms
        self.is_playing = False
        self._lock = threading.Lock()

    def _play_sound_worker(self):
        try:
            if HAS_WINSOUND:
                if os.path.exists(self.wav_path):
                    winsound.PlaySound(self.wav_path, winsound.SND_FILENAME)
                else:
                    winsound.Beep(self.beep_freq, self.beep_dur_ms)
            else:
                print("\a", end="", flush=True)
                time.sleep(self.beep_dur_ms / 1000.0)
        except Exception:
            pass
        finally:
            with self._lock:
                self.is_playing = False

    def trigger(self):
        """Triggers the audio alarm if not already playing."""
        with self._lock:
            if not self.is_playing:
                self.is_playing = True
                threading.Thread(target=self._play_sound_worker, daemon=True).start()
