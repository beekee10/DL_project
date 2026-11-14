"""
utils.py - Utility Functions, Visualization Helpers, and Asynchronous Audio Alarm.

This module provides:
1. `preprocess_roi`: Formats a cropped OpenCV BGR face/eye frame into a PyTorch
   tensor identical to the training data pipeline (Grayscale -> Resize -> Normalize).
2. `draw_detection_hud`: Overlays real-time bounding boxes, telemetry, confidence
   bars, FPS, and alert warnings directly onto OpenCV video frames.
3. `AlarmManager`: Thread-safe, non-blocking audio alert player so the video stream
   never stutters or drops frames when an alarm sounds.

Author: Driver Drowsiness Detection System
"""

import os
import sys
import threading
import time
from typing import Tuple, Optional

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms

# Windows native sound support
try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False


# =====================================================================
# ROI Preprocessing (Must exactly mirror training pipeline)
# =====================================================================
def preprocess_roi(
    roi: np.ndarray,
    target_size: Tuple[int, int] = (64, 64),
    device: str = "cpu"
) -> torch.Tensor:
    """
    Transforms an OpenCV BGR image crop into a normalized PyTorch tensor.

    Pipeline:
    1. BGR -> Grayscale (single channel)
    2. Resize to (64, 64) with INTER_AREA (anti-aliased downsampling)
    3. Scale [0, 255] -> [0.0, 1.0]
    4. Normalize with mean=[0.5], std=[0.5] -> [-1.0, 1.0]
    5. Add batch dimension: Shape (1, 1, 64, 64)
    """
    if len(roi.shape) == 3:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi

    # Resize to CNN target dimensions
    resized = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)

    # Convert to float32 tensor scaled to [0, 1]
    tensor = torch.from_numpy(resized).float() / 255.0

    # Normalize to [-1.0, 1.0] exactly matching transforms.Normalize(0.5, 0.5)
    tensor = (tensor - 0.5) / 0.5

    # Reshape from (H, W) to (1, 1, H, W) -> [Batch, Channel, Height, Width]
    tensor = tensor.unsqueeze(0).unsqueeze(0).to(device)
    return tensor


# =====================================================================
# Real-Time HUD Overlay (Visual UI)
# =====================================================================
def draw_detection_hud(
    frame: np.ndarray,
    face_box: Optional[Tuple[int, int, int, int]],
    left_eye_box: Optional[Tuple[int, int, int, int]],
    right_eye_box: Optional[Tuple[int, int, int, int]],
    state: str,
    confidence: float,
    drowsy_counter: int,
    alarm_threshold: int,
    alarm_active: bool,
    fps: float
) -> np.ndarray:
    """
    Draws modern, high-contrast, informative overlays on the video frame.

    Colors:
    - Alert: Vibrant Green (0, 220, 0)
    - Drowsy: Bright Coral Red (0, 0, 240)
    - Warning: Vivid Amber/Yellow (0, 190, 255)
    """
    h, w, _ = frame.shape
    overlay = frame.copy()

    # Color scheme selection
    if state == "Drowsy":
        theme_color = (0, 0, 240) if alarm_active else (0, 165, 255)
    elif state == "Alert":
        theme_color = (0, 220, 50)
    else:
        theme_color = (180, 180, 180)

    # 1. Bounding Boxes
    if face_box is not None:
        fx, fy, fw, fh = face_box
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), theme_color, 2)
        c_len = min(fw // 5, 20)
        cv2.line(frame, (fx, fy), (fx + c_len, fy), theme_color, 4)
        cv2.line(frame, (fx, fy), (fx, fy + c_len), theme_color, 4)
        cv2.line(frame, (fx + fw, fy), (fx + fw - c_len, fy), theme_color, 4)
        cv2.line(frame, (fx + fw, fy), (fx + fw, fy + c_len), theme_color, 4)

    # Left & Right Eye Boxes
    for eye_box, tag in [(left_eye_box, "L-Eye"), (right_eye_box, "R-Eye")]:
        if eye_box is not None:
            ex, ey, ew, eh = eye_box
            cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), (255, 255, 0), 1)
            cv2.putText(frame, tag, (ex, ey - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)

    # 2. Semi-Transparent Top Dashboard
    cv2.rectangle(overlay, (0, 0), (w, 80), (20, 20, 20), -1)
    alpha = 0.75
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # 3. Status Badge
    cv2.putText(frame, "DRIVER STATUS:", (15, 30), cv2.FONT_HERSHEY_DUPLEX, 0.55, (200, 200, 200), 1)
    status_text = f"{state.upper()} ({confidence * 100:.1f}%)" if state != "Searching..." else state
    cv2.putText(frame, status_text, (155, 30), cv2.FONT_HERSHEY_DUPLEX, 0.75, theme_color, 2)

    # 4. Consecutive Drowsy Counter Progress Bar
    cv2.putText(frame, f"DROWSY FRAMES: {drowsy_counter}/{alarm_threshold}", (15, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    bar_x = 220
    bar_y = 50
    bar_w = 160
    bar_h = 14
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), 1)
    progress = min(drowsy_counter / max(alarm_threshold, 1), 1.0)
    fill_w = int(progress * bar_w)
    bar_color = (0, 220, 50) if progress < 0.5 else ((0, 165, 255) if progress < 1.0 else (0, 0, 255))
    cv2.rectangle(frame, (bar_x + 1, bar_y + 1), (bar_x + fill_w, bar_y + bar_h - 1), bar_color, -1)

    # 5. FPS Telemetry & Calibration Status (Top Right)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 110, 30), cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 255, 255), 1)
    cv2.putText(frame, "['C'] Recalibrate  ['Q'] Quit", (w - 240, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

    # 6. Flashing Alarm Warning Banner if Alarm is Active
    if alarm_active:
        banner_h = 60
        sub_overlay = frame.copy()
        cv2.rectangle(sub_overlay, (0, h - banner_h), (w, h), (0, 0, 220), -1)
        cv2.addWeighted(sub_overlay, 0.85, frame, 0.15, 0, frame)
        cv2.putText(
            frame,
            "*** WARNING: DROWSINESS DETECTED! WAKE UP! ***",
            (w // 2 - 270, h - 22),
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
    """
    Plays non-blocking audio alarms in a dedicated daemon thread.

    Why a separate thread?
    Audio playback functions (like winsound.Beep or PlaySound) block execution
    for their duration (e.g. 500ms). If executed in the main loop, the webcam
    video feed would freeze, dropping FPS to 1-2 FPS. By using a background
    thread, the webcam stream stays at a smooth 30+ FPS!
    """

    def __init__(self, wav_path: str = "outputs/alert.wav", beep_freq: int = 2500, beep_dur_ms: int = 400):
        self.wav_path = wav_path
        self.beep_freq = beep_freq
        self.beep_dur_ms = beep_dur_ms
        self.is_playing = False
        self._lock = threading.Lock()

    def _play_sound_worker(self):
        try:
            if HAS_WINSOUND:
                if os.path.exists(self.wav_path):
                    # Play WAV file asynchronously using SND_FILENAME
                    winsound.PlaySound(self.wav_path, winsound.SND_FILENAME)
                else:
                    # Built-in synthetic fallback beep
                    winsound.Beep(self.beep_freq, self.beep_dur_ms)
            else:
                # System bell on Linux/Mac
                print("\a", end="", flush=True)
                time.sleep(self.beep_dur_ms / 1000.0)
        except Exception as e:
            pass
        finally:
            with self._lock:
                self.is_playing = False

    def trigger(self):
        """Triggers the alarm if it is not already actively playing."""
        with self._lock:
            if not self.is_playing:
                self.is_playing = True
                thread = threading.Thread(target=self._play_sound_worker, daemon=True)
                thread.start()


if __name__ == "__main__":
    print("Testing Module Utilities...")
    dummy_crop = np.zeros((100, 100, 3), dtype=np.uint8)
    tensor = preprocess_roi(dummy_crop)
    print("Preprocessed tensor shape:", tensor.shape)
    alarm = AlarmManager()
    alarm.trigger()
    print("Alarm trigger tested.")
