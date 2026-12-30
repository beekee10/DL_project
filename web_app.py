"""
web_app.py - Optional FastAPI Web Dashboard for Driver Drowsiness Detection.

Provides a lightweight browser dashboard (`http://127.0.0.1:8000`) with:
  - GET  /           -> HTML dashboard page
  - GET  /video_feed -> Live MJPEG webcam stream with HUD overlays
  - GET  /status     -> Live JSON telemetry
  - POST /start      -> Start webcam detection
  - POST /stop       -> Stop webcam detection and release camera/audio resources
  - POST /config     -> Update alarm threshold (consecutive drowsy frames)
"""

from contextlib import asynccontextmanager
import os
import sys
import threading
import time
from typing import Any, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
import uvicorn

from src.inference import DrowsinessDetector
from src.utils import draw_detection_hud


class CameraSessionManager:
    """Thread-safe webcam and PyTorch detector manager for the FastAPI dashboard."""

    def __init__(self, video_source: int = 0, alarm_threshold: int = 15):
        self.video_source = video_source
        self.alarm_threshold = alarm_threshold
        self.detector: Optional[DrowsinessDetector] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.latest_jpeg: Optional[bytes] = None
        self.telemetry: Dict[str, Any] = {
            "running": False,
            "state": "Stopped",
            "reason": "",
            "confidence": 0.0,
            "ear": None,
            "cnn_prob": None,
            "fps": 0.0,
            "drowsy_counter": 0,
            "alarm_threshold": alarm_threshold,
            "alarm_active": False,
            "total_frames": 0,
            "drowsy_frames": 0,
            "alarm_triggers": 0,
        }

    def _ensure_detector(self):
        if self.detector is None:
            self.detector = DrowsinessDetector(alarm_threshold=self.alarm_threshold)

    def _reset_telemetry_stopped(self):
        self.latest_jpeg = None
        self.telemetry["running"] = False
        self.telemetry["alarm_active"] = False
        self.telemetry["drowsy_counter"] = 0
        self.telemetry["state"] = "Stopped"
        self.telemetry["reason"] = ""
        self.telemetry["confidence"] = 0.0
        self.telemetry["ear"] = None
        self.telemetry["cnn_prob"] = None
        self.telemetry["fps"] = 0.0

    def start(self):
        with self._lock:
            if self.running:
                return
            self._ensure_detector()
            self.detector.alarm_threshold = self.alarm_threshold
            self.detector.drowsy_counter = 0
            self.detector.alarm_active = False

            self.cap = cv2.VideoCapture(self.video_source)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = None
                raise RuntimeError(f"Could not open video source {self.video_source}.")

            self.running = True
            self.latest_jpeg = None
            self.telemetry["running"] = True
            self.telemetry["state"] = "Starting"
            self.telemetry["reason"] = ""
            self.telemetry["confidence"] = 0.0
            self.telemetry["ear"] = None
            self.telemetry["cnn_prob"] = None
            self.telemetry["fps"] = 0.0
            self.telemetry["drowsy_counter"] = 0
            self.telemetry["alarm_active"] = False
            self.telemetry["total_frames"] = 0
            self.telemetry["drowsy_frames"] = 0
            self.telemetry["alarm_triggers"] = 0
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()

    def stop(self):
        with self._lock:
            self.running = False
            self._reset_telemetry_stopped()
            if self.detector is not None:
                self.detector.alarm_manager.stop()
                self.detector.drowsy_counter = 0
                self.detector.alarm_active = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._lock:
            self._reset_telemetry_stopped()
            if self.detector is not None:
                self.detector.alarm_manager.stop()
                self.detector.drowsy_counter = 0
                self.detector.alarm_active = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def close(self):
        self.stop()
        if self.detector is not None:
            self.detector.close()
            self.detector = None

    def set_threshold(self, threshold: int):
        self.alarm_threshold = max(3, min(60, threshold))
        self.telemetry["alarm_threshold"] = self.alarm_threshold
        if self.detector is not None:
            self.detector.alarm_threshold = self.alarm_threshold

    def _capture_loop(self):
        fps_tracker = []
        prev_time = time.time()
        was_alarm = False

        try:
            while self.running and self.cap is not None:
                ret, frame = self.cap.read()
                if not ret:
                    time.sleep(0.02)
                    continue

                curr_time = time.time()
                fps = 1.0 / max(curr_time - prev_time, 1e-4)
                prev_time = curr_time
                fps_tracker.append(fps)
                if len(fps_tracker) > 30:
                    fps_tracker.pop(0)
                avg_fps = sum(fps_tracker) / len(fps_tracker)

                state, reason, conf, face_box, ear, cnn_prob, eye_contours = self.detector.process_frame(frame)
                annotated = draw_detection_hud(
                    frame=frame,
                    face_box=face_box,
                    state=state,
                    reason=reason,
                    confidence=conf,
                    drowsy_counter=self.detector.drowsy_counter,
                    alarm_threshold=self.detector.alarm_threshold,
                    alarm_active=self.detector.alarm_active,
                    fps=avg_fps,
                    ear=ear,
                    cnn_drowsy_prob=cnn_prob,
                    eye_contours=eye_contours,
                )

                ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                with self._lock:
                    if not self.running:
                        break
                    if ok:
                        self.latest_jpeg = encoded.tobytes()
                    self.telemetry["total_frames"] += 1
                    if state == "Drowsy":
                        self.telemetry["drowsy_frames"] += 1
                    if self.detector.alarm_active and not was_alarm:
                        self.telemetry["alarm_triggers"] += 1
                    was_alarm = self.detector.alarm_active
                    self.telemetry.update({
                        "running": self.running,
                        "state": state,
                        "reason": reason,
                        "confidence": float(conf),
                        "ear": float(ear) if ear is not None else None,
                        "cnn_prob": float(cnn_prob) if cnn_prob is not None else None,
                        "fps": float(avg_fps),
                        "drowsy_counter": int(self.detector.drowsy_counter),
                        "alarm_threshold": int(self.detector.alarm_threshold),
                        "alarm_active": bool(self.detector.alarm_active),
                    })
        finally:
            if self.detector is not None:
                self.detector.alarm_manager.stop()


session = CameraSessionManager()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    session.close()


app = FastAPI(title="Driver Drowsiness Detection Dashboard", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/start")
def start_camera():
    try:
        session.start()
        return {"ok": True}
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e)})


@app.post("/stop")
def stop_camera():
    session.stop()
    return {"ok": True}


@app.post("/config")
def update_config(threshold: int = Query(15, ge=3, le=60)):
    session.set_threshold(threshold)
    return {"ok": True, "alarm_threshold": session.alarm_threshold}


@app.get("/status")
def get_status():
    return JSONResponse(content=session.telemetry)


@app.get("/video_feed")
def video_feed():
    def frame_generator():
        while session.running:
            frame_bytes = session.latest_jpeg
            if frame_bytes is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
            time.sleep(0.03)

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


def run_web_server(host: str = "127.0.0.1", port: int = 8000, video_source: int = 0, alarm_threshold: int = 15):
    session.video_source = int(video_source) if str(video_source).isdigit() else video_source
    session.set_threshold(alarm_threshold)
    print("\n" + "=" * 65)
    print(f"Web Dashboard running at: http://{host}:{port}")
    print("Open that URL in your browser and click 'Start Camera'.")
    print("Press Ctrl+C in terminal to stop the server.")
    print("=" * 65 + "\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    run_web_server()
