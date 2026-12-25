# Real-Time Driver Drowsiness Detection System (Version 2)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-DNN-5C3EE8.svg)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-FaceLandmarker-0097A7.svg)](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
[![ONNX](https://img.shields.io/badge/ONNX-Deployment-005CED.svg)](https://onnx.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Dashboard-009688.svg)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A beginner-friendly, real-time Driver Drowsiness Detection System built with **Python**, **PyTorch**, **ONNX**, **MediaPipe**, **OpenCV**, and **FastAPI**. It combines two complementary cues—**Eye Aspect Ratio (EAR)** computed from MediaPipe facial landmarks and **CNN alert/drowsy classification** on cropped faces—to detect sustained drowsiness while filtering out normal blinking via a temporal debounce counter.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Simplified System Architecture](#simplified-system-architecture)
3. [Technologies & Responsibilities](#technologies--responsibilities)
4. [Dataset Information & Splitting Strategy](#dataset-information--splitting-strategy)
5. [CNN Architecture](#cnn-architecture)
6. [Training & Evaluation Pipeline](#training--evaluation-pipeline)
7. [Real-Time Inference, EAR, & Hybrid Logic](#real-time-inference-ear--hybrid-logic)
8. [Debounce Counter & Audio Alarm](#debounce-counter--audio-alarm)
9. [FastAPI Web Dashboard](#fastapi-web-dashboard)
10. [Folder Structure](#folder-structure)
11. [Installation & Execution Instructions](#installation--execution-instructions)
12. [Existing Model Evaluation & Latency Results](#existing-model-evaluation--latency-results)
13. [Limitations](#limitations)

---

## Project Overview

Driver fatigue and microsleep are leading causes of severe road accidents. This project provides a clean, modular deep learning and computer vision pipeline suitable for learning and technical interviews:

- **Two-Cue Real-Time Detection:** Uses **MediaPipe Face Landmarker** for face localization and **Eye Aspect Ratio (EAR)** measurement, paired with a custom **`DrowsinessCNN`** model classifying cropped face regions as **Alert (`0`)** or **Drowsy (`1`)**.
- **Portable ONNX Deployment:** Trains in PyTorch, exports to a self-contained **3.22 MB** ONNX graph (`models/drowsiness_cnn.onnx`), and runs inference through **OpenCV DNN** on CPU (with PyTorch kept as a simple fallback).
- **Blink-Resistant Alarm System:** Uses a temporal counter (`+1` per drowsy frame, `-4` per alert/no-face frame, default threshold `15`) and plays `outputs/alert.wav` on a non-blocking background thread.
- **Browser Dashboard:** Includes an optional **FastAPI** web dashboard (`web_app.py`) streaming live MJPEG video and real-time telemetry.

---

## Simplified System Architecture

```text
Webcam Capture (OpenCV VideoCapture)
      │
      ▼
OpenCV Frame Processing (BGR -> RGB)
      │
      ▼
MediaPipe Face Landmarker (Face Box + Eye Landmarks)
      │
      ├── No Face Found ──► Status: "No Face Detected" (decay counter, stop alarm)
      │
      ▼ Face Detected
 ┌────────────────────────────────┬────────────────────────────────┐
 │ EAR Calculation                │ CNN Prediction                 │
 │ 6 landmarks per eye            │ Crop -> Grayscale -> 80x80     │
 │ (mean left & right EAR)        │ Normalize [-1,1] -> ONNX CNN   │
 └────────────────────────────────┴────────────────────────────────┘
                                  │
                                  ▼
                    Hybrid OR Decision Logic
            (eyes_closed = ear < 0.21) OR (cnn_prob >= 0.85)
                                  │
                                  ▼
               Drowsiness Counter (+1 drowsy / -4 alert)
                     (Default Alarm Threshold: 15)
                                  │
                                  ▼
                 Background Audio Alarm (outputs/alert.wav)
                                  │
                                  ▼
                OpenCV HUD & FastAPI Web Dashboard
```

---

## Technologies & Responsibilities

| Technology | Responsibility in This Project |
| :--- | :--- |
| **Python** | Core application runtime and orchestration |
| **PyTorch** | Custom CNN definition (`DrowsinessCNN`), training loop, checkpointing, and inference fallback |
| **Torchvision** | Data transforms (`Grayscale`, `Resize`, `RandomAffine`, `RandomHorizontalFlip`, `ColorJitter`, `Normalize`) and `ImageFolder` loaders |
| **Custom CNN (`DrowsinessCNN`)** | Lightweight 3-block convolutional classifier for Alert vs. Drowsy faces |
| **OpenCV (`opencv-python`)** | Webcam capture, ROI cropping/resizing, primary ONNX DNN inference, and HUD rendering |
| **MediaPipe** | Face detection, face bounding box extraction, and facial landmarks for EAR calculation (`FaceLandmarker` with blendshapes and transformation matrices disabled) |
| **ONNX** | Exporting trained PyTorch weights to a portable `drowsiness_cnn.onnx` graph |
| **NumPy** | Image array normalization, tensor conversion, EAR vector math, and latency statistics |
| **Scikit-learn** | Precision, Recall, F1-score, and Confusion Matrix evaluation |
| **Matplotlib** | Plotting training/validation curves, confusion matrix heatmaps, and misclassified sample grids |
| **FastAPI** | Serving the web UI, MJPEG `/video_feed`, JSON `/status` telemetry, and `/start`, `/stop`, `/config` endpoints |
| **Multithreading** | Keeping camera capture/inference, FastAPI serving, and audio alarm playback responsive and non-blocking |

---

## Dataset Information & Splitting Strategy

- **Dataset:** Driver Drowsiness Dataset (DDD), containing **41,793** face images (`19,445` Alert / Non-Drowsy, `22,348` Drowsy) across 28 subject/clip prefixes (`227x227` RGB face crops).
- **Source:** Public Hugging Face Parquet mirror (`akahana/Driver-Drowsiness-Dataset`) of the Kaggle DDD dataset, or an imported local Kaggle DDD folder via `--source`.
- **Preprocessing (`src/dataset.py`):**
  - Images are converted to grayscale, resized to **`80x80`**, subsampled (`sample_step=2`, yielding `20,897` images total), and normalized to **`[-1, 1]`** (`mean=[0.5], std=[0.5]`).
  - Training data uses `RandomAffine` (rotation ±15°, translation ±10%, scale 0.85–1.15, simulating small face bounding-box jitter), `RandomHorizontalFlip`, and `ColorJitter`. Validation and test splits remain unaugmented.
- **Chronological Split & Leakage Note:** Because DDD frames come from continuous video clips, `src/dataset.py` groups images by subject/clip prefix, sorts numerically by frame index, and assigns contiguous **70% / 15% / 15%** temporal blocks (`14,601` train, `3,113` validation, `3,183` test).
  - **Important Limitation:** Chronological block splitting reduces random adjacent-frame leakage between train and test, **but it does not provide subject-independent evaluation** (frames from different temporal portions of the same driver clip still appear across splits).

---

## CNN Architecture

`DrowsinessCNN` (`src/model.py`, **843,106** parameters) maps a `1x80x80` grayscale face image to two output logits (**Class 0: Alert**, **Class 1: Drowsy**):

| Stage | Layers | Output Shape |
| :--- | :--- | :--- |
| **Input** | Grayscale normalized face crop (`[-1, 1]`) | `(B, 1, 80, 80)` |
| **Block 1** | `Conv2d(1->16, 3x3, pad=1)` -> `BatchNorm2d(16)` -> `ReLU` -> `MaxPool2d(2x2)` | `(B, 16, 40, 40)` |
| **Block 2** | `Conv2d(16->32, 3x3, pad=1)` -> `BatchNorm2d(32)` -> `ReLU` -> `MaxPool2d(2x2)` | `(B, 32, 20, 20)` |
| **Block 3** | `Conv2d(32->64, 3x3, pad=1)` -> `BatchNorm2d(64)` -> `ReLU` -> `MaxPool2d(2x2)` | `(B, 64, 10, 10)` |
| **Head** | `Flatten(6400)` -> `Linear(6400->128)` -> `ReLU` -> `Dropout(0.5)` -> `Linear(128->2)` | `(B, 2)` |

---

## Training & Evaluation Pipeline

The training and evaluation pipeline (`src/train.py`, `src/evaluate.py`) operates independently of real-time inference:

- **Loss & Optimizer:** `CrossEntropyLoss` + `Adam` optimizer (`lr=0.001` default).
- **Checkpointing:** Saves `models/best_model.pth` whenever validation accuracy reaches a new best, and exports `outputs/training_curves.png` and `outputs/training_log.csv`.
- **Evaluation:** Computes overall accuracy, per-class precision/recall/F1-score (`outputs/evaluation_report.txt`), confusion matrix (`outputs/confusion_matrix.png`), and most uncertain errors (`outputs/misclassified.png`) on the held-out test set.

---

## Real-Time Inference, EAR, & Hybrid Logic

### 1. ONNX Inference Flow (`src/inference.py`, `src/utils.py`, `src/advanced.py`)
```text
Detected Face ROI (from MediaPipe bounding box)
      │
      ▼
Grayscale Conversion -> Resize to 80x80 -> Normalize to [-1, 1]
      │
      ▼
OpenCV DNN ONNX Inference (models/drowsiness_cnn.onnx) [or PyTorch fallback]
      │
      ▼
Softmax Probabilities -> Alert (0) / Drowsy (1) Confidence
```
Training (`src/dataset.py`) and inference (`preprocess_roi` in `src/utils.py`) use identical grayscale conversion, `80x80` resizing, `[0, 1]` scaling, and `(x - 0.5) / 0.5` normalization.

### 2. EAR-Based Eye Closure Detection
MediaPipe Face Landmarker (`models/face_landmarker.task`) runs with `output_face_blendshapes=False` and `output_facial_transformation_matrixes=False`. Six landmarks per eye are extracted to compute the Eye Aspect Ratio (`EAR`):

$$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \|p_1 - p_4\|}$$

The left and right EAR values are averaged. When eyes are open, vertical distances stay relatively large; when eyes close, the numerator drops toward zero.

### 3. Hybrid OR Decision Logic
Each frame with a detected face is evaluated using configurable starting thresholds (`ear_threshold = 0.21`, `cnn_threshold = 0.85`):

```python
eyes_closed = ear < ear_threshold
cnn_drowsy = drowsy_probability >= cnn_threshold
is_drowsy = eyes_closed or cnn_drowsy
```

- **Detection Reasons Reported:** `"Eyes Closed"`, `"CNN Detection"`, or `"Eyes Closed + CNN Detection"`.
- **Missing Face Behavior:** When MediaPipe detects no face, the frame reports `"No Face Detected"`, stops accumulating drowsiness evidence, decrements the counter safely, and turns off the alarm if it falls below threshold.
- **Note on Thresholds:** Default values (`ear_threshold=0.21`, `cnn_threshold=0.85`) are configurable starting values for testing—not universally validated constants across all cameras, lighting conditions, or drivers.

---

## Debounce Counter & Audio Alarm

To prevent natural blinks from causing false alarms:
- **Drowsy frame:** `drowsy_counter = min(alarm_threshold, drowsy_counter + 1)`
- **Alert or No Face frame:** `drowsy_counter = max(0, drowsy_counter - 4)`
- **Alarm state:** Active whenever `drowsy_counter >= alarm_threshold` (consistent default: **`15`** across CLI, detector, backend, and web UI); stops immediately when the counter drops below `alarm_threshold`.
- **FPS Dependence:** Because the threshold counts frames rather than wall-clock seconds, actual trigger delay depends on processed FPS (e.g., `15` frames is ~`0.5s` at `30 FPS`, or ~`1.0s` at `15 FPS`).
- **Audio Threading:** `AlarmManager` (`src/utils.py`) manages a single daemon playback thread so audio warning (`outputs/alert.wav`, or Windows beep fallback) does not stall frame capture or inference, and cleans up on shutdown.

---

## FastAPI Web Dashboard

Launch `python main.py --mode web` and visit `http://127.0.0.1:8000`:

- **Live View:** Real-time MJPEG stream (`/video_feed`) with MediaPipe face box, eye contours, and status HUD.
- **Live Telemetry (`/status`):** Alert / Drowsy / No Face Detected badge, EAR value, CNN drowsy probability %, Stream FPS, drowsiness counter progress bar, alarm status (`ACTIVE` / `OFF`), and detection reason.
- **Controls:** Start Camera (`/start`), Stop Camera (`/stop`), and configurable Alarm Threshold slider (`5–30`, default `15`, `/config`).

---

## Folder Structure

```text
DL/
├── src/
│   ├── download_dataset.py     # Download/import DDD dataset
│   ├── dataset.py              # Chronological split, augmentation, & DataLoaders
│   ├── model.py                # DrowsinessCNN (80x80 grayscale CNN)
│   ├── train.py                # PyTorch training & checkpoint saving
│   ├── evaluate.py             # Test metrics, confusion matrix, & error grid
│   ├── inference.py            # MediaPipe EAR + ONNX/PyTorch hybrid detector
│   ├── utils.py                # ROI preprocessing, EAR math, HUD, & AlarmManager
│   └── advanced.py             # ONNX export, OpenCV DNN wrapper, & CPU benchmark
├── models/
│   ├── best_model.pth          # Trained PyTorch weights
│   ├── drowsiness_cnn.onnx     # Exported ONNX model (~3.22 MB)
│   └── face_landmarker.task    # MediaPipe Face Landmarker bundle
├── outputs/
│   ├── alert.wav               # Audio alarm asset
│   ├── training_curves.png     # Loss & accuracy plots
│   ├── training_log.csv        # Per-epoch training metrics
│   ├── confusion_matrix.png    # Held-out test confusion matrix
│   ├── misclassified.png       # Grid of highest-confidence test mistakes
│   └── evaluation_report.txt   # Saved precision, recall, F1 summary
├── web/
│   └── index.html              # FastAPI dashboard frontend
├── notebooks/
│   └── driver_drowsiness_exploration.ipynb
├── main.py                     # Unified CLI runner
├── web_app.py                  # FastAPI streaming backend
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation & Execution Instructions

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Run Real-Time Webcam Detection (Pre-Trained Models Included)
```powershell
python main.py --mode webcam
```
Optional flags:
- `--alarm-threshold 15` (consecutive drowsy frames before triggering the alarm)
- `--video-source 0` (webcam index or path to a video file)
- `--save-video outputs/demo.avi` (record annotated video)
- Press **`q`** or **`ESC`** to exit.

### 3. Run the FastAPI Web Dashboard
```powershell
python main.py --mode web
```
Then open `http://127.0.0.1:8000` in your browser and click **Start Camera**.

### 4. Headless Logic Simulation (No Webcam Required)
```powershell
python main.py --mode simulation
```

### 5. Full Training, Evaluation, & Export Pipeline (Optional)
```powershell
# 1. Download/extract DDD (or use --source path/to/DDD for local files)
python main.py --mode download-data

# 2. Preprocess into 80x80 grayscale chronological splits
python main.py --mode prep-data

# 3. Train DrowsinessCNN
python main.py --mode train --epochs 12 --batch-size 64 --lr 0.001

# 4. Evaluate on held-out test split
python main.py --mode evaluate

# 5. Export ONNX model & benchmark PyTorch vs OpenCV DNN CPU speed
python main.py --mode advanced
```

---

## Existing Model Evaluation & Latency Results

> **Important Distinction:** The metrics below evaluate the standalone **`DrowsinessCNN` classifier** on static `80x80` cropped images from the DDD held-out test split (`outputs/evaluation_report.txt`) and single-image CNN forward latency (`src/advanced.py`). They do **not** measure end-to-end real-world performance of the full real-time pipeline (MediaPipe landmarking + EAR threshold + CNN + temporal debounce) under live driving conditions.

### Held-Out DDD Test Set (`3,183` static images: `1,481` Alert, `1,702` Drowsy)

| Metric | Value | Details |
| :--- | :---: | :--- |
| **Overall Accuracy** | **97.58%** | `3,106 / 3,183` correct predictions |
| **Alert Precision / Recall** | **97.76% / 97.03%** | `1,437` True Negatives, `44` False Positives |
| **Drowsy Precision / Recall** | **97.43% / 98.06%** | `1,669` True Positives, `33` False Negatives |
| **Macro F1-Score** | **0.9757** | Balanced score across both classes |

### Single-Frame CNN CPU Benchmark (`1x80x80` input, batch size `1`, `200` runs)

| Runtime Engine | Mean Latency | P50 Latency | P95 Latency | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch CPU** | 4.23 ms | 3.08 ms | 8.98 ms | 236.3 FPS |
| **OpenCV DNN (ONNX)** | 0.80 ms | 0.71 ms | 1.19 ms | 1,256.1 FPS |

---

## Limitations

- **Not Subject-Independent:** DDD splits are chronological blocks within subject clips, so accuracy on completely unseen individuals and lighting environments can differ from test-set accuracy.
- **FPS-Dependent Timing:** Frame-based debounce counting (`alarm_threshold=15`) changes duration in seconds if hardware FPS varies.
- **Lighting & Occlusions:** Low-light conditions, harsh glare, sunglasses, or extreme face angles can degrade MediaPipe landmark detection or CNN face classification.
- **Untuned Default Thresholds:** `ear_threshold=0.21` and `cnn_threshold=0.85` are starting defaults and may require adjustment for individual drivers or cameras.
