# 🚗 Real-Time Driver Drowsiness Detection System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-DNN%20%2B%20Haar-5C3EE8.svg)](https://opencv.org/)
[![ONNX](https://img.shields.io/badge/ONNX-Deployment-005CED.svg)](https://onnx.ai/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A real-time Driver Drowsiness Detection System built with **Python**, **PyTorch**, **ONNX**, **MediaPipe**, and **OpenCV**. It combines a **3D Facial Landmark tracker** (measuring Eye Aspect Ratio, eye-blink blendshapes, yawning, and 3D head pitch for nodding off) with a **custom PyTorch/ONNX CNN** trained on the Driver Drowsiness Dataset (DDD). A temporal debounce counter suppresses quick blinks and triggers a non-blocking audible alarm only when drowsiness persists.

The CNN is trained in PyTorch on the **Driver Drowsiness Dataset (DDD)**, exported to a self-contained **3.22 MB ONNX** file, and served at inference time via **OpenCV's C++ DNN engine** alongside MediaPipe Face Landmarker (`models/face_landmarker.task`).

---

## 📋 Table of Contents
1. [Project Overview](#-project-overview)
2. [System Architecture](#-system-architecture)
3. [Technology Stack](#-technology-stack)
4. [Dataset Information & Splitting Strategy](#-dataset-information--splitting-strategy)
5. [Folder Structure](#-folder-structure)
6. [Installation & Quick Start](#-installation--quick-start)
7. [Full Training & Evaluation Pipeline](#-full-training--evaluation-pipeline)
8. [Experimental Results & Benchmarks](#-experimental-results--benchmarks)
9. [Limitations & Future Improvements](#-limitations--future-improvements)

---

## 🌟 Project Overview

Driver fatigue and microsleep contribute significantly to severe road accidents. This project implements a beginner-friendly, end-to-end computer vision pipeline designed to run in real time on standard CPU hardware:

- **Hybrid Multi-Cue Real-Time Detection:** Combines **MediaPipe 3D Face Landmarks** (Eye Aspect Ratio `EAR`, `eyeBlink` blendshapes, Mouth Aspect Ratio / `jawOpen` for yawning, and 3D **Head Pitch** for nodding down) with **`80×80` ONNX CNN** face classification.
- **Head-Down & Glasses Robust:** 3D landmarks continue tracking accurately when tilting the head down or wearing glasses, overcoming frontal Haar Cascade drop-offs.
- **Temporal Debouncing:** Tracks consecutive drowsy frames (`alarm_threshold=15`) so natural blinks do not cause false alarms.
- **Non-Blocking Audio Alarm:** Dispatches `outputs/alert.wav` (or system beep fallback) in a background daemon thread so video FPS stays smooth.

---

## 🏗️ System Architecture

```
Driver Drowsiness Dataset (DDD - 41,793 face images)
        │  python main.py --mode download-data
        ▼
dataset/raw/{alert,drowsy}
        │  python main.py --mode prep-data
        │  (80×80 grayscale, contiguous 70/15/15 chronological split per clip)
        ▼
dataset/processed/{train,val,test}/{alert,drowsy}
        │  python main.py --mode train
        │  (DrowsinessCNN: 1→16→32→64, Adam, RandomAffine + ColorJitter)
        ▼
models/best_model.pth ──export──► models/drowsiness_cnn.onnx (3.22 MB)
        │                                   │
        ├── evaluate.py (metrics & CM)      │
        ├── advanced.py (Grad-CAM & speed)  │
        └───────────────────────────────────▼
                        Webcam Stream (OpenCV VideoCapture)
                                    │
                                    ▼
             MediaPipe 3D Face Landmarker (+ Haar Fallback)
                    │                               │
                    ▼                               ▼
        EAR / Blink / Yawn / 3D Pitch    80×80 Face Crop → ONNX CNN
                    │                               │
                    └───────────────┬───────────────┘
                                    ▼
                    Temporal Debounce Counter (15 frames)
                         ├── < 15: Alert / Warning HUD
                         └── ≥ 15: !!! DROWSY !!! + Audio Alarm
```

### CNN Architecture (`DrowsinessCNN` — 843,106 Parameters)

| Stage | Layers | Output Shape |
| :--- | :--- | :--- |
| **Input** | Grayscale normalized face crop (`[-1, 1]`) | `(B, 1, 80, 80)` |
| **Block 1** | `Conv2d(1→16, 3×3, pad=1)` → `BatchNorm2d(16)` → `ReLU` → `MaxPool2d(2×2)` | `(B, 16, 40, 40)` |
| **Block 2** | `Conv2d(16→32, 3×3, pad=1)` → `BatchNorm2d(32)` → `ReLU` → `MaxPool2d(2×2)` | `(B, 32, 20, 20)` |
| **Block 3** | `Conv2d(32→64, 3×3, pad=1)` → `BatchNorm2d(64)` → `ReLU` → `MaxPool2d(2×2)` | `(B, 64, 10, 10)` |
| **Head** | `Flatten(6400)` → `Linear(6400→128)` → `ReLU` → `Dropout(0.5)` → `Linear(128→2)` | `(B, 2)` |

---

## 💻 Technology Stack

- **Python 3.10+**
- **PyTorch & Torchvision** (CNN training, `RandomAffine` / `ColorJitter` augmentations, checkpointing)
- **OpenCV (`opencv-python`)** (webcam capture, Haar Cascade face detection, DNN ONNX inference, HUD rendering)
- **ONNX** (portable 3.22 MB model serialization)
- **NumPy, Matplotlib, Scikit-Learn, PyArrow, tqdm**

---

## 📊 Dataset Information & Splitting Strategy

- **Dataset:** Driver Drowsiness Dataset (DDD), containing **41,793 real driver face images** (`19,445` Alert / Non-Drowsy, `22,348` Drowsy) across 28 subject/clip prefixes (`227×227` RGB face crops).
- **Source:** Public Hugging Face Parquet mirror (`akahana/Driver-Drowsiness-Dataset`) of the Kaggle DDD benchmark (Paper DOI: `10.1007/978-981-33-6893-4_6`), or import a manually downloaded Kaggle DDD folder (`--source`).
- **Leakage-Safe Splitting:** Because DDD consists of sequential video frames per subject clip, [src/dataset.py](src/dataset.py) sorts each clip chronologically and assigns **contiguous 70% / 15% / 15% temporal blocks** (`sample_step=2`, `20,897` images total) to `train` (`14,601`), `val` (`3,113`), and `test` (`3,183`).
- *(Note: `dataset/` is excluded from Git via `.gitignore` to keep the repository lightweight; run `--mode download-data` to fetch it locally.)*

---

## 📁 Folder Structure

```
DL/
├── models/
│   ├── best_model.pth                     # Trained PyTorch checkpoint (Epoch 10)
│   ├── drowsiness_cnn.onnx                # Exported ONNX model (3.22 MB)
│   ├── face_landmarker.task               # MediaPipe 3D Face Landmarker (3.76 MB)
│   ├── haarcascade_frontalface_default.xml
│   └── haarcascade_eye.xml
├── outputs/
│   ├── alert.wav                          # Audible warning sound
│   ├── training_curves.png                # Loss & Accuracy curves
│   ├── training_log.csv                   # Per-epoch metrics
│   ├── confusion_matrix.png               # Test set confusion matrix
│   ├── misclassified.png                  # Grid of test errors
│   ├── evaluation_report.txt              # Precision, Recall, F1 summary
│   └── gradcam_sample.png                 # Grad-CAM interpretability maps
├── notebooks/
│   └── driver_drowsiness_exploration.ipynb
├── src/
│   ├── download_dataset.py                # Download/import DDD dataset
│   ├── dataset.py                         # Preprocessing, splitting & DataLoaders
│   ├── model.py                           # DrowsinessCNN architecture
│   ├── train.py                           # PyTorch training & checkpointing
│   ├── evaluate.py                        # Metrics, CM & misclassified grid
│   ├── inference.py                       # Real-time OpenCV DNN / PyTorch webcam loop
│   ├── utils.py                           # ROI preprocessing, HUD & AlarmManager
│   └── advanced.py                        # ONNX export, Grad-CAM & benchmarks
├── main.py                                # Unified CLI runner
├── requirements.txt
├── LICENSE
└── README.md
```

---

## ⚙️ Installation & Quick Start

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```
*(For inference only using the included ONNX model, `opencv-python` and `numpy` are sufficient; PyTorch is used as fallback and for training/Grad-CAM.)*

### 2. Run Real-Time Webcam Detection (Pre-Trained Model Included)
```powershell
python main.py --mode webcam --alarm-threshold 12
```
Optional flags:
- `--video-source 0` (webcam index or path to a video file)
- `--save-video outputs/demo.avi` (record annotated output video)
- Press **`c`** to reset eye/head baseline, or **`q`** / **`ESC`** to quit.

### 3. Run the Browser Web Dashboard (FastAPI Frontend)
```powershell
python main.py --mode web
```
Then open `http://127.0.0.1:8000` in your browser for live video streaming, Start/Stop/Recalibrate buttons, an adjustable alarm threshold slider, and real-time EAR / Pitch / CNN telemetry.

### 4. Headless Simulation Test (No Webcam Needed)
```powershell
python main.py --mode simulation
```

---

## 🚀 Full Training & Evaluation Pipeline

```powershell
# 1. Download & extract DDD (41,793 real face images)
python main.py --mode download-data
# Or import a manually downloaded Kaggle DDD folder:
# python main.py --mode download-data --source path/to/DDD

# 2. Preprocess into 80x80 grayscale train/val/test blocks
python main.py --mode prep-data

# 3. Train DrowsinessCNN
python main.py --mode train --epochs 12 --batch-size 128 --lr 0.001

# 4. Evaluate on unseen test split
python main.py --mode evaluate

# 5. Export ONNX, generate Grad-CAM heatmaps, & run speed benchmarks
python main.py --mode advanced
```

---

## 📈 Experimental Results & Benchmarks

### Held-Out Test Set Evaluation (`3,183` images: `1,481` Alert, `1,702` Drowsy)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Overall Accuracy** | **97.58%** | `3,106 / 3,183` correct predictions |
| **Alert Precision / Recall** | **97.76% / 97.03%** | `1,437` True Negatives, `44` False Positives |
| **Drowsy Precision / Recall** | **97.43% / 98.06%** | `1,669` True Positives, `33` False Negatives (safety-critical) |
| **Macro F1-Score** | **0.9757** | Balanced performance across both classes |

### CPU Inference Latency Benchmark (`200` runs, batch size 1, `1×80×80` input)

| Runtime Engine | Mean Latency | P50 Latency | P95 Latency | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch CPU** | 4.23 ms | 3.08 ms | 8.98 ms | **236.3 FPS** |
| **OpenCV DNN (ONNX)** | **0.80 ms** | **0.71 ms** | **1.19 ms** | **1,256.1 FPS** |

---

## ⚠️ Limitations & Future Improvements

- **Extreme Angles & Sunglasses:** Frontal Haar Cascade loses tracking under severe head yaw (`>45°`), and dark sunglasses obscure eye closure.
- **Nighttime Lighting:** Optical webcams lose contrast in near-total darkness; a Near-Infrared (NIR) camera improves nighttime robustness.
- **Future Work:** Integrate lightweight 3D facial landmarks (EAR/MAR fusion), head-pose pitch tracking for nodding, and INT8 quantization for embedded deployment (e.g., Raspberry Pi).
