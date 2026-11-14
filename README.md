# 🚗 Real-Time Driver Drowsiness Detection System

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8.svg)](https://opencv.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, real-time Computer Vision and Deep Learning system designed to prevent traffic accidents caused by driver fatigue and microsleep. Built with **Python**, **PyTorch**, and **OpenCV**, this system detects a driver's face, isolates the eye region of interest (ROI), classifies ocular alertness using a custom Convolutional Neural Network (CNN), tracks consecutive drowsy states, and sounds an audio alarm when prolonged drowsiness is detected.

---

## 📋 Table of Contents
1. [Project Overview](#-project-overview)
2. [Problem Statement & Impact](#-problem-statement--impact)
3. [System Architecture](#-system-architecture)
4. [Technology Stack](#-technology-stack)
5. [Dataset Information & License](#-dataset-information--license)
6. [Folder Structure](#-folder-structure)
7. [Installation & Setup](#-installation--setup)
8. [Usage Guide](#-usage-guide)
   - [Data Preparation](#1-dataset-preparation)
   - [Model Training](#2-model-training)
   - [Model Evaluation](#3-model-evaluation)
   - [Webcam Live Detection](#4-real-time-webcam-detection)
   - [Simulation Mode](#5-simulation-mode-test)
   - [Advanced Features (ONNX, OpenCV DNN, Grad-CAM)](#6-advanced-features)
9. [Experimental Results & Evaluation](#-experimental-results--evaluation)
10. [Benchmark & Latency Analysis](#-benchmark--latency-analysis)
11. [Limitations](#-limitations)
12. [Future Improvements](#-future-improvements)
13. [Interview Preparation Guide](#-interview-preparation-guide)

---

## 🌟 Project Overview

Driver fatigue and microsleep contribute to approximately 20% of all severe vehicular accidents worldwide. A driver experiencing microsleep may close their eyes for 1 to 3 seconds—during which a vehicle traveling at 100 km/h covers up to 83 meters completely unguided.

This system addresses this critical safety challenge by deploying an automated, real-time computer vision pipeline that runs at **300+ FPS on standard CPU hardware**. It continually analyzes facial and eye dynamics, distinguishes harmless natural blinks (100–300 ms) from genuine drowsiness (>500 ms), and sounds a non-blocking audio alarm to alert the driver before an incident occurs.

---

## 🎯 Problem Statement & Impact

- **Challenge:** Driver fatigue degrades alertness, cognitive response, and motor control.
- **Goal:** Develop an embedded-friendly, high-accuracy binary classifier (`Alert` vs. `Drowsy`) operating on webcam streams with zero external cloud dependencies.
- **Core Engineering Constraint:** High recall for the `Drowsy` class is non-negotiable. A False Positive (sounding an alarm when the driver is alert) is a mild inconvenience; a False Negative (failing to alarm when the driver is asleep) is potentially fatal.

---

## 🏗️ System Architecture

The end-to-end system operates across five core stages:

```
[ Webcam / Video Stream (30 FPS) ]
               │
               ▼
   ┌───────────────────────┐
   │ OpenCV Frame Capture  │
   └───────────┬───────────┘
               │
               ▼
   ┌─────────────────────────────────────────────────────────┐
   │ Face Detection (OpenCV Haar Cascade)                    │
   │ Detects driver's face bounding box (x, y, w, h)         │
   └───────────────────────────┬─────────────────────────────┘
                               │
                               ▼
   ┌─────────────────────────────────────────────────────────┐
   │ Eye Band ROI Extraction                                 │
   │ Upper-middle face crop: y + 0.20*h to y + 0.55*h        │
   │ Avoids closed-eye detection failure of Haar Eye filters │
   └───────────────────────────┬─────────────────────────────┘
                               │
                               ▼
   ┌─────────────────────────────────────────────────────────┐
   │ Input Preprocessing Pipeline                            │
   │ BGR -> Grayscale -> Resize (64x64) -> Normalize [-1, 1] │
   └───────────────────────────┬─────────────────────────────┘
                               │
                               ▼
   ┌─────────────────────────────────────────────────────────┐
   │ Custom Drowsiness CNN (PyTorch / ONNX)                  │
   │ 3 Conv-BN-ReLU-MaxPool Blocks + Dropout(0.5) + Linear   │
   │ Output: Logits -> Softmax Probabilities                 │
   └───────────────────────────┬─────────────────────────────┘
                               │
                               ▼
   ┌─────────────────────────────────────────────────────────┐
   │ Temporal State & Consecutive Frame Counter             │
   │ If Drowsy: Counter += 1 | If Alert: Counter -= 1        │
   └───────────────────────────┬─────────────────────────────┘
                               │
                 ┌─────────────┴─────────────┐
                 │                           │
          Counter >= 15               Counter < 15
                 │                           │
                 ▼                           ▼
   ┌───────────────────────────┐   ┌───────────────────────────┐
   │ Asynchronous Audio Alarm  │   │ Normal HUD Overlay        │
   │ (Threaded winsound / WAV) │   │ Green Status + Safe FPS   │
   │ + Flashing Red Banner HUD │   └───────────────────────────┘
   └───────────────────────────┘
```

---

## 💻 Technology Stack

| Layer | Technology | Justification |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Clean syntax, industry standard for ML/DL pipelines. |
| **Deep Learning** | PyTorch (`torch`, `torchvision`) | Dynamic computational graphs, modular `nn.Module`, readable training loop. |
| **Computer Vision** | OpenCV (`opencv-python`) | High-speed video I/O, Haar cascade detection, frame rendering. |
| **Numerical Processing** | NumPy | Array manipulations, tensor conversions, fast numerical slicing. |
| **Visualization** | Matplotlib | High-resolution training curves, confusion matrix heatmaps. |
| **Evaluation Metrics** | Scikit-Learn | Precision, Recall, F1-score, Confusion Matrix. |
| **Deployment & Edge** | ONNX & OpenCV DNN | Cross-platform model serialization, zero-PyTorch C++ edge runtime. |

---

## 📊 Dataset Information & License

The project utilizes ocular state datasets derived from the **MRL Eye Dataset** (Media Research Lab) and curated open-source driver blink benchmarks:
- **Reference Dataset:** MRL Eye Dataset (Media Research Lab, VSB - Technical University of Ostrava).
- **License:** Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- **Input Modality:** Grayscale infrared and optical eye crops captured under varied illumination, subject genders, head poses, and optical reflections.
- **Classes Supported:**
  1. `Alert` (Class Index 0): Open eye state with visible iris, pupil, and distinct sclera boundary.
  2. `Drowsy` (Class Index 1): Closed or semi-closed eyelid slit indicating fatigue or microsleep.
- **Dataset Partitioning:**
  - **Training Set (70%):** 1,260 images (630 Alert, 630 Drowsy)
  - **Validation Set (15%):** 270 images (135 Alert, 135 Drowsy)
  - **Testing Set (15%):** 270 images (135 Alert, 135 Drowsy)
- **Built-in Fallback:** If raw dataset images are absent, `src/dataset.py` includes a deterministic synthetic generator producing realistic geometric eye crops to allow instant local testing.

---

## 📁 Folder Structure

```
DL/
│
├── dataset/
│   ├── raw/                        # Original source images (alert / drowsy)
│   └── processed/                  # Stratified preprocessed splits
│       ├── train/ {alert, drowsy}  # 70% Training data
│       ├── val/   {alert, drowsy}  # 15% Validation data
│       └── test/  {alert, drowsy}  # 15% Unseen Test data
│
├── models/
│   ├── best_model.pth              # Best PyTorch model checkpoint
│   ├── drowsiness_cnn.onnx         # Exported ONNX graph for edge inference
│   ├── haarcascade_frontalface_default.xml # Face detector XML
│   └── haarcascade_eye.xml         # Eye detector XML
│
├── outputs/
│   ├── alert.wav                   # High-pitch audio alarm sound file
│   ├── training_curves.png         # Loss and Accuracy history plots
│   ├── confusion_matrix.png        # Color-mapped test confusion matrix
│   ├── evaluation_report.txt       # Precision, Recall, F1 metrics text report
│   └── gradcam_sample.png          # Grad-CAM spatial activation heatmaps
│
├── notebooks/                      # Exploratory data analysis notebooks
│
├── src/
│   ├── __init__.py                 # Package marker
│   ├── dataset.py                  # PyTorch Dataset, DataLoaders, and preprocessing
│   ├── model.py                    # Custom DrowsinessCNN PyTorch architecture
│   ├── train.py                    # Full training loop, early checkpointing, curves
│   ├── evaluate.py                 # Classification report & confusion matrix generator
│   ├── inference.py                # Real-time webcam pipeline & frame processing
│   ├── utils.py                    # Preprocessing helper, HUD drawing, AlarmManager
│   └── advanced.py                 # ONNX export, OpenCV DNN, Grad-CAM, Benchmarks
│
├── requirements.txt                # Python package dependencies
├── README.md                       # Comprehensive project documentation
├── INTERVIEW_PREPARATION.md        # 40+ Technical interview questions and explanations
└── main.py                         # Unified Command-Line Runner
```

---

## ⚙️ Installation & Setup

### 1. Clone or Navigate to Project Directory
```powershell
cd c:\Users\absin\Desktop\DL
```

### 2. Create and Activate a Virtual Environment (Recommended)
```powershell
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

---

## 🚀 Usage Guide

The unified runner `main.py` provides access to all project phases via the `--mode` flag:

### 1. Dataset Preparation
Preprocesses raw images, balances classes, and generates stratified train/val/test splits:
```powershell
python main.py --mode prep-data
```

### 2. Model Training
Trains the custom CNN for 12 epochs, monitoring validation loss and saving `models/best_model.pth`:
```powershell
python main.py --mode train --epochs 12 --batch-size 32 --lr 0.001
```

### 3. Model Evaluation
Evaluates the trained model on the unseen test set and outputs the classification report and confusion matrix:
```powershell
python main.py --mode evaluate
```

### 4. Real-Time Webcam Detection
Launches the live webcam detection HUD with real-time face tracking, eye ROI analysis, FPS display, and audio alarm:
```powershell
python main.py --mode webcam --alarm-threshold 15
```
*Note:*
- **Adaptive Auto-Calibration:** During the first 35 frames (~1.5 seconds), the system auto-calibrates to your personal open-eye baseline and room lighting. Please look at the screen naturally with eyes open.
- **Hotkeys:**
  - Press `'c'` at any time to recalibrate the baseline (e.g. if room lighting changes).
  - Press `'q'` or `ESC` on the OpenCV window to exit.

### 5. Simulation Mode Test
Tests the full inference pipeline across 10 frames without requiring a connected webcam (ideal for remote servers or CI/CD):
```powershell
python main.py --mode simulation
```

### 6. Advanced Features
Exports the model to ONNX, computes Grad-CAM visual heatmaps, and runs latency benchmarks:
```powershell
python main.py --mode advanced
```

---

## 📈 Experimental Results & Evaluation

The trained `DrowsinessCNN` was evaluated on the **270 held-out test images** (135 Alert, 135 Drowsy) never seen during training or validation:

### Classification Performance Metrics
| Metric | Value | Meaning |
| :--- | :---: | :--- |
| **Overall Accuracy** | **99.26%** | Percentage of total correct predictions. |
| **Alert Precision** | **98.54%** | When predicting Alert, model is correct 98.54% of the time. |
| **Alert Recall** | **100.00%** | Zero false alarms when driver is truly alert. |
| **Drowsy Precision** | **100.00%** | When predicting Drowsy, model is 100% correct. |
| **Drowsy Recall** | **98.52%** | **Safety-critical metric:** 133 out of 135 drowsy states caught. |
| **Macro F1-Score** | **0.9926** | Harmonic mean of precision and recall. |

### Confusion Matrix Breakdown
| True Class \ Predicted Class | Predicted Alert | Predicted Drowsy |
| :--- | :---: | :---: |
| **True Alert (135 images)** | **135 (TN)** | **0 (FP)** |
| **True Drowsy (135 images)** | **2 (FN)** | **133 (TP)** |

> [!IMPORTANT]
> **Why Recall for the Drowsy class matters most:**
> - A **False Positive (FP = 0):** System flags an alert driver as drowsy $\rightarrow$ Sounds a harmless beep.
> - A **False Negative (FN = 2):** System misses a sleeping driver $\rightarrow$ **Catastrophic crash risk!**
> In automotive safety systems, we prioritize minimizing False Negatives (maximizing Recall).

---

## ⚡ Benchmark & Latency Analysis

Tested on standard CPU (Intel/AMD x86_64, single-thread batch size 1):

| Runtime Engine | Mean Latency | P50 (Median) | P95 Latency | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch CPU** | 2.66 ms | 2.56 ms | 3.55 ms | **375.7 FPS** |
| **OpenCV DNN (ONNX)** | **1.54 ms** | **1.43 ms** | **2.08 ms** | **650.6 FPS** |

Both engines execute well beyond standard 30 FPS or 60 FPS video feeds, requiring only **~5% of available CPU resources**.

---

## ⚠️ Limitations

1. **Extreme Lighting & Glare:** Optical webcams in direct sunlight or total darkness can suffer from sensor noise. (Solution: Infrared NIR camera illumination).
2. **Heavy Sunglasses / Reflections:** Polarized or tinted sunglasses occlude the driver's eyes.
3. **Head Pose & Occlusion:** Extreme side-looking poses (>45° yaw) cause the frontal Haar cascade face detector to lose track of the face.
4. **Natural Blink vs. Microsleep Delay:** To eliminate false alarms, the system requires 15 consecutive frames (~0.5s) of drowsiness before sounding the alarm.

---

## 🚀 Future Improvements

1. **Facial Landmark Mesh Integration:** Incorporate MediaPipe Face Mesh (468 3D landmarks) to calculate mathematical Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) alongside CNN probabilities.
2. **Yawn & Head-Nodding Multi-Task Detection:** Add secondary classification heads for yawning and head-pose pitch (nodding off).
3. **Hardware Acceleration:** Deploy ONNX runtime on embedded edge hardware such as Raspberry Pi 5 or NVIDIA Jetson Nano using TensorRT.
4. **NIR Camera Support:** Integrate infrared illumination for nighttime driving robustness.

---

## 📚 Interview Preparation Guide

A dedicated, comprehensive interview preparation manual is provided in [`INTERVIEW_PREPARATION.md`](INTERVIEW_PREPARATION.md).

It covers:
- Complete end-to-end architecture explanations for interview panels.
- Deep-dive into PyTorch internals (autograd, zero_grad, CrossEntropyLoss, Adam).
- Computer Vision design justifications (Why grayscale? Why geometric ROI extraction?).
- **40+ Technical Interview Questions & Answers** tailored for Fresher AI/ML Engineer candidates.
- Core Python coding exercises based on this repository.
