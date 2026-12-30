# Real-Time Driver Drowsiness Detection System (Version 3)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8.svg)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-FaceLandmarker-0097A7.svg)](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
[![FastAPI](https://img.shields.io/badge/FastAPI-Optional%20Dashboard-009688.svg)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An educational, beginner-friendly real-time Driver Drowsiness Detection System built with **Python**, **PyTorch**, **Torchvision**, **OpenCV**, **MediaPipe**, and an optional **FastAPI** web dashboard. It combines **Eye Aspect Ratio (EAR)** geometric eye-closure measurement with a lightweight custom **PyTorch CNN** using OR-based hybrid logic, a 15-frame temporal debounce counter to filter out normal blinking, and a non-blocking audio alarm.

> **Disclaimer:** This is an educational prototype designed for learning and fresher AI/ML technical interviews—not a certified automotive safety system.

---

## Documentation Guides

- [Architecture Guide (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md) — Two-phase workflow (Offline Training vs. Real-Time Inference) and file communication map.
- [Technology Guide (`docs/TECHNOLOGY_GUIDE.md`)](docs/TECHNOLOGY_GUIDE.md) — What each technology is, why it is used, how it works here, and interview Q&A.
- [Code Walkthrough (`docs/CODE_WALKTHROUGH.md`)](docs/CODE_WALKTHROUGH.md) — File-by-file teaching guide covering PyTorch layers, loops, shapes, and safeguards.
- [Interview Preparation (`docs/INTERVIEW_PREPARATION.md`)](docs/INTERVIEW_PREPARATION.md) — 74 fresher-level Q&A (conceptual + scenario-based) grounded strictly in Version 3.

---

## Problem Statement

Driver fatigue and microsleep contribute heavily to road accidents. Detecting drowsiness from a single webcam feed requires:
1. Locating the driver's face and eyelids reliably in each frame.
2. Combining learned facial patterns (CNN) with direct geometric eye closure (EAR).
3. Ignoring short natural blinks while triggering an audible warning when drowsiness persists, without blocking video processing.

---

## Key Features

- **Single-Framework Deep Learning:** Pure PyTorch (`model.eval()` + `torch.inference_mode()`) for both training and real-time inference—loaded once at startup.
- **Leakage-Controlled Clip-Group Splitting:** Splits Driver Drowsiness Dataset clips by prefix (`train`, `val`, `test`) with automated group-overlap checks.
- **MediaPipe Face & Eye Landmarks:** Extracts single-face bounding box and 6-point left/right eye contours cleanly, returning `"No Face Detected"` when absent.
- **Hybrid OR Decision Logic:** Flags drowsiness when `ear < 0.21` or `cnn_drowsy_prob >= 0.85` and displays exact trigger reasons (`"Eyes Closed"`, `"CNN Detection"`, `"Eyes Closed + CNN Detection"`, `"Alert"`, or `"No Face Detected"`).
- **Blink-Resistant Debounce Counter & Non-Blocking Alarm:** Counts `+1` per drowsy frame (capped at threshold `15`) and `-4` per alert/no-face frame (clamped at `0`), triggering `outputs/alert.wav` (or beep fallback) on a background thread.
- **Desktop OpenCV Window + Optional FastAPI Dashboard:** Run natively in OpenCV or view live MJPEG streaming and telemetry in a browser.

---

## Technology Stack

| Technology | Responsibility |
| :--- | :--- |
| **Python** | Core programming language and CLI orchestration |
| **PyTorch** | Custom `DrowsinessCNN` definition, training, evaluation, and inference |
| **Torchvision** | Training data augmentations and tensor preprocessing transforms |
| **OpenCV** | Webcam capture, ROI cropping/resizing, HUD drawing, and JPEG encoding |
| **MediaPipe** | Single-driver face detection and facial landmark extraction (`FaceLandmarker`) |
| **NumPy** | Vectorized EAR math, coordinate validation, and array operations |
| **Scikit-learn** | Accuracy, precision, recall, F1-score, and confusion matrix computation |
| **Matplotlib** | Loss/accuracy plots, confusion matrix heatmaps, and misclassified grids |
| **FastAPI** | Lightweight optional web dashboard (`GET /`, `/video_feed`, `/status`, `POST /start`, `/stop`, `/config`) |
| **Python threading** | Non-blocking audio alarm playback and dashboard camera capture loop |

---

## Complete Architecture

### Phase 1: Offline Training & Evaluation

```mermaid
flowchart LR
    A["Raw DDD Dataset<br/>41,793 face images"] --> B["Grayscale 80x80<br/>(sample_step=2 -> 20,897)"]
    B --> C["Clip-Group Split<br/>20 Train | 4 Val | 4 Test clips"]
    C --> D["DrowsinessCNN Training<br/>CrossEntropyLoss + Adam"]
    D --> E["Save Lowest Val-Loss<br/>models/best_model.pth"]
    E --> F["Test Set Evaluation<br/>Metrics, CM, Error Grid"]
```

### Phase 2: Real-Time Inference

```mermaid
flowchart TD
    CAM["Webcam Capture (OpenCV)"] --> MP["MediaPipe Face Landmarker<br/>(num_faces=1, landmarks only)"]
    MP -->|"No Face"| NF["No Face Detected<br/>Counter -= 4"]
    MP -->|"Face Found"| EAR["Compute Mean 6-Point EAR<br/>(threshold < 0.21)"]
    MP -->|"Face Found"| CNN["80x80 Grayscale Face Crop<br/>PyTorch CNN -> P(Drowsy) >= 0.85"]
    EAR --> OR["Hybrid OR Logic<br/>eyes_closed OR cnn_drowsy"]
    CNN --> OR
    OR --> CNT["Debounce Counter<br/>+1 Drowsy (max 15) / -4 Alert (min 0)"]
    NF --> ALM{"Counter >= 15?"}
    CNT --> ALM
    ALM -->|"Yes"| PLAY["Background Audio Alarm + Red HUD"]
    ALM -->|"No"| IDLE["Stop Alarm + Green/Yellow HUD"]
```

---

## Dataset Details & Leakage Prevention

- **Dataset:** Driver Drowsiness Dataset (DDD), containing **41,793** RGB `227x227` face images (`19,445` Alert, `22,348` Drowsy) across **28 clip prefixes** (`a`–`zc`, lowercase for Alert clips and uppercase for Drowsy clips; `f` and `t` contain Drowsy clips only).
- **Source:** Public Hugging Face Parquet shards (`akahana/Driver-Drowsiness-Dataset`) via `--mode download-data`, or a manually downloaded local Kaggle DDD folder via `--source`.
- **Preprocessing (`src/dataset.py`):**
  - Samples every 2nd frame (`sample_step=2` -> `20,897` images), converts to grayscale, and resizes to **`80x80`**.
  - Normalizes pixel intensities from `[0, 255]` -> `[0.0, 1.0]` -> **`[-1.0, 1.0]`** (`mean=[0.5], std=[0.5]`), matching real-time inference preprocessing (`preprocess_roi` in `src/utils.py`).
  - Training-only augmentations: `RandomHorizontalFlip(0.5)`, `RandomAffine(15°, translate=0.1, scale=0.85–1.15)`, and `ColorJitter(brightness=0.3, contrast=0.3)`. Validation and test splits remain unaugmented.
- **Disjoint Clip-Group Splitting:**
  - `src/dataset.py` normalizes clip prefixes (`a` and `A` -> `'a'`) so paired clips stay together and assigns each clip group exclusively to one split, verified by `check_no_group_overlap()`:

| Split | Clip Groups (IDs) | Total Images (% of total) | Alert Images | Drowsy Images |
| :--- | :--- | :---: | :---: | :---: |
| **Train** | 20 (`a, c, f, g, h, i, j, m, n, o, p, q, r, t, u, v, w, x, y, za`) | 14,639 (70.1%) | 6,565 | 8,074 |
| **Validation** | 4 (`b, e, s, zc`) | 3,132 (15.0%) | 1,577 | 1,555 |
| **Test** | 4 (`d, k, l, zb`) | 3,126 (15.0%) | 1,581 | 1,545 |

> **Important Note on Subject Independence:** Clip-prefix splitting guarantees zero overlap of recording prefixes across splits, eliminating intra-clip adjacent-frame leakage. However, because DDD does not distribute verified global driver identity labels across prefixes, clip-independent evaluation is **not guaranteed subject-independent evaluation**.

---

## CNN Architecture (`DrowsinessCNN`)

Defined in `src/model.py` (**843,106** trainable parameters), classifying **Class 0 (`Alert`)** vs. **Class 1 (`Drowsy`)**:

| Layer | Configuration | Output Shape |
| :--- | :--- | :--- |
| **Input** | Grayscale normalized face crop (`[-1, 1]`) | `(B, 1, 80, 80)` |
| **Conv Block 1** | `Conv2d(1→16, k=3, pad=1)` → `BatchNorm2d(16)` → `ReLU` → `MaxPool2d(2×2)` | `(B, 16, 40, 40)` |
| **Conv Block 2** | `Conv2d(16→32, k=3, pad=1)` → `BatchNorm2d(32)` → `ReLU` → `MaxPool2d(2×2)` | `(B, 32, 20, 20)` |
| **Conv Block 3** | `Conv2d(32→64, k=3, pad=1)` → `BatchNorm2d(64)` → `ReLU` → `MaxPool2d(2×2)` | `(B, 64, 10, 10)` |
| **Flatten** | Reshape `64 × 10 × 10` | `(B, 6400)` |
| **Dense + Dropout** | `Linear(6400→128)` → `ReLU` → `Dropout(p=0.5)` | `(B, 128)` |
| **Output Layer** | `Linear(128→2)` (raw logits for `CrossEntropyLoss`) | `(B, 2)` |

---

## Training & Real-Time Detection Summary

- **Training Configuration (`src/train.py`):** `CrossEntropyLoss` (takes raw logits directly), `Adam` (`lr=0.001`), `batch_size=64`, `epochs=12`, saving `models/best_model.pth` on minimum validation loss (`outputs/training_curves.png` & `outputs/training_log.csv`). Supports CUDA if available, otherwise CPU.
- **EAR Eye Closure (`src/utils.py`):** Computes geometric $\text{EAR} = (\|p_2 - p_6\| + \|p_3 - p_5\|) / (2 \|p_1 - p_4\|)$ averaged across both eyes (default `ear_threshold = 0.21`), with checks for `None`, wrong shape, non-finite coords, and division by zero.
- **Hybrid Logic & Debounce Counter (`src/inference.py`):**
  - `is_drowsy = (ear < 0.21) or (drowsy_prob >= 0.85)`
  - Reports `"Eyes Closed"`, `"CNN Detection"`, `"Eyes Closed + CNN Detection"`, `"Alert"`, or `"No Face Detected"`.
  - Counter updates: `+1` (capped at `15`) on Drowsy; `-4` (clamped at `0`) on Alert or No Face Detected.
  - Timing is **frame-based** (~`0.5s` at `30 FPS`, ~`1.0s` at `15 FPS`).
- **Audio Alarm (`AlarmManager`):** Uses `outputs/alert.wav` (`winsound` async/daemon thread fallback) so audio warnings never block video frames and stop immediately when below threshold or on exit.

---

## Verified Evaluation Results (Version 3)

After replacing within-clip splitting with disjoint clip-group splitting, `DrowsinessCNN` was retrained for 12 epochs on CPU (`1,082.4s`) and evaluated on the unseen-clip test set (`3,126` images across clips `d`, `k`, `l`, `zb`):

### Training Behavior (`outputs/training_log.csv` & `outputs/training_curves.png`)
- **Epoch 1 (Best Checkpoint Saved):** `Train Loss: 0.5887` (`68.52%`) | `Val Loss: 0.9715` (`48.24%`)
- **Epoch 12:** `Train Loss: 0.1038` (`95.97%`) | `Val Loss: 5.0675` (`41.44%`)

### Held-Out Test Set Results (`3,126` static images: `1,581` Alert, `1,545` Drowsy)

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **Overall Accuracy** | **51.95%** | Measured strictly on unseen clip prefixes (`d, k, l, zb`) |
| **Alert Precision / Recall** | **58.57% / 17.08%** | `270` True Negatives, `1,311` False Positives |
| **Drowsy Precision / Recall** | **50.81% / 87.64%** | `1,354` True Positives, `191` False Negatives |
| **Macro F1-Score** | **0.4538** | — |

> **What These Results Teach Us:**
> 1. **Honest Generalization vs. Data Leakage:** With only 20 clip prefixes in training, `DrowsinessCNN` rapidly fits training clip appearance (`95.97%` train accuracy by Epoch 12) while generalizing poorly onto unseen subjects/lighting (`51.95%` test accuracy), underscoring why clip-group splitting is mandatory to uncover subject overfitting.
> 2. **CNN vs. Full Real-Time System:** These metrics measure the **standalone `80×80` CNN classifier** on static test images at the `0.5` argmax decision boundary. In real-time detection, the CNN requires `>= 0.85` drowsy confidence (`cnn_threshold=0.85`) and works alongside **MediaPipe EAR (`< 0.21`)** and the **15-frame debounce counter**. Live end-to-end real-world driving accuracy was not evaluated on a labeled video benchmark.

---

## Folder Structure

```text
DL_project/
├── src/
│   ├── download_dataset.py     # Download DDD or import local Kaggle folder
│   ├── dataset.py              # Preprocessing, clip-group split, overlap checks, DataLoaders
│   ├── model.py                # DrowsinessCNN (80x80 grayscale -> 2 logits)
│   ├── train.py                # Training/validation loops, checkpointing, curves
│   ├── evaluate.py             # Test metrics, confusion matrix, misclassified grid
│   ├── inference.py            # MediaPipe EAR + PyTorch CNN + debounce + webcam/sim
│   └── utils.py                # preprocess_roi, EAR math, HUD, AlarmManager
├── models/
│   ├── best_model.pth          # Saved PyTorch model checkpoint (Epoch 1 best val_loss)
│   └── face_landmarker.task    # MediaPipe Face Landmarker model bundle
├── outputs/
│   ├── alert.wav               # Audio alarm sound
│   ├── training_curves.png     # Version 3 train/val loss & accuracy plots
│   ├── training_log.csv        # Per-epoch training metrics
│   ├── confusion_matrix.png    # Version 3 test confusion matrix heatmap
│   ├── misclassified.png       # Grid of top misclassified test samples
│   └── evaluation_report.txt   # Saved test classification report
├── web/
│   └── index.html              # Optional FastAPI browser UI
├── docs/
│   ├── ARCHITECTURE.md
│   ├── TECHNOLOGY_GUIDE.md
│   ├── CODE_WALKTHROUGH.md
│   └── INTERVIEW_PREPARATION.md
├── notebooks/
│   └── driver_drowsiness_exploration.ipynb
├── main.py                     # CLI entry point
├── web_app.py                  # Optional FastAPI dashboard server
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Installation & Execution Commands

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Run Real-Time Webcam Detection (OpenCV Window)
```powershell
python main.py --mode webcam
```
Optional flags:
```powershell
python main.py --mode webcam --alarm-threshold 15 --ear-threshold 0.21 --cnn-threshold 0.85
python main.py --mode webcam --video-source 0 --save-video outputs/demo.avi
```
Press **`q`** or **`ESC`** to quit.

### 3. Run the Optional FastAPI Web Dashboard
```powershell
python main.py --mode web
```
Open `http://127.0.0.1:8000` in your browser and click **Start Camera**.

### 4. Run Headless Verification Simulation (No Camera Needed)
```powershell
python main.py --mode simulation
```

### 5. Reproduce Dataset Preparation, Training, & Evaluation
```powershell
# Download DDD from Hugging Face mirror (or use --source path/to/DDD for local folder)
python main.py --mode download-data

# Preprocess 80x80 grayscale & split cleanly by clip prefix
python main.py --mode prep-data

# Train PyTorch DrowsinessCNN (12 epochs, batch size 64, Adam lr=0.001)
python main.py --mode train --epochs 12 --batch-size 64 --lr 0.001

# Evaluate models/best_model.pth on the unseen-clip test set
python main.py --mode evaluate
```

---

## Limitations

- **Unseen Driver Generalization:** Training on 20 clip prefixes limits CNN generalization across new faces, eyeglasses, and camera lighting (as reflected in the `51.95%` unseen-clip CNN test accuracy).
- **Not Guaranteed Subject-Independent:** DDD lacks global person IDs, so clip-prefix grouping prevents intra-clip leakage without proving all prefixes belong to distinct people.
- **FPS-Dependent Debounce Timing:** Frame counting (`15` frames) triggers faster on 30 FPS hardware (~`0.5s`) than slower CPU frame rates (~`1.0s` at 15 FPS).
- **Occlusions & Dark Lighting:** Sunglasses, glare, near-dark cabins, or extreme head turns degrade MediaPipe eye landmarks and grayscale CNN crops.
- **Missing Face Reset Trade-off:** `"No Face Detected"` safely stops accumulating false alarms when a driver looks away or steps out, rather than guessing drowsiness when face tracking is lost.
- **Uncalibrated Default Thresholds:** `ear_threshold=0.21` and `cnn_threshold=0.85` are starting defaults rather than personalized thresholds for every driver.
