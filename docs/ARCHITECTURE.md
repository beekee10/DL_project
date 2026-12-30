# Architecture Guide (Version 3)

This project is organized into **two independent phases**:
1. **Phase 1: Offline Model Training & Evaluation** (runs once on labeled dataset images to produce `models/best_model.pth`).
2. **Phase 2: Real-Time Inference** (loads `models/best_model.pth` once at startup and processes webcam frames live).

Keeping training separate from real-time inference ensures the webcam loop never trains, downloads datasets, or reloads weights on every frame.

---

## Phase 1: Offline Model Training

```mermaid
flowchart LR
    A["Raw DDD Dataset<br/>dataset/raw/{alert,drowsy}"] --> B["Preprocessing<br/>Grayscale + 80x80 Resize"]
    B --> C["Clip-Group Splitting<br/>Train ~70% | Val ~15% | Test ~15%"]
    C --> D["CNN Training Loop<br/>DrowsinessCNN + CrossEntropyLoss + Adam"]
    D --> E["Validation Loop<br/>Check generalization after each epoch"]
    E --> F["Saved Checkpoint<br/>models/best_model.pth"]
    F --> G["Test Evaluation<br/>Accuracy, Recall, F1, Confusion Matrix"]
```

### Step-by-Step Explanation

1. **Dataset Download (`src/download_dataset.py`)**
   - Downloads the Driver Drowsiness Dataset (DDD, 41,793 labeled driver face images) or imports an existing local Kaggle DDD folder into `dataset/raw/alert/` and `dataset/raw/drowsy/`.
2. **Preprocessing (`src/dataset.py`)**
   - Takes every 2nd frame (`sample_step=2`, leaving 20,897 frames) to speed up CPU training while keeping coverage across all clips.
   - Converts each image to grayscale (1 channel) and resizes it to `80 x 80` pixels using area interpolation (`cv2.INTER_AREA`).
   - During training only, Torchvision applies data augmentation (`RandomAffine`, `RandomHorizontalFlip`, `ColorJitter`) so the CNN sees varied lighting and head framing.
   - All splits are scaled to `[0.0, 1.0]` (`ToTensor`) and normalized to `[-1.0, 1.0]` (`Normalize(mean=[0.5], std=[0.5])`). Validation and test images are **never** augmented.
3. **Clip-Group Dataset Splitting (`src/dataset.py`)**
   - DDD filenames begin with a clip prefix letter (`a`..`zc`, lowercase for `alert` and uppercase for `drowsy`).
   - `_split_by_clip_groups` normalizes prefixes to lowercase (`a` and `A` -> `'a'`) so paired alert/drowsy clips stay together, then assigns whole disjoint clip groups to:
     - **Train (~70%):** 20 clip groups (14,639 images: 6,565 Alert, 8,074 Drowsy)
     - **Validation (~15%):** 4 clip groups (3,132 images: 1,577 Alert, 1,555 Drowsy)
     - **Test (~15%):** 4 clip groups (3,126 images: 1,581 Alert, 1,545 Drowsy)
   - `check_no_group_overlap` verifies `train ∩ val = ∅`, `train ∩ test = ∅`, and `val ∩ test = ∅`.
   - *Limitation:* Because DDD does not provide verified global subject IDs, clip-independent splitting prevents intra-clip leakage but is not guaranteed subject-independent evaluation.
4. **CNN Training (`src/train.py` & `src/model.py`)**
   - `DrowsinessCNN` receives a batch `(B, 1, 80, 80)` and outputs raw class logits `(B, 2)` for `[Alert, Drowsy]`.
   - `CrossEntropyLoss` measures error against true labels without applying Softmax prematurely.
   - `Adam` (`lr=0.001`) updates weights via `optimizer.zero_grad()`, `loss.backward()`, and `optimizer.step()`.
5. **Validation & Checkpoint Saving (`src/train.py`)**
   - After every epoch, `model.eval()` and `torch.inference_mode()` evaluate the validation set.
   - Whenever `val_loss` reaches a new minimum, weights are saved to `models/best_model.pth`.
   - Loss and accuracy graphs are plotted to `outputs/training_curves.png` and logged to `outputs/training_log.csv`.
6. **Testing & Error Analysis (`src/evaluate.py`)**
   - Loads `models/best_model.pth`, runs once over the held-out test split, and outputs accuracy, Alert/Drowsy precision & recall, macro F1-score, `outputs/evaluation_report.txt`, `outputs/confusion_matrix.png`, and `outputs/misclassified.png`.

---

## Phase 2: Real-Time Inference

```mermaid
flowchart TD
    W["Webcam / Video Frame<br/>(OpenCV BGR Image)"] --> MP["MediaPipe Face Landmarker<br/>(Single face, 478 landmarks)"]
    MP -->|"No Face Found"| NF["Status: No Face Detected<br/>Counter -= 4 (min 0)"]
    MP -->|"Face Detected"| SPLIT
    subgraph SPLIT["Parallel Feature Extraction on Detected Face"]
        E["6 Landmarks per Eye<br/>Compute Mean EAR"]
        C["Crop Face (+8% margin)<br/>Grayscale -> 80x80 -> [-1,1]<br/>PyTorch CNN -> P(Drowsy)"]
    end
    E --> OR["Hybrid OR Decision Logic<br/>(EAR < 0.21) OR (P(Drowsy) >= 0.85)"]
    C --> OR
    OR --> CNT["Temporal Debounce Counter<br/>Drowsy: +1 (max 15) | Alert: -4 (min 0)"]
    NF --> ALM
    CNT --> ALM{"Counter >= 15?"}
    ALM -->|"Yes"| ON["Start Background Audio Alarm<br/>+ Red Warning HUD"]
    ALM -->|"No"| OFF["Stop Audio Alarm<br/>+ Green/Yellow HUD"]
    ON --> OUT["OpenCV Window OR Optional FastAPI Dashboard"]
    OFF --> OUT
```

### Step-by-Step Explanation

1. **Initialization Once (`DrowsinessDetector.__init__` in `src/inference.py`)**
   - Loads `models/face_landmarker.task` (MediaPipe `num_faces=1`, blendshapes and transformation matrices disabled).
   - Loads `models/best_model.pth` into `DrowsinessCNN`, calls `.eval()`, and keeps it in memory for the entire run.
   - Initializes `AlarmManager` with `outputs/alert.wav`.
2. **Webcam Capture (`src/inference.py` or `web_app.py`)**
   - `cv2.VideoCapture` reads one BGR frame at a time.
3. **Face & Eye Landmark Detection (`src/inference.py`)**
   - Converts BGR to RGB for MediaPipe.
   - If no face is detected: decrements the counter by 4 (clamped at 0), turns off any active alarm, and returns `"No Face Detected"`.
   - If a face is detected: builds the face bounding box from min/max landmark `(x, y)` coordinates and pulls 6 contour landmarks for each eye (`LEFT_EYE_IDX`, `RIGHT_EYE_IDX`).
4. **EAR Calculation (`src/utils.py`)**
   - Computes `compute_eye_aspect_ratio` for left and right eyes separately and averages them. Safeguards return `0.0` safely on invalid/NaN/zero-width inputs.
5. **PyTorch CNN Face Inference (`src/inference.py` + `src/utils.py`)**
   - Crops the face bounding box (+8% padding margin).
   - `preprocess_roi` converts BGR -> Grayscale -> `80x80` -> `[0, 1]` -> `[-1, 1]` -> shape `(1, 1, 80, 80)`, matching training normalization.
   - Inside `with torch.inference_mode():`, passes the tensor through `self.model` and applies `F.softmax(logits, dim=1)` to get `[P(Alert), P(Drowsy)]`.
6. **Hybrid OR Decision Logic (`_evaluate_cues` in `src/inference.py`)**
   - Checks `(ear < 0.21) or (drowsy_prob >= 0.85)`.
   - Reports exact reason: `"Eyes Closed"`, `"CNN Detection"`, `"Eyes Closed + CNN Detection"`, or `"Alert"`.
7. **Temporal Debounce & Audio Alarm (`_update_counter_and_alarm`, `AlarmManager`)**
   - Brief blinks (`~3–6` frames) do not reach the `15`-frame threshold.
   - Sustained drowsiness reaches `15` and triggers `AlarmManager.trigger()`, playing audio asynchronously so frame FPS stays responsive.
   - Returning to `"Alert"` or `"No Face Detected"` subtracts `4` per frame and stops the alarm as soon as the counter drops below threshold.

---

## How Project Files Communicate

```mermaid
flowchart TB
    MAIN["main.py (CLI Entry Point)"] --> DL["src/download_dataset.py"]
    MAIN --> DS["src/dataset.py"]
    MAIN --> TR["src/train.py"]
    MAIN --> EV["src/evaluate.py"]
    MAIN --> INF["src/inference.py"]
    MAIN --> WEB["web_app.py"]

    TR --> DS
    TR --> MOD["src/model.py"]
    EV --> DS
    EV --> MOD

    INF --> MOD
    INF --> UT["src/utils.py"]
    WEB --> INF
    WEB --> UT
    WEB --> HTML["web/index.html"]
```

| File | Communicates With | Data Passed |
| :--- | :--- | :--- |
| `main.py` | All `src/` modules + `web_app.py` | Parses CLI flags (`--mode`, `--epochs`, `--alarm-threshold`, `--ear-threshold`, `--cnn-threshold`) and dispatches functions. |
| `src/download_dataset.py` | Hugging Face / local folder -> `dataset/raw/` | Saves raw face PNGs into `alert/` and `drowsy/`. |
| `src/dataset.py` | `dataset/raw/` -> `dataset/processed/` -> PyTorch `DataLoader` | Produces `(batch_images, batch_labels)` tensors of shape `(B, 1, 80, 80)`. |
| `src/model.py` | Imported by `train.py`, `evaluate.py`, `inference.py` | Defines `DrowsinessCNN` mapping `(B, 1, 80, 80)` to `(B, 2)` logits. |
| `src/train.py` | `dataset.py`, `model.py` -> `models/best_model.pth`, `outputs/` | Trains weights, saves best checkpoint, CSV log, and loss/accuracy plots. |
| `src/evaluate.py` | `dataset.py`, `model.py`, `models/best_model.pth` -> `outputs/` | Runs test evaluation and saves report text, confusion matrix, and misclassified grid. |
| `src/utils.py` | Imported by `inference.py` and `web_app.py` | `preprocess_roi`, `compute_eye_aspect_ratio`, `draw_detection_hud`, `AlarmManager`. |
| `src/inference.py` | `model.py`, `utils.py`, `models/best_model.pth`, `models/face_landmarker.task` | Reads frames, runs EAR + PyTorch CNN + OR counter + alarm, displays OpenCV window. |
| `web_app.py` | `inference.py`, `utils.py`, `web/index.html` | Streams MJPEG frames (`/video_feed`) and JSON telemetry (`/status`) over FastAPI. |
