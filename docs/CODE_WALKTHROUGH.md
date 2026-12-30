# Code Walkthrough Guide (Version 3)

This guide teaches every module in the project file by file, using real snippets, tensor shapes, data flow explanations, and beginner-friendly definitions of core PyTorch operations.

---

## Core PyTorch Concepts Used in This Project

Before reading each file, here is how the key PyTorch APIs work together across `src/model.py`, `src/train.py`, `src/evaluate.py`, and `src/inference.py`:

| PyTorch Concept | Simple Explanation | Where Used |
| :--- | :--- | :--- |
| `nn.Module` | Base class for every PyTorch neural network. Tracks layers/weights automatically so `.to(device)`, `.parameters()`, `.train()`, and `.eval()` work. | `src/model.py` |
| `Conv2d` | 2D convolution sliding small `3x3` learnable filters across the image to detect visual patterns (edges, eyelids, contours). | `src/model.py` |
| `BatchNorm2d` | Normalizes feature maps across the batch inside each channel to keep activations well-scaled and stabilize gradient updates. | `src/model.py` |
| `MaxPool2d` | `2x2` spatial downsampling keeping the maximum activation in each 2x2 patch, halving height and width while cutting compute by 4x. | `src/model.py` |
| `Linear` | Dense (fully connected) layer multiplying flattened features by a weight matrix + bias (`y = xW^T + b`). | `src/model.py` |
| `Dropout` | During training (`model.train()`), randomly zeroes 50% (`p=0.5`) of dense neurons so weights cannot memorize training quirks. Automatically bypassed during `model.eval()`. | `src/model.py` |
| `forward()` | Defines the forward computation path from input tensor `(B, 1, 80, 80)` to output logits `(B, 2)`. Called automatically when doing `model(images)`. | `src/model.py` |
| `DataLoader` | Wraps a `Dataset` to yield mini-batches (`batch_size=64`), optionally shuffling samples each epoch (`shuffle=True` for training). | `src/dataset.py` |
| `CrossEntropyLoss` | Multi-class classification loss comparing raw logits `(B, 2)` against integer labels `(B,)` in `{0, 1}`. Internally applies `LogSoftmax + NLLLoss`. | `src/train.py` |
| `optimizer.zero_grad()` | Clears `.grad` buffers before each batch because PyTorch adds gradients onto existing `.grad` buffers by default. | `src/train.py` |
| `loss.backward()` | Runs reverse-mode automatic differentiation (backpropagation) to compute $\frac{\partial \text{loss}}{\partial w}$ for every trainable parameter. | `src/train.py` |
| `optimizer.step()` | Uses the computed gradients and Adam update rule to adjust model weights downward along the loss slope. | `src/train.py` |
| `model.eval()` | Switches `Dropout` off and locks `BatchNorm2d` to its learned running mean/variance for consistent validation and webcam predictions. | `src/train.py`, `src/evaluate.py`, `src/inference.py` |
| `torch.inference_mode()` | Context manager turning off autograd history tracking during validation, testing, and live webcam inference for lower memory use and faster execution. | `src/train.py`, `src/evaluate.py`, `src/inference.py` |

---

## File-by-File Walkthrough

### 1. `src/download_dataset.py`
- **Purpose:** Downloads the Driver Drowsiness Dataset (DDD, 41,793 face PNGs) from Hugging Face Parquet shards or imports a manually downloaded local Kaggle DDD folder (`--source`).
- **Key Functions:**
  - `_download_file(url, dest_path)`: Streams shards with resume/skip logic and a progress bar.
  - `import_local_ddd(source_dir, raw_dir)`: Copies Kaggle `'Non Drowsy'` -> `dataset/raw/alert` and `'Drowsy'` -> `dataset/raw/drowsy`.
  - `download_and_extract_ddd(...)`: Downloads the 7 Parquet shards and writes unique PNGs (`label=1 -> alert`, `label=0 -> drowsy`).
- **Inputs & Outputs:** Network Parquet shards / local Kaggle folder -> `dataset/raw/{alert,drowsy}/*.png`.
- **Execution Flow:** CLI `--mode download-data` -> check `--source` -> populate `dataset/raw/`.
- **Why This Choice:** Eliminates Kaggle API setup friction while keeping `--source` compatibility for offline folders.
- **Potential Errors / Limitations:** Requires internet access on first run unless `--source` is supplied; downloads into `dataset/cache` first (~temporary disk usage before cleanup).

---

### 2. `src/dataset.py`
- **Purpose:** Preprocesses raw images, splits by disjoint clip prefix groups (`train` / `val` / `test`), detects group leakage, and builds PyTorch `DataLoader` objects.
- **Classes & Functions:**
  - `DrowsinessDataset(Dataset)`: Loads image paths and integer labels (`0=Alert`, `1=Drowsy`), caching grayscale `80x80` arrays in RAM for fast multi-epoch CPU training.
  - `get_transforms()`: Returns Torchvision transforms (`RandomAffine`, `RandomHorizontalFlip`, `ColorJitter`, `ToTensor`, `Normalize([0.5], [0.5])` for training; `Resize`, `ToTensor`, `Normalize` for validation/test).
  - `_extract_group_key(filepath)` & `_extract_frame_index(filepath)`: Groups frames by lowercase prefix (`a0002.png` and `A0001.png` -> `'a'`) so paired clips stay together.
  - `check_no_group_overlap(split_groups)`: Raises `ValueError` if any clip prefix appears in multiple splits.
  - `_split_by_clip_groups(...)` & `process_and_split_dataset(...)`: Writes `80x80` grayscale PNGs into `dataset/processed/{train,val,test}/{alert,drowsy}`.
  - `create_dataloaders(...)`: Returns `(train_loader, val_loader, test_loader, ["Alert", "Drowsy"])`.
- **Important Code Snippet:**
  ```python
  val_test_transform = transforms.Compose([
      transforms.Resize((80, 80)),
      transforms.ToTensor(),                  # [0, 255] uint8 -> [0.0, 1.0] float32
      transforms.Normalize([0.5], [0.5]),     # [0.0, 1.0] -> [-1.0, 1.0]
  ])
  ```
- **Why This Choice:** Random frame splitting leaks adjacent frames from the same video clip across train and test. Disjoint clip-group splitting tests generalization onto unseen clips.
- **Limitations:** Because DDD has 28 clip prefixes without verified global subject IDs, clip-independent splitting still cannot mathematically guarantee every driver appears in only one split.

---

### 3. `src/model.py`
- **Purpose:** Defines `DrowsinessCNN`, a readable 3-block convolutional classifier (~843K parameters).
- **Class:** `DrowsinessCNN(nn.Module)` (`__init__`, `forward`, `count_parameters`) + `get_model`.
- **Tensor Dimension Walkthrough inside `forward(x)`:**
  ```python
  # Input x: (B, 1, 80, 80)
  x = self.pool1(F.relu(self.bn1(self.conv1(x))))  # -> (B, 16, 40, 40)
  x = self.pool2(F.relu(self.bn2(self.conv2(x))))  # -> (B, 32, 20, 20)
  x = self.pool3(F.relu(self.bn3(self.conv3(x))))  # -> (B, 64, 10, 10)
  x = x.view(x.size(0), -1)                        # -> (B, 6400)
  x = F.relu(self.fc1(x))                          # -> (B, 128)
  x = self.dropout(x)                              # -> (B, 128)
  logits = self.fc2(x)                             # -> (B, 2)
  ```
- **Why `forward()` Returns Raw Logits:** `CrossEntropyLoss` computes `LogSoftmax` internally for numerical stability; passing Softmax outputs into `CrossEntropyLoss` would apply log-probabilities twice and hurt training.
- **Limitations:** Designed for simplicity and CPU speed on `80x80` crops, not fine-grained head pose or severe occlusion handling.

---

### 4. `src/train.py`
- **Purpose:** Implements the PyTorch training loop, validation loop, checkpoint saving, CSV history logging, and curve plotting.
- **Class & Function:** `Trainer` (`train_epoch`, `validate_epoch`, `fit`, `plot_history`) and `run_training(...)`.
- **Execution Flow (8 Core Steps):**
  1. Load batch `(images, labels)` from `train_loader`.
  2. Reset gradients: `self.optimizer.zero_grad()`.
  3. Forward pass: `logits = self.model(images)`.
  4. Compute loss: `loss = self.criterion(logits, labels)`.
  5. Backpropagate gradients: `loss.backward()`.
  6. Update weights: `self.optimizer.step()`.
  7. Run `validate_epoch()` using `self.model.eval()` and `torch.inference_mode()`.
  8. Save `models/best_model.pth` whenever `val_loss < best_val_loss`; save `outputs/training_curves.png` & `outputs/training_log.csv`.
- **Why This Choice:** Keeping Adam (`lr=0.001`) + `CrossEntropyLoss` without complex callbacks makes every line easy to explain in interviews.

---

### 5. `src/evaluate.py`
- **Purpose:** Evaluates the best saved checkpoint on the unseen test split.
- **Class & Function:** `ModelEvaluator` (`run_evaluation`, `display_results`, `plot_confusion_matrix`, `plot_misclassified`, `save_report_text`) and `evaluate_model(...)`.
- **Important Code Snippet:**
  ```python
  with torch.inference_mode():
      for images, labels in self.test_loader:
          outputs = self.model(images)
          probs = F.softmax(outputs, dim=1).cpu().numpy()
          preds = np.argmax(probs, axis=1)
  ```
- **Outputs Generated:** Console breakdown, `outputs/evaluation_report.txt`, `outputs/confusion_matrix.png`, and `outputs/misclassified.png`.
- **Why Recall Matters:** Highlights False Negatives (`fn`, Drowsy missed as Alert) as the safety-critical error vs. False Positives (`fp`, false warning beep).

---

### 6. `src/utils.py`
- **Purpose:** Shared helper functions for face crop preprocessing, EAR geometry, OpenCV HUD rendering, and background audio alarms.
- **Functions & Class:**
  - `preprocess_roi(roi)`: BGR -> Grayscale -> `80x80` -> `[0, 1]` -> `[-1, 1]` -> `(1, 1, 80, 80)` tensor, matching `dataset.py`.
  - `compute_eye_aspect_ratio(eye_points)`: Computes $(\|p_2 - p_6\| + \|p_3 - p_5\|) / (2 \|p_1 - p_4\|)$ with checks for `None`, shape != `(6, 2)`, `NaN`/`Inf`, and horizontal width `<= 1e-6` (returns `0.0` safely).
  - `draw_detection_hud(...)`: Draws face box, eye polygons, top status bar, EAR, CNN Drowsy %, debounce progress bar (`X/15`), FPS, and red warning banner.
  - `AlarmManager`: Uses a `threading.Lock`, `_stop_event`, and daemon thread (`winsound.PlaySound` / `winsound.Beep` on Windows or terminal bell fallback) so playback starts once, stops immediately, and never stalls webcam FPS.

---

### 7. `src/inference.py`
- **Purpose:** Real-time detection engine combining MediaPipe Face Landmarker, EAR, PyTorch `DrowsinessCNN`, OR hybrid logic, temporal debouncing, and webcam/simulation loops.
- **Class:** `DrowsinessDetector`
  - `__init__`: Loads MediaPipe `face_landmarker.task` (`num_faces=1`, blendshapes & matrices disabled) and `models/best_model.pth` once (`model.eval()`).
  - `_predict_cnn_face(face_bgr)`: Runs `preprocess_roi` -> `self.model` inside `torch.inference_mode()` -> `F.softmax(logits, dim=1)`.
  - `_evaluate_cues(ear, drowsy_probability)`: Applies OR logic (`ear < 0.21` or `drowsy_probability >= 0.85`).
  - `_update_counter_and_alarm(is_drowsy)`: `+1` on drowsy (capped at `15`), `-4` on alert or `None` (clamped at `0`). Activates/stops `AlarmManager`.
  - `process_frame(frame)`: Returns `(state, reason, confidence, face_box, ear, drowsy_prob, [left_pts, right_pts])` or `"No Face Detected"` when landmarks are absent.
  - `run_webcam(...)` & `_run_simulation()` & `close()`.
- **Potential Errors & Limitations:** Thresholds (`0.21`, `0.85`, `15` frames) are starting defaults; frame-based timing depends on FPS; dark sunglasses or dark lighting degrade both landmarks and grayscale crops.

---

### 8. `main.py`, `web_app.py`, & `web/index.html`
- **`main.py`:** Unified CLI parsing `--mode` (`download-data`, `prep-data`, `train`, `evaluate`, `webcam`, `web`, `simulation`, `all`) and passing configurable thresholds (`--alarm-threshold`, `--ear-threshold`, `--cnn-threshold`) before calling `detector.close()` on exit.
- **`web_app.py`:** Optional FastAPI server managing a thread-safe `CameraSessionManager` with six routes (`GET /`, `GET /video_feed`, `GET /status`, `POST /start`, `POST /stop`, `POST /config`) and a `lifespan` handler calling `session.close()` on shutdown.
- **`web/index.html`:** Clean dark-mode dashboard rendering the MJPEG stream, Alert/Drowsy/`No Face Detected` badge, EAR, CNN Drowsy %, Alarm Status, Stream FPS, Detection Reason, Start/Stop buttons, and Alarm Threshold slider (`5–30`, default `15`).
