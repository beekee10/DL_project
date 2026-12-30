"""
dataset.py - Dataset Preparation, Disjoint Clip-Group Splitting, & DataLoaders.

Handles:
1. Loading labeled driver face images from `dataset/raw/{alert,drowsy}/`.
2. Converting images to 80x80 grayscale and splitting by clip prefix into
   disjoint Train (~70%), Validation (~15%), and Test (~15%) splits.
3. Explicitly checking that zero clip groups overlap across splits.
4. Applying training-only augmentations (flip, affine jitter, brightness/contrast)
   and normalizing tensors to [-1.0, 1.0].
"""

import glob
import os
import random
import re
import shutil
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from tqdm import tqdm


IMAGE_SIZE = (80, 80)
CLASS_MAP = {"alert": 0, "drowsy": 1}
INV_CLASS_MAP = {0: "Alert", 1: "Drowsy"}


class DrowsinessDataset(Dataset):
    """
    Custom PyTorch Dataset for 80x80 grayscale driver face images.
    Optionally caches all images in a compact uint8 NumPy array in RAM so
    CPU training avoids slow repeated file reads across epochs.
    """

    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        transform=None,
        cache_in_memory: bool = True,
    ):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.cached_images: Optional[np.ndarray] = None

        if cache_in_memory and len(image_paths) > 0:
            buf = np.empty((len(image_paths), IMAGE_SIZE[1], IMAGE_SIZE[0]), dtype=np.uint8)
            for i, path in enumerate(image_paths):
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    buf[i] = 128
                elif img.shape != (IMAGE_SIZE[1], IMAGE_SIZE[0]):
                    buf[i] = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
                else:
                    buf[i] = img
            self.cached_images = buf

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        label = self.labels[idx]

        if self.cached_images is not None:
            image = Image.fromarray(self.cached_images[idx], mode="L")
        else:
            try:
                image = Image.open(self.image_paths[idx]).convert("L")
            except Exception:
                image = Image.new("L", IMAGE_SIZE, color=128)

        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)

        return image, label


def get_transforms(img_size: Tuple[int, int] = IMAGE_SIZE):
    """
    Returns preprocessing transforms for training vs. validation/testing.

    Training-only augmentations:
      - RandomHorizontalFlip : Left-right symmetry of driver face.
      - RandomAffine         : Small rotation (+/-15 deg), shift (10%), zoom (0.85-1.15)
                               simulating natural camera framing variation.
      - ColorJitter          : Brightness/contrast changes simulating cabin lighting.

    Validation and Test images receive only Resize, ToTensor [0, 1], and
    Normalize(mean=[0.5], std=[0.5]) -> [-1.0, 1.0], matching `preprocess_roi`.
    """
    train_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    return train_transform, val_test_transform


def _extract_group_key(filepath: str) -> str:
    """
    Extracts normalized clip prefix from DDD filenames (e.g. 'a0002.png' -> 'a',
    'A0001.png' -> 'a', 'za1054.png' -> 'za'). Lowercasing keeps matching alert
    and drowsy clips of the same prefix together in a single split.
    """
    stem = os.path.splitext(os.path.basename(filepath))[0]
    match = re.match(r"^([A-Za-z]+)", stem)
    return match.group(1).lower() if match else stem.lower()


def _extract_frame_index(filepath: str) -> int:
    """Extracts numeric frame number for consistent chronological ordering."""
    stem = os.path.splitext(os.path.basename(filepath))[0]
    nums = re.findall(r"\d+", stem)
    return int(nums[-1]) if nums else 0


def check_no_group_overlap(split_groups: Dict[str, Set[str]]) -> None:
    """Raises ValueError if any clip group appears in more than one split."""
    splits = ["train", "val", "test"]
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            overlap = split_groups[s1] & split_groups[s2]
            if overlap:
                raise ValueError(f"Group leakage detected between '{s1}' and '{s2}': {sorted(overlap)}")


def _split_by_clip_groups(
    alert_files: List[str],
    drowsy_files: List[str],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, List[str]]]:
    """
    Assigns entire clip prefix groups exclusively to `train`, `val`, or `test`.

    Why this matters:
      Splitting individual video frames across train and test leaks near-duplicate
      frames of the same clip/subject. Assigning each clip group to exactly one
      split prevents intra-clip leakage. However, because DDD filenames do not
      provide verified global subject IDs, clip-independent evaluation is not
      guaranteed to be strictly subject-independent.
    """
    grouped: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: {"alert": [], "drowsy": []})
    for cls_name, files in [("alert", alert_files), ("drowsy", drowsy_files)]:
        for f in files:
            grouped[_extract_group_key(f)][cls_name].append(f)

    for k in grouped:
        grouped[k]["alert"].sort(key=_extract_frame_index)
        grouped[k]["drowsy"].sort(key=_extract_frame_index)

    all_keys = sorted(grouped.keys())
    if len(all_keys) < 3:
        raise ValueError(
            f"Need at least 3 distinct clip groups for disjoint train/val/test splitting; found {len(all_keys)}."
        )

    total_images = sum(len(grouped[k]["alert"]) + len(grouped[k]["drowsy"]) for k in all_keys)

    # Prefer groups containing both Alert and Drowsy samples for val & test
    two_class_keys = [k for k in all_keys if grouped[k]["alert"] and grouped[k]["drowsy"]]
    candidate_pool = two_class_keys if len(two_class_keys) >= 2 else all_keys

    # Search seeded permutations for val and test subsets matching target ratios and class balance
    rng = random.Random(random_seed)
    max_pick = max(1, min(6, len(candidate_pool) // 2))
    best_choice = None

    for _ in range(5000):
        shuffled = candidate_pool[:]
        rng.shuffle(shuffled)
        for n_val in range(1, max_pick + 1):
            for n_test in range(1, max_pick + 1):
                if n_val + n_test >= len(all_keys):
                    continue
                if n_val + n_test > len(candidate_pool):
                    continue
                v_keys = shuffled[:n_val]
                t_keys = shuffled[n_val:n_val + n_test]

                va = sum(len(grouped[k]["alert"]) for k in v_keys)
                vd = sum(len(grouped[k]["drowsy"]) for k in v_keys)
                ta = sum(len(grouped[k]["alert"]) for k in t_keys)
                td = sum(len(grouped[k]["drowsy"]) for k in t_keys)
                vt, tt = va + vd, ta + td

                score = (
                    abs(vt / total_images - val_ratio)
                    + abs(tt / total_images - test_ratio)
                    + 0.5 * abs(va / max(vt, 1) - 0.5)
                    + 0.5 * abs(ta / max(tt, 1) - 0.5)
                )
                if best_choice is None or score < best_choice[0]:
                    best_choice = (score, sorted(v_keys), sorted(t_keys))

    _, val_keys, test_keys = best_choice
    assigned = set(val_keys) | set(test_keys)
    train_keys = [k for k in all_keys if k not in assigned]

    split_keys = {
        "train": train_keys,
        "val": val_keys,
        "test": test_keys,
    }
    check_no_group_overlap({s: set(ks) for s, ks in split_keys.items()})

    splits: Dict[str, Dict[str, List[str]]] = {
        "train": {"alert": [], "drowsy": []},
        "val": {"alert": [], "drowsy": []},
        "test": {"alert": [], "drowsy": []},
    }
    for split_name, keys in split_keys.items():
        for k in keys:
            splits[split_name]["alert"].extend(grouped[k]["alert"])
            splits[split_name]["drowsy"].extend(grouped[k]["drowsy"])

    return splits, split_keys


def process_and_split_dataset(
    raw_dir: str = "dataset/raw",
    processed_dir: str = "dataset/processed",
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    target_size: Tuple[int, int] = IMAGE_SIZE,
    max_per_class: Optional[int] = None,
    sample_step: int = 2,
    random_seed: int = 42,
) -> Dict[str, Dict[str, int]]:
    """
    Reads real driver face images from `dataset/raw/{alert,drowsy}`,
    resizes to grayscale 80x80 PNGs, and creates clip-group-disjoint splits.

    `sample_step=2` takes every 2nd frame (~15 FPS instead of 30 FPS) to speed up
    CPU training without losing clip diversity.
    """
    raw_alert_dir = os.path.join(raw_dir, "alert")
    raw_drowsy_dir = os.path.join(raw_dir, "drowsy")

    alert_files = sorted(glob.glob(os.path.join(raw_alert_dir, "*.*")))
    drowsy_files = sorted(glob.glob(os.path.join(raw_drowsy_dir, "*.*")))

    if not alert_files or not drowsy_files:
        raise FileNotFoundError(
            f"Raw dataset not found in '{raw_dir}'. "
            "Download the Driver Drowsiness Dataset first:\n"
            "  python main.py --mode download-data"
        )

    if sample_step > 1:
        alert_files = alert_files[::sample_step]
        drowsy_files = drowsy_files[::sample_step]

    if max_per_class is not None:
        rng = random.Random(random_seed)
        if len(alert_files) > max_per_class:
            alert_files = rng.sample(alert_files, max_per_class)
        if len(drowsy_files) > max_per_class:
            drowsy_files = rng.sample(drowsy_files, max_per_class)

    splits_map, split_keys = _split_by_clip_groups(
        alert_files,
        drowsy_files,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
    )

    if os.path.exists(processed_dir):
        shutil.rmtree(processed_dir)

    summary: Dict[str, Dict[str, int]] = {}
    for split_name, cls_dict in splits_map.items():
        summary[split_name] = {}
        for cls_name, file_list in cls_dict.items():
            out_dir = os.path.join(processed_dir, split_name, cls_name)
            os.makedirs(out_dir, exist_ok=True)
            saved = 0
            for idx, src_path in enumerate(tqdm(file_list, desc=f"{split_name}/{cls_name}", ncols=80)):
                img = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
                out_path = os.path.join(out_dir, f"{cls_name}_{idx:05d}.png")
                cv2.imwrite(out_path, resized)
                saved += 1
            summary[split_name][cls_name] = saved

    total_saved = sum(summary[s]["alert"] + summary[s]["drowsy"] for s in summary)
    print(f"\n[INFO] Dataset preprocessed and split by clip group into '{processed_dir}':")
    print("  Overlap check: PASSED (0 overlapping clip groups across train, val, and test)")
    for s in ["train", "val", "test"]:
        a_cnt = summary[s]["alert"]
        d_cnt = summary[s]["drowsy"]
        tot = a_cnt + d_cnt
        pct = (tot / max(total_saved, 1)) * 100.0
        print(
            f"  - {s.upper():5s}: {tot:5,d} images ({pct:4.1f}%) | "
            f"Alert: {a_cnt:,} | Drowsy: {d_cnt:,} | "
            f"Groups ({len(split_keys[s])}): {split_keys[s]}"
        )
    print(
        "[NOTE] Clip-prefix splitting prevents the same recording prefix from appearing in multiple splits, "
        "but because DDD lacks verified global subject IDs, it is not guaranteed subject-independent evaluation."
    )
    return summary


def create_dataloaders(
    processed_dir: str = "dataset/processed",
    batch_size: int = 64,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Creates PyTorch DataLoaders for train, validation, and test splits."""
    train_transform, val_test_transform = get_transforms()

    def get_paths_and_labels(split_name: str) -> Tuple[List[str], List[int]]:
        paths, labels = [], []
        split_dir = os.path.join(processed_dir, split_name)
        for cls_name, cls_idx in CLASS_MAP.items():
            cls_folder = os.path.join(split_dir, cls_name)
            for f in sorted(glob.glob(os.path.join(cls_folder, "*.*"))):
                paths.append(f)
                labels.append(cls_idx)
        return paths, labels

    train_paths, train_labels = get_paths_and_labels("train")
    val_paths, val_labels = get_paths_and_labels("val")
    test_paths, test_labels = get_paths_and_labels("test")

    if not train_paths or not val_paths or not test_paths:
        raise FileNotFoundError(
            f"Processed dataset splits not found in '{processed_dir}'. "
            "Run: python main.py --mode prep-data"
        )

    train_dataset = DrowsinessDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = DrowsinessDataset(val_paths, val_labels, transform=val_test_transform)
    test_dataset = DrowsinessDataset(test_paths, test_labels, transform=val_test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, ["Alert", "Drowsy"]


if __name__ == "__main__":
    process_and_split_dataset()
