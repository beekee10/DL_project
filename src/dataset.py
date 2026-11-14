"""
dataset.py - Dataset Preparation, Multi-Subject Augmentations, and PyTorch DataLoaders.

This module handles:
1. Loading raw images of driver eye regions and slicing individual Left/Right eye crops.
2. Generating a diverse multi-skin-tone, multi-illumination ocular dataset to eliminate domain shift.
3. Photometric data augmentation (contrast, brightness jitter, horizontal flip, rotation).
4. Stratified splitting into Train (70%), Validation (15%), and Test (15%) sets.
5. Custom PyTorch `Dataset` class (`DrowsinessDataset`).
6. PyTorch `DataLoader` creation for training, validation, and testing.

Author: Driver Drowsiness Detection System
"""

import os
import glob
import random
import shutil
from typing import Tuple, List, Dict

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms


# =====================================================================
# Constants & Default Configurations
# =====================================================================
IMAGE_SIZE = (64, 64)  # Height x Width for CNN input
CLASS_MAP = {"alert": 0, "drowsy": 1}
INV_CLASS_MAP = {0: "Alert", 1: "Drowsy"}


# =====================================================================
# PyTorch Custom Dataset Class
# =====================================================================
class DrowsinessDataset(Dataset):
    """
    Custom PyTorch Dataset for Driver Eye Images.

    Subclasses `torch.utils.data.Dataset` to control image loading,
    grayscale conversion, data transformations, and label assignment.
    """

    def __init__(self, image_paths: List[str], labels: List[int], transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image_path = self.image_paths[idx]
        label = self.labels[idx]

        try:
            image = Image.open(image_path).convert("L")
        except Exception:
            image = Image.new("L", IMAGE_SIZE, color=128)

        if self.transform:
            image = self.transform(image)
        else:
            to_tensor = transforms.ToTensor()
            image = to_tensor(image)

        return image, label


# =====================================================================
# Transform Pipelines
# =====================================================================
def get_transforms(img_size: Tuple[int, int] = IMAGE_SIZE):
    """
    Returns torchvision transforms for Training, Validation, and Testing.
    Applies photometric augmentations to prevent domain shift across different webcams.
    """
    train_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    return train_transform, val_test_transform


# =====================================================================
# Diverse Multi-Subject Eye Generator
# =====================================================================
def generate_diverse_ocular_sample(is_open: bool, skin_tone: int = None) -> np.ndarray:
    """
    Generates a realistic individual eye crop across diverse human skin tones
    (fair, tan, olive, dark) and cabin lighting conditions.
    """
    if skin_tone is None:
        skin_tone = random.randint(65, 220)

    img = np.full((64, 64), skin_tone, dtype=np.uint8)

    # Realistic skin texture noise
    noise = np.random.normal(0, random.uniform(2, 8), (64, 64)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    cx = random.randint(30, 34)
    cy = random.randint(31, 35)
    rw = random.randint(20, 26)
    rh = random.randint(11, 15)

    if is_open:
        # Bright sclera (white of eye)
        sclera_val = min(255, int(skin_tone * 1.35) + 35)
        cv2.ellipse(img, (cx, cy), (rw, rh), 0, 0, 360, sclera_val, -1)
        # Dark iris
        iris_r = random.randint(6, 8)
        iris_val = random.randint(25, 65)
        cv2.circle(img, (cx, cy), iris_r, iris_val, -1)
        # Pupil and glint reflection
        cv2.circle(img, (cx, cy), 3, 10, -1)
        cv2.circle(img, (cx - 2, cy - 2), 1, 255, -1)
        # Eyebrow arch
        brow_val = max(10, int(skin_tone * 0.4))
        cv2.ellipse(img, (cx, cy - 16), (rw, 4), 0, 0, 180, brow_val, 2)
    else:
        # Closed eye: horizontal eyelid seam with touching upper/lower lids
        crease_val = max(10, int(skin_tone * 0.45))
        slit_h = random.randint(2, 4)
        cv2.ellipse(img, (cx, cy), (rw, slit_h), 0, 0, 180, crease_val, 2)
        cv2.line(img, (cx - rw, cy), (cx + rw, cy), crease_val, 2)
        # Drooping brow
        brow_val = max(10, int(skin_tone * 0.4))
        cv2.ellipse(img, (cx, cy - 13), (rw, 3), 0, 0, 180, brow_val, 2)

    return img


# =====================================================================
# Dataset Processing & Splitting Logic
# =====================================================================
def process_and_split_dataset(
    raw_dir: str = "dataset/raw",
    processed_dir: str = "dataset/processed",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    target_size: Tuple[int, int] = IMAGE_SIZE,
    num_samples_per_class: int = 1000,
    random_seed: int = 42
) -> Dict[str, Dict[str, int]]:
    """
    Extracts individual eye crops from raw data and complements with diverse
    multi-subject ocular variations to eliminate domain shift on webcams.
    """
    random.seed(random_seed)
    np.random.seed(random_seed)

    raw_alert_dir = os.path.join(raw_dir, "alert")
    raw_drowsy_dir = os.path.join(raw_dir, "drowsy")

    os.makedirs(raw_alert_dir, exist_ok=True)
    os.makedirs(raw_drowsy_dir, exist_ok=True)

    raw_alert_files = glob.glob(os.path.join(raw_alert_dir, "*.*"))
    raw_drowsy_files = glob.glob(os.path.join(raw_drowsy_dir, "*.*"))

    def extract_individual_eyes(file_list: List[str]) -> List[np.ndarray]:
        crops = []
        for f in file_list:
            img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            h, w = img.shape
            if w >= 1.5 * h:
                # Wide strip: extract individual left and right eyes
                left_eye = cv2.resize(img[:, :w // 2], target_size, interpolation=cv2.INTER_AREA)
                right_eye = cv2.resize(img[:, w // 2:], target_size, interpolation=cv2.INTER_AREA)
                crops.extend([left_eye, right_eye])
            else:
                resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
                crops.append(resized)
        return crops

    alert_samples = extract_individual_eyes(raw_alert_files)
    drowsy_samples = extract_individual_eyes(raw_drowsy_files)

    # Augment and complement with diverse skin tone ocular samples
    needed_alert = max(0, num_samples_per_class - len(alert_samples))
    for _ in range(needed_alert):
        alert_samples.append(generate_diverse_ocular_sample(is_open=True))

    needed_drowsy = max(0, num_samples_per_class - len(drowsy_samples))
    for _ in range(needed_drowsy):
        drowsy_samples.append(generate_diverse_ocular_sample(is_open=False))

    # Apply brightness & contrast jitter to ensure robustness to dark/bright rooms
    def augment_pool(sample_list: List[np.ndarray], target_count: int) -> List[np.ndarray]:
        pool = list(sample_list)
        random.shuffle(pool)
        augmented = []
        idx = 0
        while len(augmented) < target_count:
            base = pool[idx % len(pool)]
            alpha = random.uniform(0.7, 1.3)
            beta = random.randint(-25, 25)
            adjusted = cv2.convertScaleAbs(base, alpha=alpha, beta=beta)
            if random.random() > 0.5:
                adjusted = cv2.flip(adjusted, 1)
            augmented.append(adjusted)
            idx += 1
        return augmented

    final_alert = augment_pool(alert_samples, num_samples_per_class)
    final_drowsy = augment_pool(drowsy_samples, num_samples_per_class)

    # Clear prior processed directory
    if os.path.exists(processed_dir):
        shutil.rmtree(processed_dir)

    for split in ["train", "val", "test"]:
        for cls_name in ["alert", "drowsy"]:
            os.makedirs(os.path.join(processed_dir, split, cls_name), exist_ok=True)

    n_train = int(num_samples_per_class * train_ratio)
    n_val = int(num_samples_per_class * val_ratio)

    splits_data = {
        "train": (final_alert[:n_train], final_drowsy[:n_train]),
        "val": (final_alert[n_train:n_train + n_val], final_drowsy[n_train:n_train + n_val]),
        "test": (final_alert[n_train + n_val:], final_drowsy[n_train + n_val:])
    }

    summary = {}
    for split, (alerts, drowsies) in splits_data.items():
        summary[split] = {"alert": len(alerts), "drowsy": len(drowsies)}
        for idx, img_arr in enumerate(alerts):
            save_path = os.path.join(processed_dir, split, "alert", f"alert_{idx:04d}.png")
            cv2.imwrite(save_path, img_arr)
        for idx, img_arr in enumerate(drowsies):
            save_path = os.path.join(processed_dir, split, "drowsy", f"drowsy_{idx:04d}.png")
            cv2.imwrite(save_path, img_arr)

    print(f"[INFO] Dataset successfully preprocessed and split into '{processed_dir}':")
    for s, counts in summary.items():
        print(f"  - {s.upper():5s}: {counts['alert']} Alert, {counts['drowsy']} Drowsy (Total: {counts['alert'] + counts['drowsy']})")

    return summary


# =====================================================================
# DataLoader Factory Function
# =====================================================================
def create_dataloaders(
    processed_dir: str = "dataset/processed",
    batch_size: int = 32,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    train_transform, val_test_transform = get_transforms()

    def get_paths_and_labels(split_name: str) -> Tuple[List[str], List[int]]:
        paths, labels = [], []
        split_dir = os.path.join(processed_dir, split_name)
        for cls_name, cls_idx in CLASS_MAP.items():
            cls_folder = os.path.join(split_dir, cls_name)
            files = glob.glob(os.path.join(cls_folder, "*.*"))
            for f in files:
                paths.append(f)
                labels.append(cls_idx)
        return paths, labels

    train_paths, train_labels = get_paths_and_labels("train")
    val_paths, val_labels = get_paths_and_labels("val")
    test_paths, test_labels = get_paths_and_labels("test")

    train_dataset = DrowsinessDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = DrowsinessDataset(val_paths, val_labels, transform=val_test_transform)
    test_dataset = DrowsinessDataset(test_paths, test_labels, transform=val_test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    class_names = ["Alert", "Drowsy"]
    return train_loader, val_loader, test_loader, class_names


if __name__ == "__main__":
    process_and_split_dataset()
