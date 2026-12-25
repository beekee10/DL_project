"""
model.py - Beginner-Friendly Convolutional Neural Network (CNN) in PyTorch.

This module defines `DrowsinessCNN`, a lightweight 3-block CNN architecture
for real-time binary classification of driver face crops (Alert vs. Drowsy).

Architecture Overview:
Input: (Batch, 1, 80, 80) - Single-channel Grayscale face crop
  ├── Block 1: Conv2d(1 -> 16)  -> BatchNorm2d -> ReLU -> MaxPool2d(2x2) -> Output: (16, 40, 40)
  ├── Block 2: Conv2d(16 -> 32) -> BatchNorm2d -> ReLU -> MaxPool2d(2x2) -> Output: (32, 20, 20)
  ├── Block 3: Conv2d(32 -> 64) -> BatchNorm2d -> ReLU -> MaxPool2d(2x2) -> Output: (64, 10, 10)
  └── Classifier:
        ├── Flatten: 64 * 10 * 10 = 6,400 features
        ├── Linear(6400 -> 128) -> ReLU
        ├── Dropout(p=0.5)
        └── Linear(128 -> 2) -> Output: Logits for [Alert, Drowsy]

Author: Driver Drowsiness Detection System
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


INPUT_IMG_SIZE = (80, 80)


class DrowsinessCNN(nn.Module):
    """
    Lightweight Convolutional Neural Network for Driver Drowsiness Detection.

    Why this architecture?
    1. Beginner-Friendly: 3 clean Conv-BN-ReLU-MaxPool blocks + 2-layer MLP head.
    2. Real-Time on CPU: ~843K parameters (~3.4 MB in ONNX), running in ~1-2 ms
       per frame via OpenCV DNN on standard CPU hardware.
    3. Regularized: Uses BatchNorm2d to stabilize training and Dropout(0.5) to
       reduce overfitting on driver face crops.
    """

    def __init__(self, num_classes: int = 2):
        super(DrowsinessCNN, self).__init__()

        # --- Block 1: Low-level features (edges, facial contours, eyelid lines) ---
        # Input: (B, 1, 80, 80) -> Conv (padding=1 preserves 80x80) -> Pool -> (B, 16, 40, 40)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(num_features=16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Block 2: Mid-level features (eye sockets, brows, mouth geometry) ---
        # Input: (B, 16, 40, 40) -> Conv -> Pool -> (B, 32, 20, 20)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(num_features=32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Block 3: High-level semantic cues (eye closure, facial fatigue, alert gaze) ---
        # Input: (B, 32, 20, 20) -> Conv -> Pool -> (B, 64, 10, 10)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(num_features=64)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Classification Head ---
        # 80 / 2 / 2 / 2 = 10 -> 64 channels * 10 * 10 = 6,400 features
        self.flatten_dim = 64 * 10 * 10
        self.fc1 = nn.Linear(in_features=self.flatten_dim, out_features=128)
        self.dropout = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(in_features=128, out_features=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass mapping input tensor (B, 1, 80, 80) -> class logits (B, 2).
        """
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc2(x)
        return logits

    def count_parameters(self) -> Tuple[int, int]:
        """Returns (total_params, trainable_params)."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params, trainable_params


def get_model(num_classes: int = 2, device: str = "cpu") -> DrowsinessCNN:
    """Instantiates DrowsinessCNN and moves it to the target device."""
    model = DrowsinessCNN(num_classes=num_classes)
    model.to(device)
    return model


if __name__ == "__main__":
    print("=" * 60)
    print("Testing Module 2: DrowsinessCNN (80x80 Grayscale Face Input)")
    print("=" * 60)
    model = DrowsinessCNN(num_classes=2)
    model.eval()
    total_p, trainable_p = model.count_parameters()
    print(f"Total parameters:     {total_p:,}")
    print(f"Trainable parameters: {trainable_p:,}")

    dummy_input = torch.randn(4, 1, 80, 80)
    with torch.no_grad():
        logits = model(dummy_input)
        probs = F.softmax(logits, dim=1)
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Sample probs:\n{probs.numpy()}")
    print("=" * 60)
