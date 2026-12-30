"""
model.py - Beginner-Friendly Convolutional Neural Network (CNN) in PyTorch.

Defines `DrowsinessCNN`, a small 3-block CNN for classifying 80x80 grayscale
driver face crops into two classes:
  - Class 0: Alert
  - Class 1: Drowsy

Tensor Shape Flow:
  Input      : (B, 1, 80, 80)
  Block 1    : (B, 16, 40, 40)
  Block 2    : (B, 32, 20, 20)
  Block 3    : (B, 64, 10, 10)
  Flatten    : (B, 6400)
  FC1 + ReLU : (B, 128)
  Output FC2 : (B, 2)  -> raw logits [Alert, Drowsy]
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


INPUT_IMG_SIZE = (80, 80)


class DrowsinessCNN(nn.Module):
    """
    Lightweight custom CNN for real-time Alert vs. Drowsy classification.
    Uses BatchNorm2d to stabilize training and Dropout(0.5) to reduce overfitting.
    """

    def __init__(self, num_classes: int = 2):
        super(DrowsinessCNN, self).__init__()

        # Block 1: (B, 1, 80, 80) -> Conv(pad=1) -> (B, 16, 80, 80) -> MaxPool -> (B, 16, 40, 40)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(num_features=16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 2: (B, 16, 40, 40) -> Conv(pad=1) -> (B, 32, 40, 40) -> MaxPool -> (B, 32, 20, 20)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(num_features=32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 3: (B, 32, 20, 20) -> Conv(pad=1) -> (B, 64, 20, 20) -> MaxPool -> (B, 64, 10, 10)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(num_features=64)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Classification Head: 64 * 10 * 10 = 6,400 features -> 128 -> 2 class logits
        self.flatten_dim = 64 * 10 * 10
        self.fc1 = nn.Linear(in_features=self.flatten_dim, out_features=128)
        self.dropout = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(in_features=128, out_features=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass mapping grayscale face tensor (B, 1, 80, 80) to raw logits (B, 2).
        Note: CrossEntropyLoss expects raw unnormalized logits, so Softmax is not applied here.
        """
        # Feature extraction blocks
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))  # -> (B, 16, 40, 40)
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))  # -> (B, 32, 20, 20)
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))  # -> (B, 64, 10, 10)

        # Flatten spatial feature maps into a 1D feature vector per image
        x = x.view(x.size(0), -1)                        # -> (B, 6400)

        # Dense classifier layers
        x = F.relu(self.fc1(x))                          # -> (B, 128)
        x = self.dropout(x)
        logits = self.fc2(x)                             # -> (B, 2)
        return logits

    def count_parameters(self) -> Tuple[int, int]:
        """Returns (total_params, trainable_params)."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params, trainable_params


def get_model(num_classes: int = 2, device: str = "cpu") -> DrowsinessCNN:
    """Instantiates DrowsinessCNN and places it on the target device."""
    model = DrowsinessCNN(num_classes=num_classes)
    model.to(device)
    return model


if __name__ == "__main__":
    print("=" * 60)
    print("Testing DrowsinessCNN (80x80 Grayscale Face Input)")
    print("=" * 60)
    model = DrowsinessCNN(num_classes=2)
    model.eval()
    total_p, trainable_p = model.count_parameters()
    print(f"Total parameters:     {total_p:,}")
    print(f"Trainable parameters: {trainable_p:,}")

    dummy_input = torch.randn(4, 1, 80, 80)
    with torch.inference_mode():
        logits = model(dummy_input)
        probs = F.softmax(logits, dim=1)
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Sample probs:\n{probs.numpy()}")
    print("=" * 60)
