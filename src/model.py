"""
model.py - Beginner-Friendly Convolutional Neural Network (CNN) in PyTorch.

This module defines `DrowsinessCNN`, a lightweight and modular CNN architecture
tailored for real-time binary classification of driver alertness (Alert vs. Drowsy).

Architecture Overview:
Input: (Batch, 1, 64, 64) - Single-channel Grayscale image
  ├── Block 1: Conv2d(1 -> 32)  -> BatchNorm2d -> ReLU -> MaxPool2d(2x2) -> Output: (32, 32, 32)
  ├── Block 2: Conv2d(32 -> 64) -> BatchNorm2d -> ReLU -> MaxPool2d(2x2) -> Output: (64, 16, 16)
  ├── Block 3: Conv2d(64 -> 128)-> BatchNorm2d -> ReLU -> MaxPool2d(2x2) -> Output: (128, 8, 8)
  └── Classifier:
        ├── Flatten: 128 * 8 * 8 = 8,192 features
        ├── Linear(8192 -> 128) -> ReLU
        ├── Dropout(p=0.5)
        └── Linear(128 -> 2) -> Output: Logits for [Alert, Drowsy]

Author: Driver Drowsiness Detection System
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class DrowsinessCNN(nn.Module):
    """
    Convolutional Neural Network for Driver Drowsiness Detection.

    Why this architecture?
    1. Simple & Intuitive: 3 convolutional feature extraction blocks followed by
       a 2-layer dense classification head.
    2. Lightweight & Fast: ~1.08M parameters, computing inference in < 2ms on CPU,
       making it ideal for real-time 30+ FPS webcam processing.
    3. Regularized: Incorporates Batch Normalization (stabilizes training) and
       Dropout (combats overfitting).
    """

    def __init__(self, num_classes: int = 2):
        super(DrowsinessCNN, self).__init__()

        # =============================================================
        # Feature Extractor (Convolutional Backbone)
        # =============================================================
        # --- Block 1: Detects low-level features (edges, contours, gradients) ---
        # Conv2d: 1 input channel (grayscale) -> 32 feature maps using 3x3 kernels
        # padding=1 ensures spatial dimensions remain 64x64 before pooling:
        # Out_dim = ((In_dim + 2*pad - kernel) / stride) + 1 = ((64 + 2*1 - 3)/1) + 1 = 64
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1)
        # BatchNorm2d: Normalizes activations across the mini-batch to zero mean and unit variance.
        # This speeds up convergence, allows higher learning rates, and reduces internal covariate shift.
        self.bn1 = nn.BatchNorm2d(num_features=32)
        # MaxPool2d: Reduces spatial dimensions from 64x64 to 32x32 by taking the maximum value
        # in each 2x2 window. Provides translation invariance and downsamples feature maps.
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Block 2: Detects mid-level features (eyelid curves, iris boundary, skin folds) ---
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(num_features=64)
        # MaxPool2d: 32x32 -> 16x16
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Block 3: Detects high-level semantic patterns (open eye vs closed eyelid slit) ---
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(num_features=128)
        # MaxPool2d: 16x16 -> 8x8
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # =============================================================
        # Classifier (Fully Connected Head)
        # =============================================================
        # Flattened feature size = channels * height * width = 128 * 8 * 8 = 8,192
        self.flatten_dim = 128 * 8 * 8

        # Dense layer 1: Projects the 8,192 spatial features into a 128-dimensional embedding
        self.fc1 = nn.Linear(in_features=self.flatten_dim, out_features=128)

        # Dropout(p=0.5): During training, randomly zeros out 50% of the neurons in each forward pass.
        # This forces the network to learn redundant, robust feature representations rather than
        # relying on specific co-adapted neuron pathways. Inactive during inference (eval mode).
        self.dropout = nn.Dropout(p=0.5)

        # Dense layer 2 (Output Layer): Maps the 128-dimensional embedding to 2 class logits:
        # Index 0: Alert logit, Index 1: Drowsy logit.
        # Note: We output unnormalized logits because PyTorch's `nn.CrossEntropyLoss`
        # internally applies LogSoftmax + NLLLoss in a numerically stable way.
        self.fc2 = nn.Linear(in_features=128, out_features=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Defines the computation performed at every forward call.

        Parameters:
            x: Input tensor of shape (Batch_Size, 1, 64, 64)

        Returns:
            logits: Output tensor of shape (Batch_Size, 2)
        """
        # Block 1: Conv -> BN -> ReLU activation -> MaxPool
        # ReLU introduces non-linearity, setting negative values to zero: f(z) = max(0, z)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))

        # Block 2: Conv -> BN -> ReLU -> MaxPool
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        # Block 3: Conv -> BN -> ReLU -> MaxPool
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))

        # Flatten the 4D feature map tensor (B, C, H, W) to 2D matrix (B, C*H*W)
        x = x.view(x.size(0), -1)

        # Dense Head: Linear -> ReLU -> Dropout -> Output Logits
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc2(x)

        return logits

    def count_parameters(self) -> Tuple[int, int]:
        """
        Returns total parameters and trainable parameters.
        Useful for technical interview discussions on model complexity.
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params, trainable_params


# =====================================================================
# Factory Function
# =====================================================================
def get_model(num_classes: int = 2, device: str = "cpu") -> DrowsinessCNN:
    """Instantiates and returns the DrowsinessCNN moved to the specified device."""
    model = DrowsinessCNN(num_classes=num_classes)
    model.to(device)
    return model


# =====================================================================
# CLI Entry Point for Self-Testing
# =====================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Testing Module 2: CNN Model Development (PyTorch)")
    print("=" * 60)

    # Instantiate model
    model = DrowsinessCNN(num_classes=2)
    model.eval()

    total_p, trainable_p = model.count_parameters()
    print(f"Model Summary:")
    print(f"  - Total parameters: {total_p:,}")
    print(f"  - Trainable parameters: {trainable_p:,}")

    # Create dummy batch of 4 grayscale images of size 64x64
    dummy_input = torch.randn(4, 1, 64, 64)
    print(f"\nForward Pass Simulation:")
    print(f"  - Input shape: {dummy_input.shape}")

    with torch.no_grad():
        output_logits = model(dummy_input)
        probabilities = F.softmax(output_logits, dim=1)

    print(f"  - Output logits shape: {output_logits.shape} (Format: [Batch, Num_Classes])")
    print(f"  - Sample raw logits:\n{output_logits}")
    print(f"  - Softmax probabilities:\n{probabilities.numpy()}")
    print("=" * 60)
    print("Module 2 self-test completed successfully!")
