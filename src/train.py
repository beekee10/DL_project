"""
train.py - Complete PyTorch Training Pipeline for Driver Drowsiness Detection.

This module implements:
1. Model initialization and moving to appropriate device (CPU or GPU).
2. Loss function (`nn.CrossEntropyLoss`) and Optimizer (`optim.Adam`).
3. Training loop with forward propagation, loss computation, backpropagation, and weight update.
4. Validation loop with `torch.no_grad()` to monitor generalization and avoid overfitting.
5. Model checkpointing: Saving the best model weights based on minimum validation loss.
6. Generation and saving of training & validation loss and accuracy curves.

Author: Driver Drowsiness Detection System
"""

import os
import sys
import time
from typing import Dict, List, Tuple

# Ensure project root is in sys.path for direct script execution
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# Import custom modules from src package
from src.dataset import create_dataloaders
from src.model import DrowsinessCNN


# =====================================================================
# Training Engine
# =====================================================================
class Trainer:
    """
    Manages the complete training lifecycle for the DrowsinessCNN.

    Why encapsulate in a Trainer class?
    It keeps state (model, optimizer, criterion, history) bundled cleanly,
    making experimentation, unit testing, and interview explanations straightforward.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-4,
        device: str = None
    ):
        # Auto-detect hardware accelerator: CUDA GPU or CPU
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        # -------------------------------------------------------------
        # Loss Function: CrossEntropyLoss
        # -------------------------------------------------------------
        # Why CrossEntropyLoss?
        # For multi-class or binary classification with mutually exclusive classes,
        # CrossEntropyLoss combines nn.LogSoftmax() and nn.NLLLoss() into one
        # numerically stable formulation. It heavily penalizes incorrect predictions
        # that have high confidence.
        self.criterion = nn.CrossEntropyLoss()

        # -------------------------------------------------------------
        # Optimizer: Adam (Adaptive Moment Estimation)
        # -------------------------------------------------------------
        # Why Adam?
        # Adam adapts the learning rate for each parameter individually by
        # combining momentum (first moment: moving average of gradients) and
        # RMSprop (second moment: moving average of squared gradients).
        # weight_decay (L2 Regularization) penalizes excessively large weights,
        # discouraging the network from memorizing noise.
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Learning rate scheduler: Reduces LR by 50% if val loss stalls for 2 epochs
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=2
        )

        # History tracker for plotting
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": []
        }

    def train_epoch(self) -> Tuple[float, float]:
        """
        Executes one full pass over the training dataset.

        Key PyTorch concepts explained:
        1. model.train(): Enables training behaviors (Dropout drops units,
           BatchNorm tracks running mean/variance).
        2. optimizer.zero_grad(): Clears gradients from the previous iteration.
           PyTorch accumulates gradients by default; forgetting this causes
           gradients to explode across batches!
        3. loss.backward(): Computes d(loss)/d(weight) via reverse-mode auto-differentiation.
        4. optimizer.step(): Updates weights: W_new = W_old - lr * grad_adjusted.
        """
        self.model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        for batch_idx, (images, labels) in enumerate(self.train_loader):
            # Move batch data to target device (CPU or GPU)
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Step 1: Zero out previous parameter gradients
            self.optimizer.zero_grad()

            # Step 2: Forward propagation
            outputs = self.model(images)

            # Step 3: Compute loss between model predictions and ground truth labels
            loss = self.criterion(outputs, labels)

            # Step 4: Backpropagation (compute gradients)
            loss.backward()

            # Step 5: Optimizer updates network weights
            self.optimizer.step()

            # Accumulate statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, dim=1)
            correct_predictions += (predicted == labels).sum().item()
            total_samples += labels.size(0)

        epoch_loss = running_loss / total_samples
        epoch_acc = (correct_predictions / total_samples) * 100.0
        return epoch_loss, epoch_acc

    def validate_epoch(self) -> Tuple[float, float]:
        """
        Executes one full pass over the validation dataset.

        Key PyTorch concepts explained:
        1. model.eval(): Disables Dropout (all neurons stay active) and freezes
           BatchNorm layers to use their learned running statistics.
        2. torch.no_grad(): Disables PyTorch's autograd tracking engine.
           Saves massive memory and speeds up forward execution during inference.
        """
        self.model.eval()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, dim=1)
                correct_predictions += (predicted == labels).sum().item()
                total_samples += labels.size(0)

        epoch_loss = running_loss / total_samples
        epoch_acc = (correct_predictions / total_samples) * 100.0
        return epoch_loss, epoch_acc

    def fit(
        self,
        num_epochs: int = 15,
        save_path: str = "models/best_model.pth"
    ) -> Dict[str, List[float]]:
        """
        Runs the full training loop for `num_epochs` with early model checkpointing.
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        best_val_loss = float("inf")
        start_time = time.time()

        print("\n" + "=" * 70)
        print(f"Starting Training on Device: {self.device} | Total Epochs: {num_epochs}")
        print("=" * 70)

        for epoch in range(1, num_epochs + 1):
            epoch_start = time.time()

            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate_epoch()

            # Step learning rate scheduler based on validation loss
            self.scheduler.step(val_loss)

            # Store in history
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)

            duration = time.time() - epoch_start

            # Checkpoint: Save model weights when validation loss achieves new minimum
            checkpoint_msg = ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc
                }, save_path)
                checkpoint_msg = " [Saved Best Checkpoint]"

            print(
                f"Epoch [{epoch:02d}/{num_epochs:02d}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
                f"Time: {duration:.1f}s{checkpoint_msg}"
            )

        total_duration = time.time() - start_time
        print("=" * 70)
        print(f"Training Complete in {total_duration:.1f} seconds. Best Val Loss: {best_val_loss:.4f}")
        print(f"Best model weights saved to: '{save_path}'")
        return self.history

    def plot_history(self, save_path: str = "outputs/training_curves.png"):
        """
        Visualizes and saves Training vs. Validation Loss and Accuracy curves.
        Crucial for demonstrating underfitting/overfitting analysis in interviews.
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        epochs = range(1, len(self.history["train_loss"]) + 1)

        plt.figure(figsize=(12, 5))

        # --- Subplot 1: Loss Curves ---
        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.history["train_loss"], "b-o", label="Training Loss")
        plt.plot(epochs, self.history["val_loss"], "r--s", label="Validation Loss")
        plt.title("Loss vs. Epochs", fontsize=13, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Cross-Entropy Loss")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()

        # --- Subplot 2: Accuracy Curves ---
        plt.subplot(1, 2, 2)
        plt.plot(epochs, self.history["train_acc"], "b-o", label="Training Accuracy")
        plt.plot(epochs, self.history["val_acc"], "g--s", label="Validation Accuracy")
        plt.title("Accuracy vs. Epochs (%)", fontsize=13, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"[INFO] Training performance curves saved to: '{save_path}'")


# =====================================================================
# Main Training Routine
# =====================================================================
def run_training(
    epochs: int = 12,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    model_save_path: str = "models/best_model.pth",
    plot_save_path: str = "outputs/training_curves.png"
):
    """Entry point to execute the complete training workflow."""
    train_loader, val_loader, test_loader, classes = create_dataloaders(batch_size=batch_size)

    model = DrowsinessCNN(num_classes=len(classes))
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=learning_rate
    )

    history = trainer.fit(num_epochs=epochs, save_path=model_save_path)
    trainer.plot_history(save_path=plot_save_path)
    return model, history


if __name__ == "__main__":
    print("=" * 60)
    print("Running Module 3: PyTorch Model Training Pipeline")
    print("=" * 60)
    run_training(epochs=12, batch_size=32)
