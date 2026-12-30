"""
train.py - PyTorch Training and Validation Pipeline for DrowsinessCNN.

Demonstrates the standard PyTorch supervised learning workflow:
1. Load mini-batches from DataLoader.
2. Forward pass raw logits through DrowsinessCNN.
3. Compute CrossEntropyLoss (internally applies LogSoftmax + NLLLoss).
4. Reset previous gradients with optimizer.zero_grad().
5. Run backpropagation with loss.backward().
6. Update weights with optimizer.step().
7. Evaluate generalization on the separate validation split with torch.inference_mode().
8. Save the lowest-validation-loss checkpoint to `models/best_model.pth`.
"""

import csv
import os
import sys
import time
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from src.dataset import create_dataloaders
from src.model import DrowsinessCNN


class Trainer:
    """Manages model training, validation, checkpoint saving, and curve plotting."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        learning_rate: float = 0.001,
        device: str = None,
    ):
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        # CrossEntropyLoss expects raw unnormalized logits of shape (B, 2)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }

    def train_epoch(self) -> Tuple[float, float]:
        """Runs one full training pass over `train_loader`."""
        self.model.train()  # Enables Dropout and BatchNorm batch statistics
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in self.train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Clear gradients accumulated from previous batch
            self.optimizer.zero_grad()

            # Forward propagation: images (B, 1, 80, 80) -> logits (B, 2)
            logits = self.model(images)
            loss = self.criterion(logits, labels)

            # Backpropagation and parameter update
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(logits, dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        return running_loss / total, (correct / total) * 100.0

    def validate_epoch(self) -> Tuple[float, float]:
        """Evaluates the model on `val_loader` without updating weights."""
        self.model.eval()  # Disables Dropout and uses running BatchNorm averages
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.inference_mode():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                logits = self.model(images)
                loss = self.criterion(logits, labels)

                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(logits, dim=1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

        return running_loss / total, (correct / total) * 100.0

    def fit(
        self,
        num_epochs: int = 12,
        save_path: str = "models/best_model.pth",
        log_csv_path: str = "outputs/training_log.csv",
    ) -> Dict[str, List[float]]:
        """Trains for `num_epochs` and saves the checkpoint with lowest validation loss."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        os.makedirs(os.path.dirname(log_csv_path), exist_ok=True)

        best_val_loss = float("inf")
        start_time = time.time()

        print("\n" + "=" * 72)
        print(f"Starting PyTorch Training on Device: {self.device} | Epochs: {num_epochs}")
        print("=" * 72)

        with open(log_csv_path, "w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "epoch_sec"])

            for epoch in range(1, num_epochs + 1):
                epoch_start = time.time()
                train_loss, train_acc = self.train_epoch()
                val_loss, val_acc = self.validate_epoch()

                self.history["train_loss"].append(train_loss)
                self.history["val_loss"].append(val_loss)
                self.history["train_acc"].append(train_acc)
                self.history["val_acc"].append(val_acc)

                duration = time.time() - epoch_start
                writer.writerow([
                    epoch,
                    f"{train_loss:.6f}",
                    f"{train_acc:.2f}",
                    f"{val_loss:.6f}",
                    f"{val_acc:.2f}",
                    f"{duration:.2f}",
                ])

                checkpoint_msg = ""
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state_dict": self.model.state_dict(),
                            "optimizer_state_dict": self.optimizer.state_dict(),
                            "val_loss": val_loss,
                            "val_acc": val_acc,
                        },
                        save_path,
                    )
                    checkpoint_msg = " [Saved Best Checkpoint]"

                print(
                    f"Epoch [{epoch:02d}/{num_epochs:02d}] "
                    f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                    f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
                    f"Time: {duration:.1f}s{checkpoint_msg}",
                    flush=True,
                )

        total_duration = time.time() - start_time
        print("=" * 72)
        print(f"Training Complete in {total_duration:.1f}s. Best Val Loss: {best_val_loss:.4f}")
        print(f"Best weights saved to '{save_path}' | Log saved to '{log_csv_path}'")
        return self.history

    def plot_history(self, save_path: str = "outputs/training_curves.png"):
        """Saves side-by-side Training vs. Validation Loss and Accuracy graphs."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        epochs = range(1, len(self.history["train_loss"]) + 1)

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.history["train_loss"], "b-o", label="Training Loss")
        plt.plot(epochs, self.history["val_loss"], "r--s", label="Validation Loss")
        plt.title("Loss vs. Epochs", fontsize=13, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Cross-Entropy Loss")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()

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
        print(f"[INFO] Training curves saved to '{save_path}'")


def run_training(
    epochs: int = 12,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    processed_dir: str = "dataset/processed",
    model_save_path: str = "models/best_model.pth",
    plot_save_path: str = "outputs/training_curves.png",
):
    """Loads DataLoaders, trains DrowsinessCNN, and plots history curves."""
    train_loader, val_loader, _, classes = create_dataloaders(
        processed_dir=processed_dir, batch_size=batch_size
    )
    model = DrowsinessCNN(num_classes=len(classes))
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=learning_rate,
    )
    history = trainer.fit(num_epochs=epochs, save_path=model_save_path)
    trainer.plot_history(save_path=plot_save_path)
    return model, history


if __name__ == "__main__":
    print("=" * 60)
    print("Running PyTorch Model Training Pipeline")
    print("=" * 60)
    run_training(epochs=12, batch_size=64, learning_rate=0.001)
