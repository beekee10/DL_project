"""
evaluate.py - Model Evaluation & Performance Metrics for Driver Drowsiness Detection.

This module evaluates the trained PyTorch DrowsinessCNN on the unseen Test set:
1. Loads the best saved model weights (`models/best_model.pth`).
2. Evaluates predictions on the held-out Test dataset with `torch.no_grad()`.
3. Computes:
   - Accuracy
   - Precision (Alert and Drowsy)
   - Recall (Alert and Drowsy)
   - F1-score (harmonic mean)
   - Confusion Matrix
4. Saves visualization plots (`outputs/confusion_matrix.png`) and metrics report (`outputs/evaluation_report.txt`).

Why Recall for the 'Drowsy' class is the critical metric in safety-critical systems:
- A False Positive (predicting Drowsy when driver is Alert) triggers a harmless alarm beep.
- A False Negative (predicting Alert when driver is Drowsy / asleep) means NO alarm sounds,
  potentially resulting in a catastrophic vehicle crash!
- Therefore, Recall = TP / (TP + FN) for the Drowsy class must be maximized.

Author: Driver Drowsiness Detection System
"""

import os
import sys
from typing import Dict, Any

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import torch
import torch.nn.functional as F

from src.dataset import create_dataloaders
from src.model import DrowsinessCNN


# =====================================================================
# Evaluator Class
# =====================================================================
class ModelEvaluator:
    """Evaluates a trained DrowsinessCNN model on test data."""

    def __init__(
        self,
        model_path: str = "models/best_model.pth",
        processed_dir: str = "dataset/processed",
        batch_size: int = 32,
        device: str = None
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model_path = model_path
        self.processed_dir = processed_dir
        self.batch_size = batch_size

        # Create test dataloader
        _, _, self.test_loader, self.class_names = create_dataloaders(
            processed_dir=processed_dir,
            batch_size=batch_size
        )

        # Load model architecture and checkpoint
        self.model = DrowsinessCNN(num_classes=len(self.class_names)).to(self.device)
        self._load_checkpoint()

    def _load_checkpoint(self):
        """Loads saved weights from disk gracefully."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model checkpoint not found at '{self.model_path}'. "
                f"Please run training first: python src/train.py"
            )

        checkpoint = torch.load(self.model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"[INFO] Loaded checkpoint from epoch {checkpoint.get('epoch', 'N/A')} "
                  f"(Val Loss: {checkpoint.get('val_loss', 0.0):.4f})")
        else:
            self.model.load_state_dict(checkpoint)

        self.model.eval()

    def run_evaluation(self) -> Dict[str, Any]:
        """
        Runs batch inference across the entire test set without gradient tracking.
        Returns a dictionary of metrics, predictions, probabilities, and targets.
        """
        all_preds = []
        all_targets = []
        all_probs = []

        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device)
                outputs = self.model(images)
                probs = F.softmax(outputs, dim=1)

                _, predicted = torch.max(outputs, dim=1)

                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())

        y_true = np.array(all_targets)
        y_pred = np.array(all_preds)
        y_prob = np.array(all_probs)

        # Compute Core Metrics
        acc = accuracy_score(y_true, y_pred)
        prec_alert = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
        rec_alert = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
        prec_drowsy = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        rec_drowsy = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        f1_macro = f1_score(y_true, y_pred, average="macro")
        cm = confusion_matrix(y_true, y_pred)
        clf_rep = classification_report(y_true, y_pred, target_names=self.class_names, digits=4)

        metrics = {
            "accuracy": acc,
            "precision_alert": prec_alert,
            "recall_alert": rec_alert,
            "precision_drowsy": prec_drowsy,
            "recall_drowsy": rec_drowsy,
            "f1_macro": f1_macro,
            "confusion_matrix": cm,
            "classification_report": clf_rep,
            "y_true": y_true,
            "y_pred": y_pred,
            "y_prob": y_prob
        }

        return metrics

    def display_results(self, metrics: Dict[str, Any]):
        """Prints a professional, clean evaluation report to the console."""
        cm = metrics["confusion_matrix"]
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

        print("\n" + "=" * 65)
        print("          MODEL EVALUATION METRICS REPORT (TEST SET)         ")
        print("=" * 65)
        print(f"Overall Accuracy:  {metrics['accuracy'] * 100:.2f}%\n")
        print("Detailed Metrics by Class:")
        print(f"  - ALERT Class:   Precision = {metrics['precision_alert'] * 100:.2f}% | Recall = {metrics['recall_alert'] * 100:.2f}%")
        print(f"  - DROWSY Class:  Precision = {metrics['precision_drowsy'] * 100:.2f}% | Recall = {metrics['recall_drowsy'] * 100:.2f}%")
        print(f"  - Macro F1-Score: {metrics['f1_macro']:.4f}\n")
        print("Confusion Matrix Breakdown:")
        print(f"  - True Negatives  (Alert correctly detected):  {tn}")
        print(f"  - False Positives (Alert mistaken as Drowsy):   {fp}")
        print(f"  - False Negatives (Drowsy missed as Alert):    {fn}  <-- CRITICAL TO MINIMIZE")
        print(f"  - True Positives  (Drowsy correctly detected): {tp}\n")
        print("Scikit-Learn Classification Report:")
        print(metrics["classification_report"])
        print("=" * 65)

    def plot_confusion_matrix(self, cm: np.ndarray, save_path: str = "outputs/confusion_matrix.png"):
        """Generates and saves a clean, color-mapped confusion matrix heatmap."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        fig, ax = plt.subplots(figsize=(6, 5))
        cax = ax.matshow(cm, cmap="Blues", alpha=0.85)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                value = cm[i, j]
                text_color = "white" if value > cm.max() / 2 else "black"
                ax.text(j, i, f"{value}", ha="center", va="center", color=text_color, fontsize=14, fontweight="bold")

        fig.colorbar(cax)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(self.class_names, fontsize=11)
        ax.set_yticklabels(self.class_names, fontsize=11)
        ax.set_xlabel("Predicted Class", fontsize=12, labelpad=10, fontweight="bold")
        ax.set_ylabel("True Class", fontsize=12, labelpad=10, fontweight="bold")
        ax.set_title("Confusion Matrix (Test Set)", fontsize=13, pad=15, fontweight="bold")

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"[INFO] Confusion matrix figure saved to: '{save_path}'")

    def save_report_text(self, metrics: Dict[str, Any], save_path: str = "outputs/evaluation_report.txt"):
        """Saves textual report to file for persistent records."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            f.write("DRIVER DROWSINESS DETECTION SYSTEM - MODEL EVALUATION REPORT\n")
            f.write("=" * 65 + "\n")
            f.write(f"Accuracy: {metrics['accuracy'] * 100:.2f}%\n")
            f.write(f"Drowsy Precision: {metrics['precision_drowsy'] * 100:.2f}%\n")
            f.write(f"Drowsy Recall:    {metrics['recall_drowsy'] * 100:.2f}% (Safety Critical)\n")
            f.write(f"Macro F1-Score:   {metrics['f1_macro']:.4f}\n\n")
            f.write("Classification Report:\n")
            f.write(metrics["classification_report"] + "\n")
        print(f"[INFO] Evaluation text report saved to: '{save_path}'")


# =====================================================================
# Main Evaluation Function
# =====================================================================
def evaluate_model(
    model_path: str = "models/best_model.pth",
    processed_dir: str = "dataset/processed"
):
    evaluator = ModelEvaluator(model_path=model_path, processed_dir=processed_dir)
    metrics = evaluator.run_evaluation()
    evaluator.display_results(metrics)
    evaluator.plot_confusion_matrix(metrics["confusion_matrix"])
    evaluator.save_report_text(metrics)
    return metrics


if __name__ == "__main__":
    print("=" * 60)
    print("Running Module 4: Model Evaluation")
    print("=" * 60)
    evaluate_model()
