"""
evaluate.py - Model Evaluation & Performance Metrics for Driver Drowsiness Detection.

Evaluates the trained PyTorch DrowsinessCNN on the unseen Test set:
1. Accuracy, Precision, Recall, F1-score, and Confusion Matrix.
2. Saves confusion matrix heatmap (`outputs/confusion_matrix.png`).
3. Saves evaluation text report (`outputs/evaluation_report.txt`).
4. Saves a grid of the most uncertain/misclassified test images (`outputs/misclassified.png`).

Author: Driver Drowsiness Detection System
"""

import os
import sys
from typing import Any, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn.functional as F

from src.dataset import create_dataloaders
from src.model import DrowsinessCNN


class ModelEvaluator:
    """Evaluates a trained DrowsinessCNN model on the held-out test split."""

    def __init__(
        self,
        model_path: str = "models/best_model.pth",
        processed_dir: str = "dataset/processed",
        batch_size: int = 64,
        device: str = None,
    ):
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model_path = model_path
        self.processed_dir = processed_dir

        _, _, self.test_loader, self.class_names = create_dataloaders(
            processed_dir=processed_dir, batch_size=batch_size
        )

        self.model = DrowsinessCNN(num_classes=len(self.class_names)).to(self.device)
        self._load_checkpoint()

    def _load_checkpoint(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model checkpoint not found at '{self.model_path}'. Run training first: python main.py --mode train"
            )
        checkpoint = torch.load(self.model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(
                f"[INFO] Loaded checkpoint from epoch {checkpoint.get('epoch', 'N/A')} "
                f"(Val Loss: {checkpoint.get('val_loss', 0.0):.4f})"
            )
        else:
            self.model.load_state_dict(checkpoint)
        self.model.eval()

    def run_evaluation(self) -> Dict[str, Any]:
        all_preds, all_targets, all_probs = [], [], []
        misclassified_items = []
        test_paths = self.test_loader.dataset.image_paths
        sample_offset = 0

        with torch.inference_mode():
            for images, labels in self.test_loader:
                images = images.to(self.device)
                outputs = self.model(images)
                probs = F.softmax(outputs, dim=1).cpu().numpy()
                preds = np.argmax(probs, axis=1)
                labels_np = labels.numpy()

                for i in range(len(labels_np)):
                    if preds[i] != labels_np[i]:
                        misclassified_items.append({
                            "path": test_paths[sample_offset + i],
                            "true": int(labels_np[i]),
                            "pred": int(preds[i]),
                            "conf": float(probs[i, preds[i]]),
                        })
                sample_offset += len(labels_np)

                all_preds.extend(preds)
                all_targets.extend(labels_np)
                all_probs.extend(probs)

        y_true = np.array(all_targets)
        y_pred = np.array(all_preds)
        y_prob = np.array(all_probs)

        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_alert": precision_score(y_true, y_pred, pos_label=0, zero_division=0),
            "recall_alert": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
            "precision_drowsy": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
            "recall_drowsy": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
            "f1_macro": f1_score(y_true, y_pred, average="macro"),
            "confusion_matrix": confusion_matrix(y_true, y_pred),
            "classification_report": classification_report(y_true, y_pred, target_names=self.class_names, digits=4),
            "y_true": y_true,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "misclassified": misclassified_items,
        }

    def display_results(self, metrics: Dict[str, Any]):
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
        print(f"  - False Positives (Alert flagged as Drowsy):   {fp}  (False alarm annoyance)")
        print(f"  - False Negatives (Drowsy missed as Alert):    {fn}  (Safety-critical failure mode)")
        print(f"  - True Positives  (Drowsy correctly detected): {tp}\n")
        print("Scikit-Learn Classification Report:")
        print(metrics["classification_report"])
        print("=" * 65)

    def plot_confusion_matrix(self, cm: np.ndarray, save_path: str = "outputs/confusion_matrix.png"):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig, ax = plt.subplots(figsize=(6, 5))
        cax = ax.matshow(cm, cmap="Blues", alpha=0.85)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                color = "white" if val > cm.max() / 2 else "black"
                ax.text(j, i, f"{val}", ha="center", va="center", color=color, fontsize=14, fontweight="bold")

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
        print(f"[INFO] Confusion matrix figure saved to '{save_path}'")

    def plot_misclassified(self, misclassified: list, max_items: int = 16, save_path: str = "outputs/misclassified.png"):
        """Saves a grid of misclassified test samples for error analysis."""
        if not misclassified:
            print("[INFO] Zero misclassified samples on test set — skipping error grid.")
            return
        import cv2
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        samples = sorted(misclassified, key=lambda x: x["conf"], reverse=True)[:max_items]
        cols = min(4, len(samples))
        rows = (len(samples) + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.8))
        axes = np.array(axes).reshape(-1)
        for idx, ax in enumerate(axes):
            ax.axis("off")
            if idx < len(samples):
                item = samples[idx]
                img = cv2.imread(item["path"], cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    ax.imshow(img, cmap="gray")
                t_lbl = self.class_names[item["true"]]
                p_lbl = self.class_names[item["pred"]]
                ax.set_title(f"T:{t_lbl} | P:{p_lbl}\n({item['conf']*100:.1f}%)", fontsize=9, color="crimson")

        plt.suptitle("Misclassified Test Samples", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()
        print(f"[INFO] Misclassified sample grid saved to '{save_path}'")

    def save_report_text(self, metrics: Dict[str, Any], save_path: str = "outputs/evaluation_report.txt"):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            f.write("DRIVER DROWSINESS DETECTION SYSTEM - MODEL EVALUATION REPORT\n")
            f.write("=" * 65 + "\n")
            f.write(f"Accuracy:         {metrics['accuracy'] * 100:.2f}%\n")
            f.write(f"Alert Precision:  {metrics['precision_alert'] * 100:.2f}%\n")
            f.write(f"Alert Recall:     {metrics['recall_alert'] * 100:.2f}%\n")
            f.write(f"Drowsy Precision: {metrics['precision_drowsy'] * 100:.2f}%\n")
            f.write(f"Drowsy Recall:    {metrics['recall_drowsy'] * 100:.2f}% (Safety Critical)\n")
            f.write(f"Macro F1-Score:   {metrics['f1_macro']:.4f}\n\n")
            f.write("Classification Report:\n")
            f.write(metrics["classification_report"] + "\n")
        print(f"[INFO] Evaluation report saved to '{save_path}'")


def evaluate_model(
    model_path: str = "models/best_model.pth",
    processed_dir: str = "dataset/processed",
):
    evaluator = ModelEvaluator(model_path=model_path, processed_dir=processed_dir)
    metrics = evaluator.run_evaluation()
    evaluator.display_results(metrics)
    evaluator.plot_confusion_matrix(metrics["confusion_matrix"])
    evaluator.plot_misclassified(metrics["misclassified"])
    evaluator.save_report_text(metrics)
    return metrics


if __name__ == "__main__":
    print("=" * 60)
    print("Running Module 4: Model Evaluation")
    print("=" * 60)
    evaluate_model()
