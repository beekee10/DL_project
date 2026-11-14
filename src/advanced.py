"""
advanced.py - Advanced Features: ONNX Export, OpenCV DNN Inference, Grad-CAM, & Benchmarks.

This module provides industry-grade enhancements kept cleanly separated from
the beginner-friendly core pipeline:
1. ONNX Model Export: Converts PyTorch weights to the cross-platform Open Neural
   Network Exchange format for portable deployment.
2. OpenCV DNN Runtime: Performs model inference using OpenCV's built-in C++ DNN engine
   without requiring PyTorch in production.
3. Grad-CAM (Gradient-Weighted Class Activation Mapping): Computes spatial heatmaps
   showing which visual regions (pupils, eyelids, brows) influenced the CNN's decision.
4. Latency & Throughput Benchmark: Measures P50, P95, and P99 latency and FPS.

Author: Driver Drowsiness Detection System
"""

import os
import sys
import time
from typing import Tuple, List, Optional

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from src.model import DrowsinessCNN
from src.dataset import create_dataloaders


# =====================================================================
# 1. ONNX Model Export
# =====================================================================
def export_to_onnx(
    model_path: str = "models/best_model.pth",
    onnx_path: str = "models/drowsiness_cnn.onnx",
    input_size: Tuple[int, int] = (64, 64)
) -> str:
    """
    Exports trained PyTorch weights to an ONNX graph.

    Why ONNX?
    1. Interoperability: Run on C++, Rust, TensorRT, OpenVINO, or mobile devices (iOS/Android).
    2. Lightweight Deployment: Production servers/edge devices do not need heavy PyTorch installed.
    """
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    device = torch.device("cpu")

    model = DrowsinessCNN(num_classes=2)
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    dummy_input = torch.randn(1, 1, input_size[0], input_size[1], device=device)

    # Export using PyTorch ONNX exporter (dynamo=False ensures full compatibility with cv2.dnn)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamo=False
    )

    print(f"[INFO] Successfully exported ONNX model to: '{onnx_path}'")
    return onnx_path


# =====================================================================
# 2. OpenCV DNN Inference Engine
# =====================================================================
class OpenCVDNNPredictor:
    """
    Runs model inference using OpenCV's native Deep Neural Network (DNN) module.
    Completely eliminates PyTorch runtime dependency in production!
    """

    def __init__(self, onnx_path: str = "models/drowsiness_cnn.onnx"):
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"ONNX model not found at '{onnx_path}'. Run export_to_onnx() first.")

        self.net = cv2.dnn.readNetFromONNX(onnx_path)
        # Prefer OpenCV's optimized CPU backend
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.classes = ["Alert", "Drowsy"]

    def predict(self, gray_roi: np.ndarray) -> Tuple[str, float]:
        """
        Preprocesses and predicts class using OpenCV DNN.
        `cv2.dnn.blobFromImage` performs resizing, scaling (1/255), and mean subtraction.
        """
        if len(gray_roi.shape) == 3:
            gray_roi = cv2.cvtColor(gray_roi, cv2.COLOR_BGR2GRAY)

        resized = cv2.resize(gray_roi, (64, 64), interpolation=cv2.INTER_AREA)

        # Map uint8 [0, 255] -> float32 [-1, 1]:
        # blob = (pixel / 255.0 - 0.5) / 0.5 = (pixel / 127.5) - 1.0
        # blobFromImage: scale=1.0/127.5, mean=127.5
        blob = cv2.dnn.blobFromImage(
            resized,
            scalefactor=1.0 / 127.5,
            size=(64, 64),
            mean=(127.5,),
            swapRB=False,
            crop=False
        )

        self.net.setInput(blob)
        raw_output = self.net.forward()  # Shape: (1, 2)

        # Compute Softmax manually
        exp_vals = np.exp(raw_output - np.max(raw_output))
        probs = exp_vals / np.sum(exp_vals)
        prob_alert, prob_drowsy = probs[0, 0], probs[0, 1]

        if prob_drowsy >= 0.5:
            return "Drowsy", float(prob_drowsy)
        return "Alert", float(prob_alert)


# =====================================================================
# 3. Grad-CAM (Explainable AI / Model Interpretability)
# =====================================================================
class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM).

    Grad-CAM explains CNN predictions by computing gradients of the predicted
    class score with respect to feature maps in the final convolutional layer (conv3).
    A high gradient indicates that a region strongly contributed to the decision.
    """

    def __init__(self, model: DrowsinessCNN, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """
        Generates a 2D Grad-CAM heatmap for a single image tensor.
        """
        self.model.eval()
        self.model.zero_grad()

        # Forward pass
        output = self.model(input_tensor)
        score = output[0, class_idx]

        # Backward pass
        score.backward()

        # Global average pooling of gradients: weights alpha_k
        # Gradients shape: (1, Channels, H, W)
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)

        # Weighted combination of forward activation maps
        cam = torch.sum(weights * self.activations, dim=1).squeeze().cpu().numpy()

        # Apply ReLU to focus only on positive contributions
        cam = np.maximum(cam, 0)

        # Normalize to [0, 1]
        if np.max(cam) != 0:
            cam = cam / np.max(cam)

        return cam


def visualize_gradcam(
    model_path: str = "models/best_model.pth",
    test_image_dir: str = "dataset/processed/test",
    save_path: str = "outputs/gradcam_sample.png"
):
    """
    Computes and plots Grad-CAM heatmaps for Alert and Drowsy test samples.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    device = torch.device("cpu")

    model = DrowsinessCNN(num_classes=2).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint)
    model.eval()

    gradcam = GradCAM(model, target_layer=model.conv3)

    classes = ["alert", "drowsy"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))

    for row_idx, cls_name in enumerate(classes):
        folder = os.path.join(test_image_dir, cls_name)
        img_file = sorted(os.listdir(folder))[0]
        img_path = os.path.join(folder, img_file)

        raw_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        resized = cv2.resize(raw_img, (64, 64))

        # Preprocess to tensor
        tensor = torch.from_numpy(resized).float() / 255.0
        tensor = ((tensor - 0.5) / 0.5).unsqueeze(0).unsqueeze(0).to(device)
        tensor.requires_grad = True

        target_class = 0 if cls_name == "alert" else 1
        cam = gradcam.generate_heatmap(tensor, class_idx=target_class)

        # Resize heatmap to 64x64
        cam_resized = cv2.resize(cam, (64, 64))
        heatmap_color = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        raw_rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        overlay = cv2.addWeighted(raw_rgb, 0.6, heatmap_color, 0.4, 0)

        # Plot
        axes[row_idx, 0].imshow(resized, cmap="gray")
        axes[row_idx, 0].set_title(f"Original Input ({cls_name.upper()})", fontsize=10, fontweight="bold")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(cam_resized, cmap="jet")
        axes[row_idx, 1].set_title("Grad-CAM Activation", fontsize=10, fontweight="bold")
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(overlay)
        axes[row_idx, 2].set_title("Superimposed Heatmap", fontsize=10, fontweight="bold")
        axes[row_idx, 2].axis("off")

    plt.suptitle("Grad-CAM Visual Explanations: Alert vs. Drowsy Features", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[INFO] Grad-CAM visual explanations saved to: '{save_path}'")


# =====================================================================
# 4. Latency & FPS Benchmark
# =====================================================================
def benchmark_inference(
    pytorch_model_path: str = "models/best_model.pth",
    onnx_path: str = "models/drowsiness_cnn.onnx",
    num_runs: int = 100
):
    """
    Benchmarks CPU inference latency and throughput for PyTorch vs. OpenCV DNN.
    """
    print("\n" + "=" * 65)
    print("      INFERENCE SPEED & FPS LATENCY BENCHMARK (100 RUNS)       ")
    print("=" * 65)

    # 1. PyTorch Benchmark
    device = torch.device("cpu")
    pt_model = DrowsinessCNN(num_classes=2).to(device)
    ckpt = torch.load(pytorch_model_path, map_location=device)
    pt_model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    pt_model.eval()

    dummy_tensor = torch.randn(1, 1, 64, 64)

    # Warmup
    for _ in range(10):
        with torch.no_grad():
            _ = pt_model(dummy_tensor)

    pt_times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = pt_model(dummy_tensor)
        pt_times.append((time.perf_counter() - t0) * 1000.0)  # ms

    # 2. OpenCV DNN Benchmark
    dnn_predictor = OpenCVDNNPredictor(onnx_path=onnx_path)
    dummy_img = np.zeros((64, 64), dtype=np.uint8)

    # Warmup
    for _ in range(10):
        _ = dnn_predictor.predict(dummy_img)

    dnn_times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = dnn_predictor.predict(dummy_img)
        dnn_times.append((time.perf_counter() - t0) * 1000.0)  # ms

    def stats(arr):
        return {
            "mean": np.mean(arr),
            "p50": np.percentile(arr, 50),
            "p95": np.percentile(arr, 95),
            "p99": np.percentile(arr, 99),
            "fps": 1000.0 / np.mean(arr)
        }

    pt_stats = stats(pt_times)
    dnn_stats = stats(dnn_times)

    print(f"PyTorch CPU Runtime:")
    print(f"  - Mean Latency: {pt_stats['mean']:.2f} ms | P50: {pt_stats['p50']:.2f} ms | P95: {pt_stats['p95']:.2f} ms")
    print(f"  - Throughput:   {pt_stats['fps']:.1f} FPS\n")

    print(f"OpenCV DNN (ONNX) Runtime:")
    print(f"  - Mean Latency: {dnn_stats['mean']:.2f} ms | P50: {dnn_stats['p50']:.2f} ms | P95: {dnn_stats['p95']:.2f} ms")
    print(f"  - Throughput:   {dnn_stats['fps']:.1f} FPS")
    print("=" * 65)


if __name__ == "__main__":
    print("Running Module 7: Advanced Features...")
    export_to_onnx()
    visualize_gradcam()
    benchmark_inference()
