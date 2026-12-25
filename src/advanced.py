"""
advanced.py - ONNX Export, OpenCV DNN Predictor, and CPU Inference Benchmark.

Provides deployment and profiling utilities:
1. ONNX Export: Serializes the trained 80x80 DrowsinessCNN into a self-contained
   ONNX file (`models/drowsiness_cnn.onnx`) compatible with OpenCV DNN.
2. OpenCV DNN Predictor: Runs inference without PyTorch runtime overhead.
3. Latency & FPS Benchmark: Compares PyTorch CPU vs. OpenCV DNN CPU performance.

Author: Driver Drowsiness Detection System
"""

import os
import sys
import time
from typing import Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch

from src.model import DrowsinessCNN, INPUT_IMG_SIZE


def export_to_onnx(
    model_path: str = "models/best_model.pth",
    onnx_path: str = "models/drowsiness_cnn.onnx",
    input_size: Tuple[int, int] = INPUT_IMG_SIZE,
) -> str:
    """Exports trained PyTorch weights to a self-contained ONNX file."""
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

    sidecar = onnx_path + ".data"
    if os.path.exists(sidecar):
        os.remove(sidecar)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
    )

    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"[INFO] Exported ONNX model to '{onnx_path}' ({size_mb:.2f} MB)")
    return onnx_path


class OpenCVDNNPredictor:
    """Runs inference using OpenCV's built-in C++ DNN module (no PyTorch needed)."""

    def __init__(self, onnx_path: str = "models/drowsiness_cnn.onnx"):
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"ONNX model not found at '{onnx_path}'. Run export_to_onnx() first.")
        self.net = cv2.dnn.readNetFromONNX(onnx_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def predict(self, roi: np.ndarray) -> Tuple[str, float]:
        if len(roi.shape) == 3:
            roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(roi, INPUT_IMG_SIZE, interpolation=cv2.INTER_AREA)

        blob = cv2.dnn.blobFromImage(
            resized,
            scalefactor=1.0 / 127.5,
            size=INPUT_IMG_SIZE,
            mean=(127.5,),
            swapRB=False,
            crop=False,
        )
        self.net.setInput(blob)
        raw_output = self.net.forward()

        exp_vals = np.exp(raw_output - np.max(raw_output))
        probs = exp_vals / np.sum(exp_vals)
        prob_alert, prob_drowsy = float(probs[0, 0]), float(probs[0, 1])
        return ("Drowsy", prob_drowsy) if prob_drowsy >= 0.5 else ("Alert", prob_alert)


def benchmark_inference(
    pytorch_model_path: str = "models/best_model.pth",
    onnx_path: str = "models/drowsiness_cnn.onnx",
    num_runs: int = 200,
):
    """Benchmarks CPU latency and throughput for PyTorch vs. OpenCV DNN (ONNX)."""
    print("\n" + "=" * 65)
    print(f"    INFERENCE SPEED & FPS LATENCY BENCHMARK ({num_runs} RUNS)    ")
    print("=" * 65)

    device = torch.device("cpu")
    pt_model = DrowsinessCNN(num_classes=2).to(device)
    ckpt = torch.load(pytorch_model_path, map_location=device)
    pt_model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    pt_model.eval()

    dummy_tensor = torch.randn(1, 1, INPUT_IMG_SIZE[0], INPUT_IMG_SIZE[1])
    for _ in range(10):
        with torch.no_grad():
            _ = pt_model(dummy_tensor)

    pt_times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = pt_model(dummy_tensor)
        pt_times.append((time.perf_counter() - t0) * 1000.0)

    dnn_predictor = OpenCVDNNPredictor(onnx_path=onnx_path)
    dummy_img = np.zeros(INPUT_IMG_SIZE, dtype=np.uint8)
    for _ in range(10):
        _ = dnn_predictor.predict(dummy_img)

    dnn_times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = dnn_predictor.predict(dummy_img)
        dnn_times.append((time.perf_counter() - t0) * 1000.0)

    def stats(arr):
        return {
            "mean": float(np.mean(arr)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "fps": float(1000.0 / np.mean(arr)),
        }

    pt_s = stats(pt_times)
    dnn_s = stats(dnn_times)

    print("PyTorch CPU Runtime:")
    print(f"  - Mean Latency: {pt_s['mean']:.2f} ms | P50: {pt_s['p50']:.2f} ms | P95: {pt_s['p95']:.2f} ms")
    print(f"  - Throughput:   {pt_s['fps']:.1f} FPS\n")
    print("OpenCV DNN (ONNX) Runtime:")
    print(f"  - Mean Latency: {dnn_s['mean']:.2f} ms | P50: {dnn_s['p50']:.2f} ms | P95: {dnn_s['p95']:.2f} ms")
    print(f"  - Throughput:   {dnn_s['fps']:.1f} FPS")
    print("=" * 65)


if __name__ == "__main__":
    print("Running Advanced Module (ONNX Export + CPU Benchmark)...")
    export_to_onnx()
    benchmark_inference()
