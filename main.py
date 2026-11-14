"""
main.py - Main Entry Point for Driver Drowsiness Detection System.

This top-level script provides a clean command-line interface (CLI) to execute
any stage of the machine learning pipeline:

Usage Examples:
  # 1. Full training pipeline (dataset prep + CNN training):
  python main.py --mode train --epochs 12 --batch-size 32

  # 2. Evaluate trained model on unseen test set:
  python main.py --mode evaluate

  # 3. Real-time webcam drowsiness detection:
  python main.py --mode webcam --alarm-threshold 15

  # 4. Simulation test (runs 10 frames without needing a webcam):
  python main.py --mode simulation

  # 5. Advanced features (ONNX export, OpenCV DNN, Grad-CAM, Latency benchmark):
  python main.py --mode advanced

  # 6. Complete end-to-end execution:
  python main.py --mode all

Author: Driver Drowsiness Detection System
"""

import argparse
import os
import sys

# Ensure current directory is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import process_and_split_dataset
from src.train import run_training
from src.evaluate import evaluate_model
from src.inference import DrowsinessDetector
from src.advanced import export_to_onnx, visualize_gradcam, benchmark_inference


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Driver Drowsiness Detection System (PyTorch + OpenCV)",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["prep-data", "train", "evaluate", "webcam", "simulation", "advanced", "all"],
        help="Pipeline phase to execute (default: all)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=12,
        help="Number of training epochs (default: 12)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size for DataLoader (default: 32)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate for Adam optimizer (default: 0.001)"
    )
    parser.add_argument(
        "--alarm-threshold",
        type=int,
        default=15,
        help="Consecutive drowsy frames required to trigger alarm (default: 15 frames)"
    )
    parser.add_argument(
        "--video-source",
        default=0,
        help="Webcam device index (0) or path to input video file (default: 0)"
    )
    return parser.parse_args()


def main():
    args = parse_arguments()

    print("\n" + "=" * 70)
    print("      DRIVER DROWSINESS DETECTION SYSTEM - EXECUTION RUNNER       ")
    print("=" * 70)
    print(f"Target Mode: {args.mode.upper()}")

    # 1. Dataset Preparation
    if args.mode in ["prep-data", "all"]:
        print("\n>>> Phase 1: Preparing and Splitting Dataset...")
        process_and_split_dataset()

    # 2. Model Training
    if args.mode in ["train", "all"]:
        print(f"\n>>> Phase 2: Training DrowsinessCNN ({args.epochs} epochs)...")
        run_training(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)

    # 3. Model Evaluation
    if args.mode in ["evaluate", "all"]:
        print("\n>>> Phase 3: Evaluating Trained Model on Test Set...")
        evaluate_model()

    # 4. Advanced Features
    if args.mode in ["advanced", "all"]:
        print("\n>>> Phase 4: Executing Advanced Modules (ONNX, Grad-CAM, Benchmarks)...")
        export_to_onnx()
        visualize_gradcam()
        benchmark_inference()

    # 5. Webcam or Simulation Inference
    if args.mode == "webcam":
        print("\n>>> Phase 5: Launching Real-Time Webcam Detection...")
        detector = DrowsinessDetector(alarm_threshold=args.alarm_threshold)
        detector.run_webcam(video_source=args.video_source)

    elif args.mode in ["simulation", "all"]:
        print("\n>>> Phase 5: Executing Inference Engine Verification (Simulation)...")
        detector = DrowsinessDetector(alarm_threshold=args.alarm_threshold)
        detector._run_simulation()

    print("\n" + "=" * 70)
    print("Execution completed successfully!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
