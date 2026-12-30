"""
main.py - Main CLI Entry Point for the Driver Drowsiness Detection System.

Usage Examples:
  # 1. Download Driver Drowsiness Dataset (DDD):
  python main.py --mode download-data

  # 2. Preprocess & split dataset by clip group into train/val/test (80x80 grayscale):
  python main.py --mode prep-data

  # 3. Train PyTorch CNN model:
  python main.py --mode train --epochs 12 --batch-size 64 --lr 0.001

  # 4. Evaluate trained PyTorch model on held-out test set:
  python main.py --mode evaluate

  # 5. Real-time webcam detection (OpenCV + MediaPipe + PyTorch):
  python main.py --mode webcam --alarm-threshold 15

  # 6. Record annotated demo video:
  python main.py --mode webcam --save-video outputs/demo.avi

  # 7. Launch optional FastAPI web dashboard:
  python main.py --mode web

  # 8. Run headless verification simulation (no camera required):
  python main.py --mode simulation
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.download_dataset import download_and_extract_ddd, import_local_ddd
from src.dataset import process_and_split_dataset
from src.train import run_training
from src.evaluate import evaluate_model
from src.inference import DrowsinessDetector
from web_app import run_web_server


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Driver Drowsiness Detection System (PyTorch + OpenCV + MediaPipe)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="webcam",
        choices=["download-data", "prep-data", "train", "evaluate", "webcam", "web", "simulation", "all"],
        help="Pipeline phase to execute (default: webcam)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Optional local Kaggle DDD folder path (containing 'Drowsy' and 'Non Drowsy') for download-data",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional cap on images per class during prep-data for faster CPU experimentation",
    )
    parser.add_argument("--epochs", type=int, default=12, help="Training epochs (default: 12)")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size (default: 64)")
    parser.add_argument("--lr", type=float, default=0.001, help="Adam learning rate (default: 0.001)")
    parser.add_argument(
        "--alarm-threshold",
        type=int,
        default=15,
        help="Consecutive drowsy frames before triggering alarm (default: 15)",
    )
    parser.add_argument(
        "--ear-threshold",
        type=float,
        default=0.21,
        help="Eye Aspect Ratio threshold below which eyes count as closed (default: 0.21)",
    )
    parser.add_argument(
        "--cnn-threshold",
        type=float,
        default=0.85,
        help="CNN drowsy probability threshold for drowsiness cue (default: 0.85)",
    )
    parser.add_argument(
        "--video-source",
        default=0,
        help="Webcam device index (0) or path to input video file (default: 0)",
    )
    parser.add_argument(
        "--save-video",
        type=str,
        default=None,
        help="Optional path to save annotated webcam output (e.g. outputs/demo.avi)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for the FastAPI web dashboard in --mode web (default: 8000)",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()

    print("\n" + "=" * 70)
    print("      DRIVER DROWSINESS DETECTION SYSTEM - EXECUTION RUNNER       ")
    print("=" * 70)
    print(f"Target Mode: {args.mode.upper()}")

    if args.mode == "download-data":
        if args.source:
            import_local_ddd(args.source)
        else:
            download_and_extract_ddd()

    if args.mode in ["prep-data", "all"]:
        print("\n>>> Phase 1: Preparing and Splitting Dataset...")
        process_and_split_dataset(max_per_class=args.max_per_class)

    if args.mode in ["train", "all"]:
        print(f"\n>>> Phase 2: Training DrowsinessCNN ({args.epochs} epochs)...")
        run_training(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)

    if args.mode in ["evaluate", "all"]:
        print("\n>>> Phase 3: Evaluating Trained Model on Test Set...")
        evaluate_model()

    if args.mode == "webcam":
        print("\n>>> Phase 4: Launching Real-Time Webcam Detection (PyTorch)...")
        detector = DrowsinessDetector(
            alarm_threshold=args.alarm_threshold,
            ear_threshold=args.ear_threshold,
            cnn_threshold=args.cnn_threshold,
        )
        try:
            detector.run_webcam(video_source=args.video_source, save_video=args.save_video)
        finally:
            detector.close()

    elif args.mode == "web":
        print("\n>>> Phase 4: Launching FastAPI Web Dashboard...")
        run_web_server(
            port=args.port,
            video_source=args.video_source,
            alarm_threshold=args.alarm_threshold,
        )

    elif args.mode in ["simulation", "all"]:
        print("\n>>> Phase 4: Running Headless Verification Simulation...")
        detector = DrowsinessDetector(
            alarm_threshold=args.alarm_threshold,
            ear_threshold=args.ear_threshold,
            cnn_threshold=args.cnn_threshold,
        )
        try:
            detector._run_simulation()
        finally:
            detector.close()

    print("\n" + "=" * 70)
    print("Execution completed successfully!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
