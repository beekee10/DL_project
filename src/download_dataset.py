"""
download_dataset.py - Download & Extract the Driver Drowsiness Dataset (DDD).

This script downloads the public Driver Drowsiness Dataset (DDD) — 41,793 real
driver face images across two classes (Alert / Non-Drowsy and Drowsy) — and
extracts them into `dataset/raw/alert/` and `dataset/raw/drowsy/`.

It supports:
1. Automatic download from Hugging Face (`akahana/Driver-Drowsiness-Dataset`,
   a public Parquet mirror of the Kaggle DDD dataset — no API key required).
2. Importing an already-downloaded local Kaggle DDD folder via `--source`.

Author: Driver Drowsiness Detection System
"""

import argparse
import os
import shutil
import ssl
import urllib.request
from typing import Optional

import pyarrow.parquet as pq
from tqdm import tqdm


HF_BASE_URL = "https://huggingface.co/datasets/akahana/Driver-Drowsiness-Dataset/resolve/main/data"
PARQUET_FILES = [
    "train-00000-of-00005.parquet",
    "train-00001-of-00005.parquet",
    "train-00002-of-00005.parquet",
    "train-00003-of-00005.parquet",
    "train-00004-of-00005.parquet",
    "test-00000-of-00002.parquet",
    "test-00001-of-00002.parquet",
]


def _download_file(url: str, dest_path: str):
    """Downloads a single file with a progress bar, skipping if already complete."""
    ctx = ssl._create_unverified_context()
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    with opener.open(req, timeout=120) as resp:
        total_size = int(resp.headers.get("content-length", 0))
        if os.path.exists(dest_path) and total_size > 0 and os.path.getsize(dest_path) == total_size:
            print(f"[SKIP] Already downloaded: {os.path.basename(dest_path)}")
            return

        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        tmp_path = dest_path + ".part"
        with open(tmp_path, "wb") as f, tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=os.path.basename(dest_path),
            ncols=80,
        ) as pbar:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                pbar.update(len(chunk))

        os.replace(tmp_path, dest_path)


def import_local_ddd(source_dir: str, raw_dir: str = "dataset/raw"):
    """
    Copies images from a manually downloaded Kaggle DDD directory containing
    'Drowsy' and 'Non Drowsy' folders into `dataset/raw/{alert,drowsy}`.
    """
    drowsy_src = os.path.join(source_dir, "Drowsy")
    alert_src = os.path.join(source_dir, "Non Drowsy")
    if not os.path.isdir(drowsy_src) or not os.path.isdir(alert_src):
        raise FileNotFoundError(
            f"Expected 'Drowsy' and 'Non Drowsy' subfolders inside '{source_dir}'."
        )

    if os.path.exists(raw_dir):
        shutil.rmtree(raw_dir)
    os.makedirs(os.path.join(raw_dir, "alert"), exist_ok=True)
    os.makedirs(os.path.join(raw_dir, "drowsy"), exist_ok=True)

    for cls_dst, src_folder in [("alert", alert_src), ("drowsy", drowsy_src)]:
        files = [f for f in os.listdir(src_folder) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        for fname in tqdm(files, desc=f"Importing {cls_dst}", ncols=80):
            shutil.copy2(os.path.join(src_folder, fname), os.path.join(raw_dir, cls_dst, fname))

    print(f"[INFO] Imported Kaggle DDD into '{raw_dir}'.")


def download_and_extract_ddd(
    raw_dir: str = "dataset/raw",
    cache_dir: str = "dataset/cache",
    keep_cache: bool = False,
):
    """
    Downloads all Parquet shards of the DDD dataset and extracts PNG face images
    into `dataset/raw/alert` and `dataset/raw/drowsy`.

    In `akahana/Driver-Drowsiness-Dataset`:
      - label 0 -> Drowsy
      - label 1 -> Non Drowsy (Alert)
    """
    os.makedirs(cache_dir, exist_ok=True)
    if os.path.exists(raw_dir):
        shutil.rmtree(raw_dir)
    os.makedirs(os.path.join(raw_dir, "alert"), exist_ok=True)
    os.makedirs(os.path.join(raw_dir, "drowsy"), exist_ok=True)

    print("=" * 65)
    print("Downloading Driver Drowsiness Dataset (DDD - 41,793 face images)")
    print("=" * 65)

    for fname in PARQUET_FILES:
        url = f"{HF_BASE_URL}/{fname}"
        dest = os.path.join(cache_dir, fname)
        _download_file(url, dest)

    print("\n[INFO] Extracting face images from Parquet shards...")
    counts = {"alert": 0, "drowsy": 0}
    seen_names = set()

    for fname in PARQUET_FILES:
        shard_path = os.path.join(cache_dir, fname)
        table = pq.read_table(shard_path)
        records = table.to_pydict()
        images = records["image"]
        labels = records["label"]

        for idx, (img_dict, lbl) in enumerate(
            tqdm(zip(images, labels), total=len(labels), desc=f"Extracting {fname}", ncols=80)
        ):
            cls_name = "alert" if lbl == 1 else "drowsy"
            orig_name = os.path.basename(img_dict.get("path") or f"{cls_name}_{counts[cls_name]:05d}.png")
            # Ensure unique filename if duplicate names appear across shards
            out_name = orig_name
            if out_name in seen_names:
                stem, ext = os.path.splitext(orig_name)
                out_name = f"{stem}_{counts[cls_name]}{ext}"
            seen_names.add(out_name)

            out_path = os.path.join(raw_dir, cls_name, out_name)
            with open(out_path, "wb") as f:
                f.write(img_dict["bytes"])
            counts[cls_name] += 1

    if not keep_cache and os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
        print(f"[INFO] Cleaned temporary parquet cache '{cache_dir}'.")

    print("\n[INFO] DDD extraction complete!")
    print(f"  - Alert  (Non Drowsy): {counts['alert']:,} images -> {os.path.join(raw_dir, 'alert')}")
    print(f"  - Drowsy             : {counts['drowsy']:,} images -> {os.path.join(raw_dir, 'drowsy')}")
    print(f"  - Total              : {counts['alert'] + counts['drowsy']:,} images")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download or import the Driver Drowsiness Dataset (DDD).")
    parser.add_argument("--source", type=str, default=None, help="Optional path to locally downloaded Kaggle DDD folder.")
    parser.add_argument("--raw-dir", type=str, default="dataset/raw", help="Destination directory for raw images.")
    parser.add_argument("--keep-cache", action="store_true", help="Keep downloaded .parquet cache files.")
    args = parser.parse_args()

    if args.source:
        import_local_ddd(args.source, raw_dir=args.raw_dir)
    else:
        download_and_extract_ddd(raw_dir=args.raw_dir, keep_cache=args.keep_cache)
