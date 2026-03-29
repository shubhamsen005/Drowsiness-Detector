"""
prepare_dataset.py
------------------
Converts a folder-based eye dataset into YOLO label format.

Expected INPUT folder structure (what Kaggle datasets usually look like):
    raw_dataset/
        open/
            img1.jpg  img2.jpg ...
        closed/
            img1.jpg  img2.jpg ...

OUTPUT structure (YOLO format, created automatically):
    data/
        images/train/  images/val/  images/test/
        labels/train/  labels/val/  labels/test/

Usage:
    python prepare_dataset.py --src raw_dataset --split 0.8 0.1 0.1
"""

import os
import shutil
import argparse
import random
from pathlib import Path

CLASS_MAP = {"closed": 0, "open": 1}   # match dataset.yaml


def make_yolo_label(class_id: int) -> str:
    """
    For classification datasets the bounding box covers the whole image.
    YOLO format: <class> <cx> <cy> <w> <h>  (all normalised 0-1)
    """
    return f"{class_id} 0.5 0.5 1.0 1.0\n"


def prepare(src: str, splits: list[float]):
    src = Path(src)
    dst = Path("data")

    random.seed(42)

    train_r, val_r, test_r = splits
    assert abs(sum(splits) - 1.0) < 1e-6, "Splits must sum to 1.0"

    for class_name, class_id in CLASS_MAP.items():
        class_dir = src / class_name
        if not class_dir.exists():
            print(f"[WARN] Folder not found: {class_dir}  — skipping")
            continue

        images = [
            f for f in class_dir.iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]
        random.shuffle(images)

        n = len(images)
        n_train = int(n * train_r)
        n_val   = int(n * val_r)

        split_map = (
            [(img, "train") for img in images[:n_train]] +
            [(img, "val")   for img in images[n_train:n_train + n_val]] +
            [(img, "test")  for img in images[n_train + n_val:]]
        )

        for img_path, split in split_map:
            # ── copy image ──────────────────────────────────────────────
            img_dst = dst / "images" / split / img_path.name
            img_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_path, img_dst)

            # ── write label ─────────────────────────────────────────────
            lbl_dst = dst / "labels" / split / (img_path.stem + ".txt")
            lbl_dst.parent.mkdir(parents=True, exist_ok=True)
            lbl_dst.write_text(make_yolo_label(class_id))

        print(f"[OK] {class_name}: {n} images → train={n_train}  val={n_val}  test={n - n_train - n_val}")

    print("\nDataset prepared successfully → ./data/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src",   default="raw_dataset",
                        help="Path to raw dataset folder (with open/ and closed/ sub-folders)")
    parser.add_argument("--split", nargs=3, type=float, default=[0.8, 0.1, 0.1],
                        metavar=("TRAIN", "VAL", "TEST"),
                        help="Train / val / test split ratios (must sum to 1)")
    args = parser.parse_args()
    prepare(args.src, args.split)
