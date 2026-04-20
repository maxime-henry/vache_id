"""
scripts/prepare_dataset.py
--------------------------
Organises raw cow images into train / query / gallery splits.

Expected input structure:
    data/raw/
        cow_001/  img_001.jpg  img_002.jpg ...
        cow_002/  ...

Output structure:
    data/processed/
        train/
            cow_001/  (images used for training the model)
        query/
            cow_003/  (one image per cow used as the "search" image)
        gallery/
            cow_003/  (remaining images, the "database" to search in)

Split logic:
    - Cows are shuffled randomly and split by identity:
        - 60% of cows → training set  (identity split)
        - 20% of cows → query + gallery (never seen during training)
    - Within the query/gallery cows:
        - 1 image per cow goes to query
        - All remaining images go to gallery

Usage:
    python scripts/prepare_dataset.py --data_dir data/raw --output_dir data/processed
"""

import os
import shutil
import argparse
import random
from pathlib import Path
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare cow Re-ID dataset splits")
    parser.add_argument("--data_dir",   type=str, default="data/raw",
                        help="Root folder with one sub-folder per cow ID")
    parser.add_argument("--output_dir", type=str, default="data/processed",
                        help="Where to write train/query/gallery splits")
    parser.add_argument("--train_ratio", type=float, default=0.6,
                        help="Fraction of cow identities for training (default 0.6)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    return parser.parse_args()


def collect_identities(data_dir: Path):
    """Return dict: cow_id → list of image paths."""
    identities = defaultdict(list)
    for cow_dir in sorted(data_dir.iterdir()):
        if not cow_dir.is_dir():
            continue
        images = [
            p for p in sorted(cow_dir.iterdir())
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
        if len(images) >= 2:
            identities[cow_dir.name] = images
        else:
            print(f"  [SKIP] {cow_dir.name} has < 2 images — excluded")
    return identities


def copy_images(image_paths, destination: Path):
    """Copy a list of image paths into destination folder."""
    destination.mkdir(parents=True, exist_ok=True)
    for src in image_paths:
        shutil.copy2(src, destination / src.name)


def main():
    args = parse_args()
    random.seed(args.seed)

    data_dir   = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    if not data_dir.exists():
        print(f"[ERROR] Data directory not found: {data_dir}")
        print("  Create data/raw/ and add one sub-folder per cow with images inside.")
        return

    # ---- Collect identities ----
    print(f"\nScanning '{data_dir}' ...")
    identities = collect_identities(data_dir)
    cow_ids = list(identities.keys())

    if len(cow_ids) < 5:
        print(f"[WARNING] Only {len(cow_ids)} valid identities found. "
              "Collect more data for reliable results.")

    random.shuffle(cow_ids)

    # ---- Identity-level split ----
    n_total = len(cow_ids)
    n_train = max(1, int(n_total * args.train_ratio))
    n_eval  = n_total - n_train

    train_ids = cow_ids[:n_train]
    eval_ids  = cow_ids[n_train:]

    print(f"\nTotal identities : {n_total}")
    print(f"  → Train        : {len(train_ids)} cows")
    print(f"  → Query/Gallery: {len(eval_ids)} cows\n")

    # ---- Copy train images ----
    total_train_images = 0
    for cow_id in train_ids:
        images = identities[cow_id]
        dst = output_dir / "train" / cow_id
        copy_images(images, dst)
        total_train_images += len(images)

    # ---- Copy query / gallery images ----
    total_query   = 0
    total_gallery = 0
    for cow_id in eval_ids:
        images = identities[cow_id]
        random.shuffle(images)

        # 1 image → query, rest → gallery
        query_img   = images[:1]
        gallery_imgs = images[1:]

        copy_images(query_img,    output_dir / "query"   / cow_id)
        copy_images(gallery_imgs, output_dir / "gallery" / cow_id)

        total_query   += len(query_img)
        total_gallery += len(gallery_imgs)

    # ---- Summary ----
    print("=" * 45)
    print("  Dataset preparation complete!")
    print("=" * 45)
    print(f"  Train   : {len(train_ids):3d} cows, {total_train_images:4d} images")
    print(f"  Query   : {len(eval_ids):3d} cows, {total_query:4d} images")
    print(f"  Gallery : {len(eval_ids):3d} cows, {total_gallery:4d} images")
    print(f"\n  Output saved to: {output_dir}")
    print("\nNext steps:")
    print("  python train.py    --backbone resnet --config configs/default.yaml")
    print("  python train.py    --backbone vit    --config configs/default.yaml")
    print("  python evaluate.py --compare")


if __name__ == "__main__":
    main()
