"""
utils/dataset.py
----------------
Dataset class and data loading utilities for Cow Re-ID.

The expected folder layout (after running scripts/prepare_dataset.py) is:

    data/processed/
        train/
            cow_001/  img_001.jpg  img_002.jpg ...
            cow_002/  ...
        query/
            cow_001/  img_001.jpg
            cow_003/  img_001.jpg
        gallery/
            cow_001/  img_002.jpg  img_003.jpg
            cow_003/  img_002.jpg
"""

import os
from pathlib import Path
from typing import Tuple, List, Optional

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from utils.transforms import get_transforms


# ---------------------------------------------------------------------------
# Core Dataset
# ---------------------------------------------------------------------------

class CowReIDDataset(Dataset):
    """
    Loads images from a folder structure: <root>/<cow_id>/<image_file>

    Returns (image_tensor, label_int, image_path) for each sample.
    """

    def __init__(self, root: str, transform=None):
        """
        Args:
            root:       Path to split folder (e.g. 'data/processed/train')
            transform:  torchvision transform to apply to each image
        """
        self.root = Path(root)
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []
        self.class_to_idx: dict = {}

        self._load_samples()

    def _load_samples(self):
        """Walk the directory tree and collect (path, label) pairs."""
        classes = sorted(
            d.name for d in self.root.iterdir() if d.is_dir()
        )
        if len(classes) == 0:
            raise RuntimeError(
                f"No sub-directories found in '{self.root}'. "
                "Make sure you ran scripts/prepare_dataset.py first."
            )

        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

        for cls in classes:
            label = self.class_to_idx[cls]
            cls_dir = self.root / cls
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    self.samples.append((img_path, label))

        print(
            f"[Dataset] Loaded '{self.root.name}': "
            f"{len(classes)} identities, {len(self.samples)} images"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label, str(img_path)

    @property
    def num_classes(self) -> int:
        return len(self.class_to_idx)


# ---------------------------------------------------------------------------
# Triplet Dataset  (used during training)
# ---------------------------------------------------------------------------

class TripletCowDataset(Dataset):
    """
    Wraps CowReIDDataset and returns (anchor, positive, negative) triplets.

    For each anchor image, a random positive (same ID, different image)
    and a random negative (different ID) are sampled on-the-fly.
    """

    def __init__(self, root: str, transform=None):
        self.base = CowReIDDataset(root, transform=transform)

        # Build a mapping  label -> [list of indices]
        from collections import defaultdict
        self.label_to_indices = defaultdict(list)
        for idx, (_, label) in enumerate(self.base.samples):
            self.label_to_indices[label].append(idx)

        # Keep only identities with ≥ 2 images (needed for positive pairs)
        self.valid_labels = [
            lbl for lbl, idxs in self.label_to_indices.items() if len(idxs) >= 2
        ]
        if len(self.valid_labels) == 0:
            raise RuntimeError(
                "All identities have fewer than 2 images. "
                "Re-ID requires at least 2 images per cow for triplet training."
            )

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        import random

        anchor_img, anchor_label, _ = self.base[idx]

        # ---- Positive: same label, different index ----
        pos_indices = [i for i in self.label_to_indices[anchor_label] if i != idx]
        if not pos_indices:
            # Fallback: allow same index (edge case with exactly 2 images)
            pos_indices = self.label_to_indices[anchor_label]
        pos_idx = random.choice(pos_indices)
        pos_img, _, _ = self.base[pos_idx]

        # ---- Negative: different label ----
        neg_label = random.choice(
            [lbl for lbl in self.valid_labels if lbl != anchor_label]
        )
        neg_idx = random.choice(self.label_to_indices[neg_label])
        neg_img, _, _ = self.base[neg_idx]

        return anchor_img, pos_img, neg_img, anchor_label

    @property
    def num_classes(self) -> int:
        return self.base.num_classes


# ---------------------------------------------------------------------------
# DataLoader helpers
# ---------------------------------------------------------------------------

def get_train_loader(data_dir: str, batch_size: int, image_size: int,
                     num_workers: int = 4) -> DataLoader:
    transform = get_transforms("train", image_size)
    dataset = TripletCowDataset(
        root=os.path.join(data_dir, "train"),
        transform=transform
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,       # Avoid incomplete batches with triplet loss
    )


def get_eval_loaders(data_dir: str, batch_size: int, image_size: int,
                     num_workers: int = 4):
    """Returns (query_loader, gallery_loader)."""
    transform = get_transforms("eval", image_size)

    query_ds = CowReIDDataset(
        root=os.path.join(data_dir, "query"),
        transform=transform
    )
    gallery_ds = CowReIDDataset(
        root=os.path.join(data_dir, "gallery"),
        transform=transform
    )

    query_loader = DataLoader(
        query_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    gallery_loader = DataLoader(
        gallery_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    return query_loader, gallery_loader
