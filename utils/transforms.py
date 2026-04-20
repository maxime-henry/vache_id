"""
utils/transforms.py
-------------------
Image augmentation pipelines for training and evaluation.

Why augmentation matters in Re-ID:
  - Cows are photographed from different angles, distances, and lighting
  - Augmentation artificially increases diversity and prevents overfitting
  - At evaluation we only normalise — no random changes that would alter embeddings
"""

from torchvision import transforms


# ImageNet mean/std — used because our backbones are pretrained on ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_transforms(mode: str, image_size: int = 224):
    """
    Args:
        mode:       'train' or 'eval'
        image_size: Target (H, W) — single int for square crop
    Returns:
        torchvision.transforms.Compose object
    """
    if mode == "train":
        return transforms.Compose([
            # Resize slightly larger, then random-crop to image_size
            transforms.Resize((int(image_size * 1.125), int(image_size * 1.125))),
            transforms.RandomCrop(image_size),

            # Simulate different camera positions
            transforms.RandomHorizontalFlip(p=0.5),

            # Simulate lighting / colour variation in the barn
            transforms.ColorJitter(
                brightness=0.3,
                contrast=0.3,
                saturation=0.3,
                hue=0.05
            ),

            # Simulate partial occlusion (another cow in front, fence, etc.)
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),

            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    else:  # eval / test
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
