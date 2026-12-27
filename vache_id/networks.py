from pathlib import Path

import timm
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models, transforms

IMAGE_SIZE = 224
TRAIN_SIZE = 252
EMBED_DIM = 512
DROPOUT = 0.1
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BACKBONES = {
    "dinov2": {
        "label": "DINOv2 ViT-S/14",
        "summary": "Features self-supervised qui captent les motifs fins de la robe. Le meilleur point de départ.",
        "download_mb": 88,
    },
    "dinov3": {
        "label": "DINOv3 ViT-S/16",
        "summary": "ViT compact distillé sur 1,69 milliard d'images du Web. À comparer à DINOv2 sur votre troupeau.",
        "download_mb": 86,
    },
    "resnet": {
        "label": "ResNet-50",
        "summary": "Réseau convolutif rapide, pré-entraîné sur ImageNet.",
        "download_mb": 98,
    },
    "vit": {
        "label": "ViT-B/16",
        "summary": "Transformer plus grand, pré-entraîné sur ImageNet-21k. Le plus lent sur CPU.",
        "download_mb": 330,
    },
}
TIMM_MODELS = {
    "dinov2": "vit_small_patch14_dinov2.lvd142m",
    "dinov3": "vit_small_patch16_dinov3.lvd1689m",
    "vit": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
}
# timm averages DINOv3 patch tokens by default; the [CLS] token separates coat patterns better.
TIMM_POOLING = {"dinov3": "token"}


class ReIDNet(nn.Module):
    def __init__(self, backbone: str, embed_dim: int = EMBED_DIM, dropout: float = DROPOUT,
                 pretrained: bool = True):
        super().__init__()
        if backbone == "resnet":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            self.encoder = models.resnet50(weights=weights)
            self.encoder.fc = nn.Identity()
            features = 2048
        elif backbone in TIMM_MODELS:
            pooling = {"global_pool": TIMM_POOLING[backbone]} if backbone in TIMM_POOLING else {}
            self.encoder = timm.create_model(
                TIMM_MODELS[backbone], pretrained=pretrained, num_classes=0, img_size=IMAGE_SIZE, **pooling
            )
            features = self.encoder.num_features
        else:
            raise ValueError(f"Backbone inconnu : '{backbone}'.")
        self.norm = nn.LayerNorm(features)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(features, embed_dim)
        # An orthogonal head preserves the backbone's similarity structure before any fine-tuning.
        nn.init.orthogonal_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def trainable_modules(self, scope: str) -> list[nn.Module]:
        head = [self.norm, self.head]
        if scope == "head":
            return head
        if scope == "full":
            return [self.encoder, *head]
        if isinstance(self.encoder, models.ResNet):
            return [self.encoder.layer4, *head]
        return [*self.encoder.blocks[-2:], self.encoder.norm, *head]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.dropout(self.norm(self.encoder(images)))), dim=1)


def save_checkpoint(net: ReIDNet, path: Path, *, backbone: str, embed_dim: int, dropout: float) -> None:
    temporary = path.with_suffix(".partial")
    torch.save({
        "format": 1,
        "backbone": backbone,
        "embed_dim": embed_dim,
        "dropout": dropout,
        "image_size": IMAGE_SIZE,
        "state_dict": {key: value.detach().cpu() for key, value in net.state_dict().items()},
    }, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path) -> tuple[ReIDNet, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != 1 or payload.get("backbone") not in BACKBONES:
        raise ValueError(f"'{path.name}' n'est pas un fichier de modèle Vache ID.")
    meta = {key: payload[key] for key in ("backbone", "embed_dim", "dropout")}
    net = ReIDNet(**meta, pretrained=False)
    net.load_state_dict(payload["state_dict"])
    return net.eval(), meta


def eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform() -> transforms.Compose:
    # Flips are left out on purpose: a mirrored coat pattern is a pattern the cow does not have.
    return transforms.Compose([
        transforms.Resize((TRAIN_SIZE, TRAIN_SIZE)),
        transforms.RandomCrop(IMAGE_SIZE),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.12)),
    ])
