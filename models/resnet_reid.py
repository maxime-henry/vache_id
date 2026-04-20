"""
models/resnet_reid.py
---------------------
ResNet-50 backbone for Cow Re-Identification.

Architecture overview:
  1. ResNet-50 pretrained on ImageNet  → 2048-dim feature map
  2. Global Average Pooling            → 2048-dim vector
  3. Batch Normalisation               → stabilises training
  4. Linear projection                 → `embed_dim`-dim embedding

The final embedding is L2-normalised before computing Triplet Loss,
so distances are well-defined in [0, 2].

Why ResNet?
  - Proven strong baseline for Re-ID tasks
  - Faster to train than ViT (fewer parameters, no attention maps)
  - Good choice to start with before trying more complex models
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ResNetReID(nn.Module):
    """
    ResNet-50 backbone with an embedding head.

    Args:
        embed_dim:  Dimension of the output embedding vector.
        dropout:    Dropout probability before the final linear layer.
        pretrained: Use ImageNet pretrained weights (strongly recommended).
    """

    def __init__(self, embed_dim: int = 512, dropout: float = 0.3,
                 pretrained: bool = True):
        super().__init__()

        # ---- Load pretrained ResNet-50 ----
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)

        # Remove the original classification head (fc layer)
        # After this, forward pass gives (B, 2048, H, W) feature maps
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-2])

        # ---- Embedding head ----
        self.pool = nn.AdaptiveAvgPool2d(1)      # (B, 2048, 1, 1) → (B, 2048)
        self.bn   = nn.BatchNorm1d(2048)          # normalise features
        self.drop = nn.Dropout(p=dropout)
        self.fc   = nn.Linear(2048, embed_dim)   # project to embed_dim

        # Initialise the projection layer
        nn.init.kaiming_normal_(self.fc.weight, mode="fan_out")
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) input image batch

        Returns:
            embeddings: (B, embed_dim) L2-normalised feature vectors
        """
        # Extract spatial features
        feats = self.feature_extractor(x)        # (B, 2048, H/32, W/32)

        # Pool → flat vector
        feats = self.pool(feats)                  # (B, 2048, 1, 1)
        feats = feats.flatten(1)                  # (B, 2048)

        # BN → Dropout → Linear projection
        feats = self.bn(feats)
        feats = self.drop(feats)
        embeddings = self.fc(feats)               # (B, embed_dim)

        # L2 normalise so cosine similarity = dot product
        embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings


def build_resnet_model(embed_dim: int = 512, dropout: float = 0.3) -> ResNetReID:
    """Convenience constructor used by train.py and evaluate.py."""
    return ResNetReID(embed_dim=embed_dim, dropout=dropout, pretrained=True)
