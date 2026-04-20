"""
models/vit_reid.py
------------------
Vision Transformer (ViT-B/16) backbone for Cow Re-Identification.

Architecture overview:
  1. ViT-B/16 pretrained on ImageNet-21k → 768-dim [CLS] token
  2. Layer Normalisation                  → stabilises the representation
  3. Dropout                              → regularisation
  4. Linear projection                    → `embed_dim`-dim embedding

What is a Vision Transformer?
  - The image is divided into fixed-size patches (16×16 pixels each)
  - Each patch is treated as a "token" (like a word in NLP)
  - A Transformer encoder processes all patches jointly via self-attention
  - The special [CLS] token aggregates global information about the whole image
  - This global representation is used as the cow's identity embedding

Difference from ResNet:
  - ViT captures long-range relationships between patches (e.g., head + body)
  - ResNet builds features hierarchically from local to global
  - ViT usually needs more data to outperform ResNet; compare both in your report!
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


class ViTReID(nn.Module):
    """
    ViT-B/16 backbone with an embedding head.

    Args:
        embed_dim:  Dimension of the output embedding vector.
        dropout:    Dropout probability before the final linear layer.
        pretrained: Use ImageNet-21k pretrained weights (strongly recommended).
    """

    def __init__(self, embed_dim: int = 512, dropout: float = 0.3,
                 pretrained: bool = True):
        super().__init__()

        if not TIMM_AVAILABLE:
            raise ImportError(
                "The 'timm' library is required for ViT. "
                "Install it with: pip install timm"
            )

        # ---- Load pretrained ViT-B/16 from timm ----
        # num_classes=0 removes the classification head and returns the [CLS] token (768-dim)
        self.backbone = timm.create_model(
            "vit_base_patch16_224",
            pretrained=pretrained,
            num_classes=0          # Return raw [CLS] embedding
        )
        vit_dim = self.backbone.num_features  # 768 for ViT-B

        # ---- Embedding head ----
        self.norm = nn.LayerNorm(vit_dim)
        self.drop = nn.Dropout(p=dropout)
        self.fc   = nn.Linear(vit_dim, embed_dim)

        nn.init.kaiming_normal_(self.fc.weight, mode="fan_out")
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 224, 224) input image batch

        Returns:
            embeddings: (B, embed_dim) L2-normalised feature vectors
        """
        # ViT forward → [CLS] token representation
        feats = self.backbone(x)          # (B, 768)

        # Head
        feats = self.norm(feats)
        feats = self.drop(feats)
        embeddings = self.fc(feats)       # (B, embed_dim)

        # L2 normalise
        embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings


def build_vit_model(embed_dim: int = 512, dropout: float = 0.3) -> ViTReID:
    """Convenience constructor used by train.py and evaluate.py."""
    return ViTReID(embed_dim=embed_dim, dropout=dropout, pretrained=True)
