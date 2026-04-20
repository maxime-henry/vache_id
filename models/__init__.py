from models.resnet_reid import ResNetReID, build_resnet_model
from models.vit_reid   import ViTReID,   build_vit_model


def build_model(backbone: str, embed_dim: int = 512, dropout: float = 0.3):
    """
    Factory function — returns the correct model for a given backbone name.

    Args:
        backbone:  'resnet' or 'vit'
        embed_dim: Embedding vector size
        dropout:   Dropout probability

    Returns:
        nn.Module
    """
    backbone = backbone.lower()
    if backbone == "resnet":
        return build_resnet_model(embed_dim=embed_dim, dropout=dropout)
    elif backbone == "vit":
        return build_vit_model(embed_dim=embed_dim, dropout=dropout)
    else:
        raise ValueError(
            f"Unknown backbone '{backbone}'. Choose 'resnet' or 'vit'."
        )
