"""
utils/losses.py
---------------
Triplet Loss with hard-negative mining.

Concept:
  Given an anchor embedding (a), a positive embedding (p, same cow),
  and a negative embedding (n, different cow), the triplet loss pushes:

      distance(a, p) + margin  <  distance(a, n)

  i.e., the same-cow pair should be closer than any different-cow pair
  by at least `margin`.

Hard negative mining:
  Instead of random (anchor, positive, negative) triples, we pick:
    - Hardest positive: the same-cow image that is FARTHEST from the anchor
    - Hardest negative: the different-cow image that is CLOSEST to the anchor
  This forces the model to learn from the most difficult cases.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):
    """
    Batch-hard triplet loss (Hermans et al., 2017).

    For every anchor in the batch:
      - Hardest positive  = same-label sample with MAX distance to anchor
      - Hardest negative  = different-label sample with MIN distance to anchor
    """

    def __init__(self, margin: float = 0.3):
        """
        Args:
            margin: Minimum required gap between positive and negative distances.
                    Larger margin = stricter separation requirement.
        """
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: (N, D) — L2-normalised feature vectors
            labels:     (N,)   — integer cow IDs

        Returns:
            Scalar loss value
        """
        # L2-normalise so distances are in [0, 2]
        embeddings = F.normalize(embeddings, p=2, dim=1)

        # Pairwise squared Euclidean distance matrix  (N x N)
        dist_matrix = self._pairwise_distance(embeddings)

        # --- Build masks ---
        labels = labels.unsqueeze(1)                        # (N, 1)
        pos_mask = (labels == labels.T).float()             # 1 where same ID
        neg_mask = (labels != labels.T).float()             # 1 where different ID

        # Remove self-comparisons from positive mask
        eye = torch.eye(pos_mask.size(0), device=embeddings.device)
        pos_mask = pos_mask - eye

        # --- Hard positive: max distance among same-ID pairs ---
        hardest_pos_dist = (dist_matrix * pos_mask).max(dim=1).values

        # --- Hard negative: min distance among different-ID pairs ---
        # Set same-ID distances to a large value so they are never selected
        large_val = dist_matrix.max().item() + 1.0
        neg_dist = dist_matrix + large_val * (1 - neg_mask)
        hardest_neg_dist = neg_dist.min(dim=1).values

        # --- Triplet loss ---
        loss = F.relu(hardest_pos_dist - hardest_neg_dist + self.margin)
        return loss.mean()

    @staticmethod
    def _pairwise_distance(x: torch.Tensor) -> torch.Tensor:
        """Compute N×N pairwise squared Euclidean distance matrix."""
        dot = torch.mm(x, x.T)
        sq  = dot.diag().unsqueeze(1)
        dist = sq + sq.T - 2 * dot
        return dist.clamp(min=0).sqrt()
