"""
utils/metrics.py
----------------
Evaluation metrics for Re-ID:

  CMC (Cumulative Matching Characteristic):
    For each query cow, rank all gallery images by embedding similarity.
    Rank-k accuracy = fraction of queries where the correct cow appears
    within the top-k ranked results.

  mAP (mean Average Precision):
    For each query, compute the area under the Precision-Recall curve
    across all correct matches in the gallery. Average over all queries.
    mAP penalises models that rank correct matches low.
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple, Dict


def extract_embeddings(model, loader, device) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run all images through the model and collect embeddings + labels.

    Args:
        model:   The Re-ID model (returns embeddings)
        loader:  DataLoader for query or gallery set
        device:  torch device

    Returns:
        embeddings: (N, D) numpy array
        labels:     (N,)  numpy array of integer cow IDs
    """
    model.eval()
    all_embeds = []
    all_labels = []

    with torch.no_grad():
        for images, labels, _ in loader:
            images = images.to(device)
            embeds = model(images)
            embeds = F.normalize(embeds, p=2, dim=1)   # L2 normalise
            all_embeds.append(embeds.cpu())
            all_labels.append(labels)

    embeddings = torch.cat(all_embeds, dim=0).numpy()
    labels     = torch.cat(all_labels, dim=0).numpy()
    return embeddings, labels


def compute_distance_matrix(query_emb: np.ndarray,
                             gallery_emb: np.ndarray) -> np.ndarray:
    """
    Compute pairwise Euclidean distance between query and gallery embeddings.

    Returns:
        dist_matrix: (num_query, num_gallery) array
    """
    # Using squared L2: ||q - g||^2 = ||q||^2 + ||g||^2 - 2 q·g
    q_sq   = (query_emb   ** 2).sum(axis=1, keepdims=True)   # (Q, 1)
    g_sq   = (gallery_emb ** 2).sum(axis=1, keepdims=True).T # (1, G)
    qg_dot = query_emb @ gallery_emb.T                        # (Q, G)
    dist   = np.sqrt(np.clip(q_sq + g_sq - 2 * qg_dot, 0, None))
    return dist


def compute_cmc_map(query_emb:     np.ndarray,
                    query_labels:  np.ndarray,
                    gallery_emb:   np.ndarray,
                    gallery_labels: np.ndarray,
                    max_rank: int = 20) -> Dict:
    """
    Compute CMC curve and mAP.

    Args:
        query_emb:      (Q, D) query embeddings
        query_labels:   (Q,)   query cow IDs
        gallery_emb:    (G, D) gallery embeddings
        gallery_labels: (G,)   gallery cow IDs
        max_rank:       Compute CMC up to this rank

    Returns:
        dict with keys:
          'cmc'    : np.ndarray of shape (max_rank,) — cumulative match rates
          'mAP'    : float — mean average precision
          'rank1'  : float — Rank-1 accuracy
          'rank5'  : float — Rank-5 accuracy
    """
    num_query   = len(query_labels)
    dist_matrix = compute_distance_matrix(query_emb, gallery_emb)

    # Sort gallery by increasing distance for each query
    ranked_indices = np.argsort(dist_matrix, axis=1)   # (Q, G)

    cmc_scores = np.zeros(max_rank)
    average_precisions = []

    for q_idx in range(num_query):
        q_label = query_labels[q_idx]
        ranked_labels = gallery_labels[ranked_indices[q_idx]]  # sorted labels

        # Boolean array: True where gallery label matches query label
        matches = (ranked_labels == q_label)

        # Skip query if it has no match in gallery (shouldn't happen normally)
        if not matches.any():
            continue

        # --- CMC ---
        # First correct match at rank k contributes 1 to all CMC[k:]
        first_match = np.where(matches)[0][0]   # index of first correct hit
        if first_match < max_rank:
            cmc_scores[first_match:] += 1

        # --- Average Precision ---
        # AP = sum_k (Precision@k * relevance@k) / num_relevant
        num_relevant = matches.sum()
        cumulative_correct = np.cumsum(matches)
        precision_at_k = cumulative_correct / (np.arange(len(matches)) + 1)
        ap = (precision_at_k * matches).sum() / num_relevant
        average_precisions.append(ap)

    # Normalise CMC by number of valid queries
    n_valid = len(average_precisions)
    if n_valid == 0:
        raise RuntimeError("No valid query-gallery matches found.")

    cmc_curve = cmc_scores / n_valid
    mAP       = float(np.mean(average_precisions))

    return {
        "cmc":   cmc_curve,
        "mAP":   mAP,
        "rank1": float(cmc_curve[0]),
        "rank5": float(cmc_curve[4]) if max_rank >= 5 else None,
    }


def print_metrics(metrics: Dict, backbone_name: str = ""):
    """Pretty-print evaluation results."""
    tag = f"[{backbone_name}] " if backbone_name else ""
    print("=" * 45)
    print(f"  {tag}Evaluation Results")
    print("=" * 45)
    print(f"  Rank-1  accuracy : {metrics['rank1'] * 100:.2f}%")
    if metrics.get("rank5") is not None:
        print(f"  Rank-5  accuracy : {metrics['rank5'] * 100:.2f}%")
    print(f"  mAP              : {metrics['mAP']   * 100:.2f}%")
    print("=" * 45)
