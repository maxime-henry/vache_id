"""
scripts/visualize_results.py
-----------------------------
Visualise the ranked retrieval results for a few query cows.

For each selected query image, this script shows:
  - The query cow image on the left
  - The top-5 ranked gallery images, with green/red borders
    indicating correct / incorrect matches

Usage:
    python scripts/visualize_results.py \
        --backbone resnet \
        --checkpoint results/best_model_resnet.pth \
        --num_queries 5
"""

import os
import argparse
import random

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

from models import build_model
from utils import get_eval_loaders, extract_embeddings
from utils.transforms import get_transforms
from utils.metrics import compute_distance_matrix


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone",    type=str, default="resnet")
    parser.add_argument("--checkpoint",  type=str, default=None)
    parser.add_argument("--data_dir",    type=str, default="data/processed")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--image_size",  type=int, default=224)
    parser.add_argument("--batch_size",  type=int, default=32)
    parser.add_argument("--num_queries", type=int, default=5,
                        help="Number of query cows to visualise")
    parser.add_argument("--top_k",       type=int, default=5,
                        help="Number of top gallery matches to show per query")
    return parser.parse_args()


def load_pil(path: str, size: int):
    """Load and resize an image for display."""
    return Image.open(path).convert("RGB").resize((size, size))


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)

    device = (
        torch.device("cuda") if torch.cuda.is_available() else
        torch.device("mps")  if torch.backends.mps.is_available() else
        torch.device("cpu")
    )

    # ---- Load checkpoint ----
    ckpt_path = args.checkpoint or os.path.join(
        args.results_dir, f"best_model_{args.backbone}.pth"
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(args.backbone, embed_dim=ckpt.get("embed_dim", 512))
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()
    print(f"Loaded checkpoint: {ckpt_path}")

    # ---- Load data ----
    query_loader, gallery_loader = get_eval_loaders(
        args.data_dir, batch_size=args.batch_size, image_size=args.image_size
    )

    # Extract embeddings
    q_emb, q_lbl = extract_embeddings(model, query_loader,   device)
    g_emb, g_lbl = extract_embeddings(model, gallery_loader, device)

    # Get image paths
    from utils.dataset import CowReIDDataset
    transform = get_transforms("eval", args.image_size)
    query_ds   = CowReIDDataset(f"{args.data_dir}/query",   transform=transform)
    gallery_ds = CowReIDDataset(f"{args.data_dir}/gallery", transform=transform)

    q_paths = [str(p) for p, _ in query_ds.samples]
    g_paths = [str(p) for p, _ in gallery_ds.samples]

    # ---- Compute distances and rank ----
    dist_matrix = compute_distance_matrix(q_emb, g_emb)  # (Q, G)
    ranked_idxs = np.argsort(dist_matrix, axis=1)

    # Pick random queries
    n_queries = min(args.num_queries, len(q_paths))
    chosen_q  = random.sample(range(len(q_paths)), n_queries)

    # ---- Plot ----
    display_size = 128
    fig, axes = plt.subplots(
        n_queries, args.top_k + 1,
        figsize=((args.top_k + 1) * 2.2, n_queries * 2.5)
    )
    if n_queries == 1:
        axes = [axes]   # ensure 2D indexing

    for row, q_idx in enumerate(chosen_q):
        # Query image
        q_img = load_pil(q_paths[q_idx], display_size)
        ax_q  = axes[row][0]
        ax_q.imshow(q_img)
        ax_q.set_title("Query", fontsize=9, fontweight="bold")
        ax_q.axis("off")
        # Blue border for query
        for spine in ax_q.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("royalblue")
            spine.set_linewidth(4)

        # Top-K gallery images
        for rank, g_idx in enumerate(ranked_idxs[q_idx][:args.top_k]):
            g_img    = load_pil(g_paths[g_idx], display_size)
            is_match = (g_lbl[g_idx] == q_lbl[q_idx])
            border   = "green" if is_match else "red"

            ax_g = axes[row][rank + 1]
            ax_g.imshow(g_img)
            ax_g.set_title(f"Rank {rank+1}", fontsize=8)
            ax_g.axis("off")
            for spine in ax_g.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(border)
                spine.set_linewidth(3)

    correct_patch = mpatches.Patch(color="green", label="Correct match")
    wrong_patch   = mpatches.Patch(color="red",   label="Wrong match")
    query_patch   = mpatches.Patch(color="royalblue", label="Query")
    fig.legend(handles=[query_patch, correct_patch, wrong_patch],
               loc="lower center", ncol=3, fontsize=10, frameon=True)

    plt.suptitle(
        f"Top-{args.top_k} Retrieval Results — {args.backbone.upper()} backbone",
        fontsize=13, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    save_path = os.path.join(args.results_dir, f"ranked_results_{args.backbone}.png")
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"Visualisation saved to: {save_path}")


if __name__ == "__main__":
    main()
