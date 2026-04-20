"""
evaluate.py
-----------
Evaluation entry point for Cow Re-Identification.

Usage:
    python evaluate.py --backbone resnet --checkpoint results/best_model_resnet.pth
    python evaluate.py --backbone vit    --checkpoint results/best_model_vit.pth

    # Compare both models side by side:
    python evaluate.py --compare

What this script does:
  1. Load a trained model checkpoint
  2. Extract embeddings for query and gallery images
  3. Rank gallery images for each query by embedding distance
  4. Compute Rank-1, Rank-5, and mAP
  5. Plot the CMC curve and save to results/
"""

import os
import argparse

import torch
import matplotlib.pyplot as plt
import numpy as np

from models import build_model
from utils import (
    get_eval_loaders,
    extract_embeddings,
    compute_cmc_map,
    print_metrics,
)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Cow Re-ID model")
    parser.add_argument("--backbone", type=str, default="resnet",
                        choices=["resnet", "vit"])
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to .pth checkpoint file. "
                             "Defaults to results/best_model_<backbone>.pth")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--compare", action="store_true",
                        help="Compare both ResNet and ViT on one CMC plot")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Load checkpoint helper
# ---------------------------------------------------------------------------

def load_checkpoint(backbone: str, checkpoint_path: str, device):
    """Load model from a checkpoint file."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    embed_dim = ckpt.get("embed_dim", 512)

    model = build_model(backbone, embed_dim=embed_dim)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()

    print(f"  Loaded {backbone.upper()} checkpoint from '{checkpoint_path}'")
    print(f"  (Epoch {ckpt.get('epoch', '?')}, "
          f"Rank-1: {ckpt.get('rank1', 0)*100:.1f}%, "
          f"mAP: {ckpt.get('mAP', 0)*100:.1f}%)")
    return model


# ---------------------------------------------------------------------------
# Plot CMC curve
# ---------------------------------------------------------------------------

def plot_cmc(cmc_dict: dict, save_path: str):
    """
    Plot one or more CMC curves on the same axes.

    Args:
        cmc_dict:  {label: np.ndarray} mapping backbone name to CMC array
        save_path: Where to save the plot
    """
    plt.figure(figsize=(8, 6))
    colors = ["steelblue", "tomato", "seagreen", "goldenrod"]

    for (label, cmc_curve), color in zip(cmc_dict.items(), colors):
        ranks = np.arange(1, len(cmc_curve) + 1)
        plt.plot(ranks, cmc_curve * 100, marker="o", markersize=4,
                 linewidth=2, label=label, color=color)

    plt.xlabel("Rank", fontsize=13)
    plt.ylabel("Matching Rate (%)", fontsize=13)
    plt.title("CMC Curve — Cow Re-Identification", fontsize=14, fontweight="bold")
    plt.xticks(np.arange(1, len(cmc_curve) + 1, step=2))
    plt.ylim(0, 105)
    plt.legend(fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  CMC curve saved to '{save_path}'")


# ---------------------------------------------------------------------------
# Evaluate a single model
# ---------------------------------------------------------------------------

def evaluate_model(backbone, checkpoint_path, data_dir, batch_size,
                   image_size, device):
    model = load_checkpoint(backbone, checkpoint_path, device)

    query_loader, gallery_loader = get_eval_loaders(
        data_dir, batch_size=batch_size, image_size=image_size
    )

    print("  Extracting embeddings...")
    q_emb, q_lbl = extract_embeddings(model, query_loader,   device)
    g_emb, g_lbl = extract_embeddings(model, gallery_loader, device)

    metrics = compute_cmc_map(q_emb, q_lbl, g_emb, g_lbl, max_rank=20)
    print_metrics(metrics, backbone_name=backbone.upper())
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)

    device = (
        torch.device("cuda") if torch.cuda.is_available() else
        torch.device("mps")  if torch.backends.mps.is_available() else
        torch.device("cpu")
    )
    print(f"\nDevice: {device}\n")

    cmc_to_plot = {}

    if args.compare:
        # ------------------------------------------------------------------
        # Side-by-side comparison of ResNet and ViT
        # ------------------------------------------------------------------
        for backbone in ["resnet", "vit"]:
            ckpt = os.path.join(args.results_dir, f"best_model_{backbone}.pth")
            if not os.path.exists(ckpt):
                print(f"  [SKIP] No checkpoint found for {backbone}: {ckpt}")
                continue

            print(f"\n--- Evaluating {backbone.upper()} ---")
            metrics = evaluate_model(
                backbone, ckpt,
                args.data_dir, args.batch_size, args.image_size, device
            )
            cmc_to_plot[backbone.upper()] = metrics["cmc"]

        # Summary table
        print("\n" + "=" * 55)
        print("  Backbone Comparison Summary")
        print("=" * 55)

    else:
        # ------------------------------------------------------------------
        # Single model evaluation
        # ------------------------------------------------------------------
        ckpt = args.checkpoint or os.path.join(
            args.results_dir, f"best_model_{args.backbone}.pth"
        )
        if not os.path.exists(ckpt):
            print(f"[ERROR] Checkpoint not found: {ckpt}")
            print("  Make sure you have trained the model first with train.py")
            return

        metrics = evaluate_model(
            args.backbone, ckpt,
            args.data_dir, args.batch_size, args.image_size, device
        )
        cmc_to_plot[args.backbone.upper()] = metrics["cmc"]

    # ------------------------------------------------------------------
    # Plot CMC
    # ------------------------------------------------------------------
    if cmc_to_plot:
        plot_path = os.path.join(args.results_dir, "cmc_curve.png")
        plot_cmc(cmc_to_plot, save_path=plot_path)


if __name__ == "__main__":
    main()
