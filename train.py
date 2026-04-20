"""
train.py
--------
Training entry point for Cow Re-Identification.

Usage:
    python train.py --backbone resnet --config configs/default.yaml
    python train.py --backbone vit    --config configs/default.yaml

What this script does:
  1. Load config and parse arguments
  2. Build the model (ResNet or ViT)
  3. Set up triplet data loaders
  4. Train with Triplet Loss + hard-negative mining
  5. Evaluate on query/gallery after each epoch
  6. Save the best model (highest Rank-1) to results/
"""

import os
import argparse
import yaml
import time

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from tqdm import tqdm

from models import build_model
from utils import (
    TripletLoss,
    get_train_loader,
    get_eval_loaders,
    extract_embeddings,
    compute_cmc_map,
    print_metrics,
)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train Cow Re-ID model")
    parser.add_argument("--backbone", type=str, default="resnet",
                        choices=["resnet", "vit"],
                        help="Model backbone: 'resnet' or 'vit'")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of epochs from config")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override batch size from config")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override learning rate from config")
    parser.add_argument("--embed_dim", type=int, default=None,
                        help="Override embedding dimension from config")
    parser.add_argument("--margin", type=float, default=None,
                        help="Override triplet loss margin from config")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Load config
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device, log_interval=10):
    model.train()
    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(loader, desc="  Training", leave=False)
    for batch_idx, (anchors, positives, negatives, labels) in enumerate(pbar):
        anchors   = anchors.to(device)
        positives = positives.to(device)
        negatives = negatives.to(device)
        labels    = labels.to(device)

        optimizer.zero_grad()

        # Forward pass — encode all three images
        anc_emb = model(anchors)
        pos_emb = model(positives)
        neg_emb = model(negatives)

        # Concatenate for batch-hard mining
        # Shape: (3B, embed_dim)  Labels: (3B,)
        all_embs   = torch.cat([anc_emb, pos_emb, neg_emb], dim=0)
        all_labels = torch.cat([labels,  labels,  labels + 1000], dim=0)
        # Note: neg labels are shifted so they don't overlap with anchor/pos

        # Simpler approach: compute triplet loss directly from the three embeddings
        # Distance between anchor and positive
        dist_ap = (anc_emb - pos_emb).pow(2).sum(1).sqrt()
        # Distance between anchor and negative
        dist_an = (anc_emb - neg_emb).pow(2).sum(1).sqrt()

        # Triplet loss: max(dist_ap - dist_an + margin, 0)
        loss = torch.relu(dist_ap - dist_an + criterion.margin).mean()

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if (batch_idx + 1) % log_interval == 0:
            pbar.set_postfix({"loss": f"{total_loss / num_batches:.4f}"})

    return total_loss / max(num_batches, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    config = load_config(args.config)

    # Apply CLI overrides on top of config
    epochs     = args.epochs     or config["training"]["epochs"]
    batch_size = args.batch_size or config["training"]["batch_size"]
    lr         = args.lr         or config["training"]["learning_rate"]
    embed_dim  = args.embed_dim  or config["model"]["embed_dim"]
    margin     = args.margin     or config["loss"]["margin"]
    dropout    = config["model"]["dropout"]
    image_size = config["data"]["image_size"]
    data_dir   = config["data"]["processed_dir"]
    results_dir = config["output"]["results_dir"]
    log_interval = config["output"]["log_interval"]

    os.makedirs(results_dir, exist_ok=True)

    # ---- Device ----
    device = (
        torch.device("cuda")  if torch.cuda.is_available()  else
        torch.device("mps")   if torch.backends.mps.is_available() else
        torch.device("cpu")
    )
    print(f"\n{'='*55}")
    print(f"  Cow Re-ID Training")
    print(f"  Backbone  : {args.backbone.upper()}")
    print(f"  Device    : {device}")
    print(f"  Epochs    : {epochs}   Batch: {batch_size}   LR: {lr}")
    print(f"  Embed dim : {embed_dim}   Margin: {margin}")
    print(f"{'='*55}\n")

    # ---- Data ----
    print("[1/4] Loading data...")
    train_loader = get_train_loader(
        data_dir, batch_size=batch_size, image_size=image_size
    )
    query_loader, gallery_loader = get_eval_loaders(
        data_dir, batch_size=batch_size, image_size=image_size
    )

    # ---- Model ----
    print(f"[2/4] Building {args.backbone.upper()} model...")
    model = build_model(args.backbone, embed_dim=embed_dim, dropout=dropout)
    model = model.to(device)

    # ---- Loss & Optimiser ----
    criterion = TripletLoss(margin=margin)
    optimizer = optim.Adam(model.parameters(), lr=lr,
                           weight_decay=config["training"]["weight_decay"])

    if config["training"]["scheduler"] == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        scheduler = StepLR(optimizer,
                           step_size=config["training"]["step_size"],
                           gamma=config["training"]["gamma"])

    # ---- Training loop ----
    print("[3/4] Training...\n")
    best_rank1 = 0.0
    best_checkpoint = os.path.join(results_dir, f"best_model_{args.backbone}.pth")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, log_interval
        )
        scheduler.step()

        # ---- Evaluate every 5 epochs ----
        if epoch % 5 == 0 or epoch == epochs:
            q_emb, q_lbl = extract_embeddings(model, query_loader,   device)
            g_emb, g_lbl = extract_embeddings(model, gallery_loader, device)
            metrics = compute_cmc_map(q_emb, q_lbl, g_emb, g_lbl)

            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Loss: {train_loss:.4f} | "
                f"Rank-1: {metrics['rank1']*100:.1f}% | "
                f"mAP: {metrics['mAP']*100:.1f}% | "
                f"LR: {scheduler.get_last_lr()[0]:.6f} | "
                f"Time: {elapsed:.1f}s"
            )

            # Save best model
            if metrics["rank1"] >= best_rank1:
                best_rank1 = metrics["rank1"]
                torch.save({
                    "epoch":      epoch,
                    "backbone":   args.backbone,
                    "embed_dim":  embed_dim,
                    "state_dict": model.state_dict(),
                    "rank1":      best_rank1,
                    "mAP":        metrics["mAP"],
                }, best_checkpoint)
                print(f"  ✓ New best model saved (Rank-1: {best_rank1*100:.1f}%)")
        else:
            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Loss: {train_loss:.4f} | "
                f"LR: {scheduler.get_last_lr()[0]:.6f} | "
                f"Time: {elapsed:.1f}s"
            )

    print(f"\n[4/4] Training complete!")
    print(f"  Best Rank-1 : {best_rank1 * 100:.2f}%")
    print(f"  Checkpoint  : {best_checkpoint}")


if __name__ == "__main__":
    main()
