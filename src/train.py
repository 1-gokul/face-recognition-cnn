"""
Training pipeline with iterative testing and quality checks at each stage.
Results are documented and inconsistencies flagged for review.
"""

import os
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.model   import build_model
from src.dataset import build_dataloaders


# ── Quality Checks ────────────────────────────────────────────────────────────

def sanity_check_batch(batch: Tuple, num_classes: int) -> bool:
    """Stage-gate: validate a batch before it enters the model."""
    imgs, labels = batch
    assert imgs.ndim   == 4,           "Images must be 4-D tensors (B,C,H,W)"
    assert imgs.shape[1] == 3,         "Expected 3-channel (RGB) images"
    assert labels.max() < num_classes, f"Label {labels.max()} ≥ num_classes {num_classes}"
    assert not torch.isnan(imgs).any(), "NaN detected in input batch!"
    return True


def check_model_outputs(logits: torch.Tensor, labels: torch.Tensor) -> bool:
    """Flag and log anomalous model outputs."""
    if torch.isnan(logits).any():
        print("[WARNING] NaN in model outputs — check learning rate / BN layers")
        return False
    if torch.isinf(logits).any():
        print("[WARNING] Inf in model outputs — gradient explosion suspected")
        return False
    return True


# ── Training Loop ─────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    num_classes: int,
    epoch: int,
) -> Dict:
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    anomalies = []

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [Train]", leave=False)
    for step, batch in enumerate(pbar):
        # ── Stage gate: batch quality check ──────────────────────────────────
        try:
            sanity_check_batch(batch, num_classes)
        except AssertionError as e:
            anomalies.append({"step": step, "issue": str(e)})
            continue

        imgs, labels = batch
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(imgs)

        # ── Stage gate: output quality check ─────────────────────────────────
        if not check_model_outputs(logits, labels):
            anomalies.append({"step": step, "issue": "bad model output"})
            continue

        loss = criterion(logits, labels)
        loss.backward()

        # Gradient clipping — prevents explosion
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        preds = logits.argmax(dim=1)
        running_loss += loss.item() * imgs.size(0)
        correct      += (preds == labels).sum().item()
        total        += imgs.size(0)

        pbar.set_postfix(loss=f"{loss.item():.4f}",
                         acc=f"{100*correct/total:.1f}%")

    if anomalies:
        print(f"  [⚠] {len(anomalies)} anomalies detected — see results/anomalies.json")

    return {
        "loss":     running_loss / total,
        "accuracy": correct / total,
        "anomalies": anomalies,
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
) -> Dict:
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [Val  ]", leave=False)
    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)
        logits       = model(imgs)
        loss         = criterion(logits, labels)

        preds         = logits.argmax(dim=1)
        running_loss += loss.item() * imgs.size(0)
        correct      += (preds == labels).sum().item()
        total        += imgs.size(0)

        pbar.set_postfix(loss=f"{loss.item():.4f}",
                         acc=f"{100*correct/total:.1f}%")

    return {
        "loss":     running_loss / total,
        "accuracy": correct / total,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[✓] Using device: {device}")

    # Build data
    train_loader, val_loader, num_classes = build_dataloaders(
        args.data_dir, args.batch_size
    )
    print(f"[✓] Classes: {num_classes} | "
          f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # Build model
    model     = build_model(num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir  = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    history     = []
    best_acc    = 0.0
    all_anomalies = []

    for epoch in range(1, args.epochs + 1):
        t0         = time.time()
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, num_classes, epoch)
        val_metrics   = validate(model, val_loader, criterion, device, epoch)
        scheduler.step()

        elapsed = time.time() - t0
        record  = {
            "epoch":      epoch,
            "train_loss": round(train_metrics["loss"], 4),
            "train_acc":  round(train_metrics["accuracy"] * 100, 2),
            "val_loss":   round(val_metrics["loss"], 4),
            "val_acc":    round(val_metrics["accuracy"] * 100, 2),
            "lr":         round(scheduler.get_last_lr()[0], 7),
            "time_s":     round(elapsed, 1),
        }
        history.append(record)
        all_anomalies.extend(train_metrics.get("anomalies", []))

        print(f"Epoch {epoch:03d} | "
              f"Train Loss: {record['train_loss']:.4f}, Acc: {record['train_acc']:.2f}% | "
              f"Val Loss: {record['val_loss']:.4f}, Acc: {record['val_acc']:.2f}% | "
              f"LR: {record['lr']:.2e} | {elapsed:.1f}s")

        # Save best model
        if val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            torch.save(model.state_dict(), models_dir / "best_model.pth")
            print(f"  [✓] New best model saved ({best_acc*100:.2f}%)")

        # Document results after every epoch
        with open(results_dir / "training_log.json", "w") as f:
            json.dump({"history": history, "best_val_acc": best_acc * 100}, f, indent=2)
        with open(results_dir / "anomalies.json", "w") as f:
            json.dump(all_anomalies, f, indent=2)

    print(f"\n[✓] Training complete. Best Val Accuracy: {best_acc*100:.2f}%")
    torch.save(model.state_dict(), models_dir / "final_model.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Face Recognition CNN")
    parser.add_argument("--data_dir",    default="data/processed",  type=str)
    parser.add_argument("--results_dir", default="results",          type=str)
    parser.add_argument("--models_dir",  default="models",           type=str)
    parser.add_argument("--epochs",      default=50,                 type=int)
    parser.add_argument("--batch_size",  default=32,                 type=int)
    parser.add_argument("--lr",          default=1e-3,               type=float)
    args = parser.parse_args()
    train(args)
