"""
Fine-tunes the DeepfakeDetector on the multi-domain dataset (StyleGAN + Video FaceSwaps).
Uses discriminative learning rates and CosineAnnealing to adapt to face-swap artifacts
without catastrophic forgetting of generative AI artifacts.
"""
import sys
import os
import json
from pathlib import Path

# Add project root
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

from src.classification.model import DeepfakeDetector
from src.classification.dataset import DeepfakeDataset

BATCH_SIZE = 32
NUM_EPOCHS = 4
IMAGE_SIZE = 224
DATA_DIR = ROOT / "data" / "multidomain_dataset"
CHECKPOINT_IN = ROOT / "models" / "classifier_best.pt"
CHECKPOINT_OUT = ROOT / "models" / "classifier_v2.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def get_dataloaders():
    train_dataset = DeepfakeDataset(root_dir=str(DATA_DIR), split="train", image_size=IMAGE_SIZE)
    val_dataset = DeepfakeDataset(root_dir=str(DATA_DIR), split="val", image_size=IMAGE_SIZE)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=(DEVICE == "cuda"),
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=(DEVICE == "cuda")
    )
    return train_loader, val_loader

def train_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training")
    for rgb, fft, labels in pbar:
        rgb = rgb.to(device)
        fft = fft.to(device)
        labels = labels.to(device).float().unsqueeze(1)

        optimizer.zero_grad()
        logits = model(rgb, fft)
        loss = criterion(logits, labels)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * rgb.size(0)
        preds = (torch.sigmoid(logits) >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{100.0 * correct / total:.2f}%"})

    scheduler.step()
    return total_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_probs = []
    all_labels = []

    pbar = tqdm(loader, desc="Validating")
    for rgb, fft, labels in pbar:
        rgb = rgb.to(device)
        fft = fft.to(device)
        labels = labels.to(device).float().unsqueeze(1)

        logits = model(rgb, fft)
        loss = criterion(logits, labels)

        total_loss += loss.item() * rgb.size(0)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
        preds = (probs >= 0.5).astype(float)

        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy().flatten())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.5

    return {
        "val_loss": total_loss / len(loader.dataset),
        "val_acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc_roc": auc
    }

def main():
    print(f"=== Starting Multi-Domain Fine-Tuning on {DEVICE.upper()} ===")
    train_loader, val_loader = get_dataloaders()
    print(f"Train samples: {len(train_loader.dataset)} | Val samples: {len(val_loader.dataset)}")

    model = DeepfakeDetector()
    if CHECKPOINT_IN.exists():
        print(f"Loading pretrained base checkpoint from {CHECKPOINT_IN}...")
        state = torch.load(CHECKPOINT_IN, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state)
    else:
        print("Warning: No base checkpoint found, initializing from scratch.")

    model.to(DEVICE)

    # Discriminative learning rates:
    # Lower lr for pretrained EfficientNet backbone, higher for head and FFT CNN
    params = [
        {"params": model.rgb_branch.parameters(), "lr": 2e-5},
        {"params": model.fft_branch.parameters(), "lr": 1e-4},
        {"params": model.fusion.parameters(), "lr": 1e-4},
    ]

    optimizer = torch.optim.AdamW(params, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=5e-6)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auc = 0.0
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n--- Epoch {epoch}/{NUM_EPOCHS} ---")
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scheduler, DEVICE)
        val_metrics = evaluate(model, val_loader, criterion, DEVICE)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
        print(f"Val Loss: {val_metrics['val_loss']:.4f} | Val Acc: {val_metrics['val_acc']*100:.2f}% | "
              f"Val AUC: {val_metrics['auc_roc']:.4f} | F1: {val_metrics['f1']:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            **val_metrics
        })

        if val_metrics["auc_roc"] > best_val_auc:
            best_val_auc = val_metrics["auc_roc"]
            torch.save(model.state_dict(), str(CHECKPOINT_OUT))
            print(f"-> Saved new best model to {CHECKPOINT_OUT} (AUC: {best_val_auc:.4f})")

    # Save training history
    with open(ROOT / "reports" / "v2_training_history.json", "w") as f:
        json.dump(history, f, indent=4)

    print(f"\n=== Fine-Tuning Complete! Best Val AUC: {best_val_auc:.4f} ===")

if __name__ == "__main__":
    main()
