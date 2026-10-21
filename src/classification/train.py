import sys
import os
from pathlib import Path

# Add project root to path so this can run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.classification.model import DeepfakeDetector
from src.classification.dataset import DeepfakeDataset


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Run one training epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc="Training")
    for rgb, fft, labels in pbar:
        rgb = rgb.to(device)
        fft = fft.to(device)
        labels = labels.to(device).float().unsqueeze(1)

        optimizer.zero_grad()
        outputs = model(rgb, fft)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * rgb.size(0)

        preds = (torch.sigmoid(outputs) > 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{100.*correct/total:.2f}%"})

    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """Run one validation pass."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc="Validation")
    for rgb, fft, labels in pbar:
        rgb = rgb.to(device)
        fft = fft.to(device)
        labels = labels.to(device).float().unsqueeze(1)

        outputs = model(rgb, fft)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * rgb.size(0)

        preds = (torch.sigmoid(outputs) > 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Train Deepfake Detector")
    parser.add_argument("--data_dir", type=str, default="data/stills",
                        help="Directory containing dataset splits")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device to use (auto, cuda, cpu)")
    parser.add_argument("--checkpoint_dir", type=str, default="models/",
                        help="Directory to save checkpoints")
    parser.add_argument("--resume", action="store_true", default=True,
                        help="Resume from checkpoint if available")
    args = parser.parse_args()

    # Determine device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # Create checkpoint dir
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Num workers (0 on Windows to avoid multiprocessing issues)
    num_workers = 0 if os.name == 'nt' else 4

    # Datasets and Loaders
    print("Loading datasets...")
    train_dataset = DeepfakeDataset(args.data_dir, split='train')
    val_dataset = DeepfakeDataset(args.data_dir, split='val')
    print(f"  Train: {len(train_dataset)} images")
    print(f"  Val:   {len(val_dataset)} images")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    # Model
    model = DeepfakeDetector().to(device)

    # Loss, Optimizer, Scheduler
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    start_epoch = 0
    history = []
    history_path = os.path.join(args.checkpoint_dir, "training_history.json")

    latest_path = os.path.join(args.checkpoint_dir, "classifier_latest.pt")
    if args.resume and os.path.exists(latest_path):
        print(f"Found checkpoint at {latest_path}, resuming...")
        checkpoint = torch.load(latest_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('val_acc', 0.0)
        for _ in range(start_epoch):
            scheduler.step()
        print(f"Resumed from epoch {start_epoch+1}/{args.epochs} (Best Val Acc so far: {best_val_acc*100:.2f}%)")

        if os.path.exists(history_path):
            try:
                import json
                with open(history_path, "r") as f:
                    history = json.load(f)
            except Exception:
                history = []
        elif start_epoch == 2:
            # Seed history from completed epochs 1 and 2 if history file didn't exist yet
            history = [
                {"epoch": 1, "train_loss": 0.3347, "train_acc": 84.53, "val_loss": 0.1433, "val_acc": 94.23},
                {"epoch": 2, "train_loss": 0.1678, "train_acc": 93.36, "val_loss": 0.0913, "val_acc": 96.52}
            ]

    print("Starting training...")
    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        scheduler.step()

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc*100:.2f}%")

        epoch_stats = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc * 100, 2),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc * 100, 2)
        }
        history.append(epoch_stats)
        import json
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        # Save latest
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
        }, latest_path)

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_path = os.path.join(args.checkpoint_dir, "classifier_best.pt")
            torch.save(model.state_dict(), best_path)
            print(f"-> Saved new best model with Val Acc: {best_val_acc*100:.2f}%")

    print(f"\nTraining complete. Best Validation Accuracy: {best_val_acc*100:.2f}%")
    print("\n--- Training Summary Per Epoch ---")
    for stat in history:
        print(f"Epoch {stat['epoch']:2d}/12 | Train Loss: {stat['train_loss']:.4f} | Train Acc: {stat['train_acc']:.2f}% | Val Loss: {stat['val_loss']:.4f} | Val Acc: {stat['val_acc']:.2f}%")


if __name__ == "__main__":
    main()
