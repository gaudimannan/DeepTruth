import sys
import os
import random
import json
import argparse
import time
from pathlib import Path
from PIL import Image
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.classification.dataset import DeepfakeDataset
from src.classification.model import DeepfakeDetector, compute_fft_magnitude


# ---------------------------------------------------------------------------
# Models for Ablation
# ---------------------------------------------------------------------------

class RGBOnlyDetector(nn.Module):
    """Ablation model: RGB branch (EfficientNet-B0) only, no FFT."""
    def __init__(self):
        super().__init__()
        effnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.rgb_branch = nn.Sequential(*list(effnet.children())[:-1]) # (B, 1280, 7, 7)
        self.rgb_pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(1280, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 1)
        )

    def forward(self, rgb: torch.Tensor, fft: torch.Tensor = None) -> torch.Tensor:
        feat = self.rgb_branch(rgb)
        feat = self.rgb_pool(feat)
        feat = torch.flatten(feat, 1)
        return self.head(feat)

    def predict_proba(self, rgb: torch.Tensor, fft: torch.Tensor = None) -> torch.Tensor:
        return torch.sigmoid(self.forward(rgb, fft))


class FFTOnlyDetector(nn.Module):
    """Ablation model: FFT branch only, no RGB."""
    def __init__(self):
        super().__init__()
        self.fft_branch = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.fft_pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(128, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 1)
        )

    def forward(self, rgb: torch.Tensor = None, fft: torch.Tensor = None) -> torch.Tensor:
        feat = self.fft_branch(fft)
        feat = self.fft_pool(feat)
        feat = torch.flatten(feat, 1)
        return self.head(feat)

    def predict_proba(self, rgb: torch.Tensor = None, fft: torch.Tensor = None) -> torch.Tensor:
        return torch.sigmoid(self.forward(rgb, fft))


# ---------------------------------------------------------------------------
# Dataset with Clean FFT (Ablation c)
# ---------------------------------------------------------------------------

class CleanFFTDeepfakeDataset(Dataset):
    """
    Ablation dataset: FFT is computed from a copy of the crop that only had
    flip and resize applied (no rotation, no random resized crop, no color jitter),
    before those augmentations hit the RGB branch.
    """
    def __init__(self, root_dir: str, split: str = 'train', image_size: int = 224):
        self.root_dir = Path(root_dir) / split
        self.split = split
        self.image_size = image_size
        self.samples = []

        classes = {'real': 0, 'fake': 1}
        for cls_name, label in classes.items():
            cls_dir = self.root_dir / cls_name
            if cls_dir.exists():
                for img_path in cls_dir.glob('*.*'):
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                        self.samples.append((str(img_path), label))

        if self.split == 'train':
            # RGB augmentations applied after shared flip
            self.rgb_aug = transforms.Compose([
                transforms.RandomRotation(10),
                transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
                transforms.RandomResizedCrop(self.image_size, scale=(0.8, 1.0)),
                transforms.ToTensor()
            ])
            # FFT transform: resize only
            self.fft_transform = transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor()
            ])
        else:
            self.val_transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor()
            ])

        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert('RGB')
            if self.split == 'train':
                # Shared horizontal flip
                if random.random() < 0.5:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)

                # Clean FFT: only flip + resize, no rotation/jitter/crop
                fft_raw = self.fft_transform(img)
                fft_tensor = compute_fft_magnitude(fft_raw)

                # RGB branch receives the other augmentations
                rgb_raw = self.rgb_aug(img)
                rgb_tensor = self.normalize(rgb_raw)
                return rgb_tensor, fft_tensor, label
            else:
                raw = self.val_transform(img)
                fft_tensor = compute_fft_magnitude(raw)
                rgb_tensor = self.normalize(raw)
                return rgb_tensor, fft_tensor, label
        except Exception as e:
            black_rgb = self.normalize(torch.zeros((3, self.image_size, self.image_size)))
            black_fft = torch.zeros((1, self.image_size, self.image_size))
            return black_rgb, black_fft, 0


# ---------------------------------------------------------------------------
# Training & Evaluation Helpers
# ---------------------------------------------------------------------------

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for rgb, fft, labels in loader:
        rgb = rgb.to(device)
        fft = fft.to(device)
        labels = labels.to(device).float().unsqueeze(1)

        optimizer.zero_grad()
        outputs = model(rgb, fft)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * rgb.size(0)
        preds = (torch.sigmoid(outputs) >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for rgb, fft, labels in loader:
        rgb = rgb.to(device)
        fft = fft.to(device)
        labels = labels.to(device).float().unsqueeze(1)

        outputs = model(rgb, fft)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * rgb.size(0)
        preds = (torch.sigmoid(outputs) >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_test(model, test_loader, device):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    for rgb, fft, labels in test_loader:
        rgb = rgb.to(device)
        fft = fft.to(device)
        outputs = model(rgb, fft)
        probs = torch.sigmoid(outputs).squeeze(-1).cpu().numpy()
        if probs.ndim == 0:
            probs = np.array([probs.item()])
        preds = (probs >= 0.5).astype(int)

        all_labels.extend(labels.numpy().tolist())
        all_preds.extend(preds.tolist())
        all_probs.extend(probs.tolist())

    acc = float(accuracy_score(all_labels, all_preds))
    prec = float(precision_score(all_labels, all_preds, average='macro', zero_division=0))
    rec = float(recall_score(all_labels, all_preds, average='macro', zero_division=0))
    f1 = float(f1_score(all_labels, all_preds, average='macro', zero_division=0))
    try:
        auc = float(roc_auc_score(all_labels, all_probs))
    except Exception:
        auc = None

    return {
        'accuracy': round(acc, 4),
        'precision': round(prec, 4),
        'recall': round(rec, 4),
        'f1_score': round(f1, 4),
        'auc_roc': round(auc, 4) if auc is not None else None
    }


def save_results(results_table, results_path):
    """Atomically persist completed ablation results after each variant."""
    results_path = Path(results_path)
    temp_path = results_path.with_suffix(results_path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(results_table, f, indent=4)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, results_path)


def run_single_ablation(name, model_fn, dataset_cls, data_dir, epochs=12, batch_size=32, lr=1e-4, device='cuda', save_path=''):
    print(f"\n==========================================")
    print(f" Starting Ablation: {name}")
    print(f" Save Checkpoint: {save_path}")
    print(f"==========================================")

    # Datasets
    train_dataset = dataset_cls(data_dir, split='train')
    val_dataset = dataset_cls(data_dir, split='val')
    test_dataset = DeepfakeDataset(data_dir, split='test') # Standard test set

    num_workers = 0
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    model = model_fn().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    for epoch in range(epochs):
        epoch_started = time.perf_counter()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()
        epoch_seconds = time.perf_counter() - epoch_started
        print(f"Epoch {epoch+1:2d}/{epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}% | Time: {epoch_seconds:.1f}s", flush=True)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved best model with Val Acc: {best_val_acc*100:.2f}%")

    # Load best checkpoint and evaluate on test set
    print(f"Loading best checkpoint from {save_path} for test evaluation...")
    model.load_state_dict(torch.load(save_path, map_location=device))
    metrics = evaluate_test(model, test_loader, device)
    print(f"Test Set Results for {name}: {metrics}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Run Deepfake Ablation Experiments")
    parser.add_argument("--data_dir", type=str, default="data/stills")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device for ablation: {device}")

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # 1. Evaluate original full model first on test set to include in table
    print("\n--- Evaluating Original Full Model on Test Set ---")
    orig_model = DeepfakeDetector().to(device)
    orig_path = "models/classifier_best.pt"
    if os.path.exists(orig_path):
        orig_model.load_state_dict(torch.load(orig_path, map_location=device))
    test_dataset = DeepfakeDataset(args.data_dir, split='test')
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    orig_metrics = evaluate_test(orig_model, test_loader, device)
    print(f"Original Full Model Test Metrics: {orig_metrics}")

    results_path = Path("reports/ablation_results.json")
    if results_path.exists():
        with results_path.open(encoding="utf-8") as f:
            results_table = json.load(f)
    else:
        results_table = {}
    results_table["Full Model (Original)"] = orig_metrics
    save_results(results_table, results_path)

    # 2. Ablation (a): RGB-only
    if "RGB-Only (EfficientNet-B0)" not in results_table:
        rgbonly_metrics = run_single_ablation(
            name="RGB-Only (EfficientNet-B0)",
            model_fn=RGBOnlyDetector,
            dataset_cls=DeepfakeDataset,
            data_dir=args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            save_path="models/classifier_ablation_rgbonly_best.pt"
        )
        results_table["RGB-Only (EfficientNet-B0)"] = rgbonly_metrics
        save_results(results_table, results_path)
    else:
        print("Skipping completed variant: RGB-Only (EfficientNet-B0)")

    # 3. Ablation (b): FFT-only
    if "FFT-Only (CNN)" not in results_table:
        fftonly_metrics = run_single_ablation(
            name="FFT-Only (CNN)",
            model_fn=FFTOnlyDetector,
            dataset_cls=DeepfakeDataset,
            data_dir=args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            save_path="models/classifier_ablation_fftonly_best.pt"
        )
        results_table["FFT-Only (CNN)"] = fftonly_metrics
        save_results(results_table, results_path)
    else:
        print("Skipping completed variant: FFT-Only (CNN)")

    # 4. Ablation (c): Clean FFT Two-Branch Model
    if "Two-Branch (Clean FFT)" not in results_table:
        cleanfft_metrics = run_single_ablation(
            name="Two-Branch (Clean FFT)",
            model_fn=DeepfakeDetector,
            dataset_cls=CleanFFTDeepfakeDataset,
            data_dir=args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            save_path="models/classifier_ablation_cleanfft_best.pt"
        )
        results_table["Two-Branch (Clean FFT)"] = cleanfft_metrics
        save_results(results_table, results_path)
    else:
        print("Skipping completed variant: Two-Branch (Clean FFT)")

    print("\n==========================================")
    print(" ALL ABLATIONS COMPLETE")
    print("==========================================")
    print(json.dumps(results_table, indent=4))

if __name__ == "__main__":
    main()
