import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import argparse
import torch
import numpy as np
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
)

from src.classification.model import DeepfakeDetector, compute_fft_magnitude


class EvalDataset(torch.utils.data.Dataset):
    """Dataset for evaluation: loads from real/ and fake/ subfolders, returns RGB + FFT."""

    def __init__(self, data_dir: str, image_size: int = 224):
        self.image_size = image_size
        self.samples = []  # (path, label)

        data_path = Path(data_dir)
        class_map = {'real': 0, 'fake': 1}

        for cls_name, label in class_map.items():
            cls_dir = data_path / cls_name
            if cls_dir.exists():
                for img_path in cls_dir.glob('*.*'):
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                        self.samples.append((str(img_path), label))

        self.raw_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ])
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert('RGB')
            raw_tensor = self.raw_transform(img)               # (3, 224, 224) in [0,1]
            fft_tensor = compute_fft_magnitude(raw_tensor)     # (1, 224, 224)
            rgb_tensor = self.normalize(raw_tensor)             # (3, 224, 224)
            return rgb_tensor, fft_tensor, label
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            black_rgb = self.normalize(torch.zeros(3, self.image_size, self.image_size))
            black_fft = torch.zeros(1, self.image_size, self.image_size)
            return black_rgb, black_fft, 0


def evaluate_model(data_dir: str, checkpoint_path: str, batch_size: int = 32,
                   image_size: int = 224):
    """Evaluates the deepfake detector on a dataset folder."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Determine exact data path
    test_dir = os.path.join(data_dir, 'test')
    if os.path.isdir(test_dir) and (os.path.isdir(os.path.join(test_dir, 'real')) or
                                     os.path.isdir(os.path.join(test_dir, 'fake'))):
        eval_data_dir = test_dir
    else:
        eval_data_dir = data_dir

    print(f"Evaluating on directory: {eval_data_dir}")

    if not os.path.exists(eval_data_dir):
        raise FileNotFoundError(f"Data directory not found: {eval_data_dir}")

    dataset = EvalDataset(eval_data_dir, image_size=image_size)
    print(f"Found {len(dataset)} images")

    num_workers = 0 if os.name == 'nt' else 4
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    # Load model
    model = DeepfakeDetector()
    if os.path.exists(checkpoint_path):
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        print(f"Loaded checkpoint from {checkpoint_path}")
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}. Using randomly initialized model.")

    model.to(device)
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for rgb, fft, labels in tqdm(dataloader, desc="Evaluating"):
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

    # Calculate metrics
    metrics = {
        'accuracy': float(accuracy_score(all_labels, all_preds)),
        'precision': float(precision_score(all_labels, all_preds, average='macro', zero_division=0)),
        'recall': float(recall_score(all_labels, all_preds, average='macro', zero_division=0)),
        'f1_score': float(f1_score(all_labels, all_preds, average='macro', zero_division=0)),
    }

    try:
        metrics['auc_roc'] = float(roc_auc_score(all_labels, all_probs))
    except ValueError:
        metrics['auc_roc'] = None
        print("Warning: ROC AUC not defined when only one class is present.")

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    metrics['confusion_matrix'] = {
        'true_real': int(cm[0, 0]),
        'false_fake': int(cm[0, 1]),
        'false_real': int(cm[1, 0]),
        'true_fake': int(cm[1, 1]),
        'matrix': cm.tolist()
    }

    print("\n=== Evaluation Metrics ===")
    for k, v in metrics.items():
        if k == 'confusion_matrix':
            print(f"  Confusion Matrix: TN={v['true_real']}, FP={v['false_fake']}, FN={v['false_real']}, TP={v['true_fake']}")
        elif v is not None:
            print(f"  {k:12s}: {v:.4f}")
        else:
            print(f"  {k:12s}: N/A")

    # Save metrics
    reports_dir = os.path.join(Path(__file__).resolve().parents[2], 'reports')
    os.makedirs(reports_dir, exist_ok=True)

    results_path = os.path.join(reports_dir, 'eval_results.json')
    with open(results_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"\nSaved results to {results_path}")

    # Plot confusion matrix
    disp = ConfusionMatrixDisplay(cm, display_labels=['real', 'fake'])
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, cmap='Blues')
    ax.set_title('Confusion Matrix')

    cm_path = os.path.join(reports_dir, 'confusion_matrix.png')
    fig.savefig(cm_path)
    plt.close(fig)
    print(f"Saved confusion matrix to {cm_path}")

    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate deepfake detector")
    parser.add_argument('--data_dir', type=str, required=True, help="Path to data directory")
    parser.add_argument('--checkpoint', type=str, default="models/classifier_best.pt",
                        help="Path to classifier checkpoint")
    parser.add_argument('--batch_size', type=int, default=32, help="Batch size")

    args = parser.parse_args()

    try:
        evaluate_model(args.data_dir, args.checkpoint, args.batch_size)
    except Exception as e:
        print(f"Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
