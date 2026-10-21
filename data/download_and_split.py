import argparse
import os
import shutil
import random
import logging
from pathlib import Path

try:
    import kaggle
except ImportError as e:
    logging.warning(f"Kaggle API import failed. Ensure kaggle is installed and credentials are set: {e}")

def setup_logging():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def download_dataset(dataset_slug: str, extract_dir: Path):
    """Downloads and extracts the Kaggle dataset."""
    if not extract_dir.exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        
    logging.info(f"Downloading dataset {dataset_slug} to {extract_dir}...")
    kaggle.api.dataset_download_cli(dataset_slug, path=str(extract_dir), unzip=True)
    logging.info("Download and extraction complete.")

def gather_and_split(raw_dir: Path, output_dir: Path, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    """Gathers all images and re-splits them."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, "Ratios must sum to 1"
    
    random.seed(seed)
    
    classes = ['real', 'fake']
    images_by_class = {cls: [] for cls in classes}
    
    logging.info(f"Scanning {raw_dir} for images...")
    for cls in classes:
        for root, _, files in os.walk(raw_dir):
            if Path(root).name.lower() == cls:
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        images_by_class[cls].append(Path(root) / file)
                        
    for cls, paths in images_by_class.items():
        logging.info(f"Found {len(paths)} {cls} images.")
        
    splits = ['train', 'val', 'test']
    for split in splits:
        split_dir = output_dir / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        for cls in classes:
            (output_dir / split / cls).mkdir(parents=True, exist_ok=True)
            
    stats = {split: {cls: 0 for cls in classes} for split in splits}
    
    min_images = min(len(paths) for paths in images_by_class.values())
    logging.info(f"Balancing classes to {min_images} images each.")
    for cls in classes:
        images_by_class[cls] = images_by_class[cls][:min_images]
    
    for cls, paths in images_by_class.items():
        random.shuffle(paths)
        n_total = len(paths)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        splits_dict = {
            'train': paths[:n_train],
            'val': paths[n_train:n_train+n_val],
            'test': paths[n_train+n_val:]
        }
        
        for split, split_paths in splits_dict.items():
            logging.info(f"Copying {len(split_paths)} {cls} images to {split}...")
            for p in split_paths:
                dest = output_dir / split / cls / p.name
                shutil.copy2(p, dest)
                stats[split][cls] += 1
                
    logging.info("--- Splitting Statistics ---")
    for split in splits:
        total_split = sum(stats[split].values())
        logging.info(f"{split.capitalize()} set: {total_split} images")
        for cls in classes:
            logging.info(f"  - {cls}: {stats[split][cls]}")
    logging.info("----------------------------")

def main():
    parser = argparse.ArgumentParser(description="Download and split the 140k Real and Fake Faces dataset.")
    parser.add_argument("--dataset", type=str, default="xhlulu/140k-real-and-fake-faces", help="Kaggle dataset slug")
    parser.add_argument("--raw-dir", type=str, default="data/stills/raw", help="Directory to extract raw data")
    parser.add_argument("--output-dir", type=str, default="data/stills", help="Output directory for train/val/test splits")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--skip-download", action="store_true", help="Skip download and only perform splitting")
    
    args = parser.parse_args()
    
    setup_logging()
    
    raw_dir = Path(args.raw_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    
    if not args.skip_download:
        download_dataset(args.dataset, raw_dir)
    else:
        logging.info("Skipping download as requested.")
        
    gather_and_split(raw_dir, output_dir, seed=args.seed)

if __name__ == "__main__":
    main()
