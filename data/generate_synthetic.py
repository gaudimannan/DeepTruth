"""
Generate a small synthetic dataset for smoke testing the deepfake detector pipeline.
Creates random face-like images in data/stills/{train,val,test}/{real,fake}/.
Real images: warm-toned noise patterns.  Fake images: cool-toned with grid artifacts.
These are NOT real faces — they exist solely to validate the data pipeline and training loop.
"""
import os
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path

SEED = 42
IMG_SIZE = 256
COUNTS = {
    'train': {'real': 200, 'fake': 200},
    'val':   {'real': 25,  'fake': 25},
    'test':  {'real': 25,  'fake': 25},
}

def make_real_image(rng):
    """Warm-toned smooth gradient with noise — mimics real face color distribution."""
    base = rng.integers(100, 200, size=(IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    # Add warm bias
    base[:, :, 0] = np.clip(base[:, :, 0].astype(int) + 30, 0, 255).astype(np.uint8)  # more red
    base[:, :, 2] = np.clip(base[:, :, 2].astype(int) - 30, 0, 255).astype(np.uint8)  # less blue
    # Smooth a bit
    img = Image.fromarray(base)
    return img

def make_fake_image(rng):
    """Cool-toned with periodic grid artifacts — mimics GAN-generated patterns."""
    base = rng.integers(80, 180, size=(IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    # Add cool bias
    base[:, :, 2] = np.clip(base[:, :, 2].astype(int) + 40, 0, 255).astype(np.uint8)  # more blue
    base[:, :, 0] = np.clip(base[:, :, 0].astype(int) - 20, 0, 255).astype(np.uint8)  # less red
    # Add periodic grid artifact (GAN fingerprint simulation)
    for i in range(0, IMG_SIZE, 8):
        base[i, :, :] = np.clip(base[i, :, :].astype(int) + 25, 0, 255).astype(np.uint8)
        base[:, i, :] = np.clip(base[:, i, :].astype(int) + 25, 0, 255).astype(np.uint8)
    img = Image.fromarray(base)
    return img

def main():
    rng = np.random.default_rng(SEED)
    base_dir = Path(__file__).resolve().parent / 'stills'

    total = 0
    for split, classes in COUNTS.items():
        for cls, count in classes.items():
            out_dir = base_dir / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                if cls == 'real':
                    img = make_real_image(rng)
                else:
                    img = make_fake_image(rng)
                img.save(out_dir / f"{cls}_{i:04d}.jpg")
                total += 1

    print(f"Generated {total} synthetic images in {base_dir}")
    for split in COUNTS:
        for cls in COUNTS[split]:
            d = base_dir / split / cls
            n = len(list(d.glob('*.jpg')))
            print(f"  {split}/{cls}: {n}")

if __name__ == "__main__":
    main()
