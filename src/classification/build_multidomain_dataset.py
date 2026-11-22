"""
Script to build a balanced multi-domain deepfake dataset:
1. Real faces: FFHQ stills from data/stills/train/real
2. Fake faces (Domain 1): StyleGAN stills from data/stills/train/fake
3. Fake faces (Domain 2): Face-swap crops extracted from data/datasets/OpenForensics/Fake-vid.zip
"""
import os
import sys
import glob
import random
import zipfile
import tempfile
import cv2
import shutil
from pathlib import Path
from tqdm import tqdm
from PIL import Image

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.detection.detect_faces import FaceDetector

random.seed(42)

ROOT_DIR = Path("data/multidomain_dataset")
ZIP_PATH = Path("data/datasets/OpenForensics/Fake-vid.zip")
STILLS_DIR = Path("data/stills")

TARGET_TRAIN_REAL = 4000
TARGET_TRAIN_STYLEGAN = 2000
TARGET_TRAIN_FACESWAP = 2000

TARGET_VAL_REAL = 500
TARGET_VAL_STYLEGAN = 250
TARGET_VAL_FACESWAP = 250

def setup_dirs():
    for split in ["train", "val"]:
        for cls in ["real", "fake"]:
            (ROOT_DIR / split / cls).mkdir(parents=True, exist_ok=True)

def copy_stills():
    print("Staging Real and StyleGAN Still Images...")
    all_real = sorted(glob.glob(str(STILLS_DIR / "train" / "real" / "*.*")))
    all_fake = sorted(glob.glob(str(STILLS_DIR / "train" / "fake" / "*.*")))

    random.shuffle(all_real)
    random.shuffle(all_fake)

    # Real train & val
    train_real = all_real[:TARGET_TRAIN_REAL]
    val_real = all_real[TARGET_TRAIN_REAL:TARGET_TRAIN_REAL + TARGET_VAL_REAL]

    # StyleGAN train & val
    train_stylegan = all_fake[:TARGET_TRAIN_STYLEGAN]
    val_stylegan = all_fake[TARGET_TRAIN_STYLEGAN:TARGET_TRAIN_STYLEGAN + TARGET_VAL_STYLEGAN]

    for p in tqdm(train_real, desc="Copying Real Train"):
        shutil.copy2(p, ROOT_DIR / "train" / "real" / f"real_still_{Path(p).name}")

    for p in tqdm(val_real, desc="Copying Real Val"):
        shutil.copy2(p, ROOT_DIR / "val" / "real" / f"real_still_{Path(p).name}")

    for p in tqdm(train_stylegan, desc="Copying StyleGAN Train"):
        shutil.copy2(p, ROOT_DIR / "train" / "fake" / f"fake_stylegan_{Path(p).name}")

    for p in tqdm(val_stylegan, desc="Copying StyleGAN Val"):
        shutil.copy2(p, ROOT_DIR / "val" / "fake" / f"fake_stylegan_{Path(p).name}")

def extract_faceswaps():
    print("Extracting Face-Swap Crops from OpenForensics Videos...")
    detector = FaceDetector(model_name="yolo11n.pt", device="cuda")

    with zipfile.ZipFile(str(ZIP_PATH), "r") as z:
        mp4_files = [n for n in z.namelist() if n.endswith(".mp4")]
        random.shuffle(mp4_files)

        total_needed = TARGET_TRAIN_FACESWAP + TARGET_VAL_FACESWAP
        extracted_crops = []

        pbar = tqdm(total=total_needed, desc="Extracting Face-Swap Crops")
        for name in mp4_files:
            if len(extracted_crops) >= total_needed:
                break

            data = z.read(name)
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
                tf.write(data)
                tmp_path = tf.name

            cap = cv2.VideoCapture(tmp_path)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            # Pick a middle frame
            mid_idx = max(0, frame_count // 2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
            ret, frame = cap.read()
            cap.release()

            try:
                os.unlink(tmp_path)
            except:
                pass

            if not ret or frame is None:
                continue

            # Run face detection
            detections = detector.detect_image(frame)
            if detections and len(detections) > 0:
                crop = detections[0]["crop"]
                if crop.size > 0:
                    # Resize to 256x256 to match stills format
                    crop_resized = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LANCZOS4)
                    extracted_crops.append(crop_resized)
                    pbar.update(1)

        pbar.close()

    # Save to train and val
    print("Saving extracted face-swap crops...")
    train_crops = extracted_crops[:TARGET_TRAIN_FACESWAP]
    val_crops = extracted_crops[TARGET_TRAIN_FACESWAP:TARGET_TRAIN_FACESWAP + TARGET_VAL_FACESWAP]

    for idx, crop in enumerate(train_crops):
        cv2.imwrite(str(ROOT_DIR / "train" / "fake" / f"fake_faceswap_{idx:05d}.jpg"), crop)

    for idx, crop in enumerate(val_crops):
        cv2.imwrite(str(ROOT_DIR / "val" / "fake" / f"fake_faceswap_{idx:05d}.jpg"), crop)

    print(f"Done! Extracted {len(train_crops)} train and {len(val_crops)} val face-swap crops.")

if __name__ == "__main__":
    setup_dirs()
    copy_stills()
    extract_faceswaps()
    print("=== Multi-Domain Dataset Successfully Built! ===")
