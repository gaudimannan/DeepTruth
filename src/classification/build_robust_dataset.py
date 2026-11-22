"""
Build a balanced, compression-robust multi-domain dataset.
Eliminates domain bias by ensuring BOTH real and fake classes contain:
1. High-quality uncompressed stills
2. Video-compressed / degraded stills (H.264 / JPEG codec simulation)
3. Face-swap video frames and real video frames
"""

import os
import io
import cv2
import zipfile
import random
import shutil
import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import src

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

def simulate_video_degradation(img: Image.Image) -> Image.Image:
    """Simulates video compression, downscaling, and minor motion blur."""
    w, h = img.size
    
    # 1. Downscale then upscale (simulating lower video resolution)
    scale = np.random.uniform(0.35, 0.70)
    small_w = max(32, int(w * scale))
    small_h = max(32, int(h * scale))
    img_down = img.resize((small_w, small_h), Image.BILINEAR)
    img_up = img_down.resize((w, h), Image.BILINEAR)
    
    # 2. Slight motion or Gaussian blur (50% probability)
    if random.random() < 0.5:
        radius = np.random.uniform(0.5, 1.5)
        img_up = img_up.filter(ImageFilter.GaussianBlur(radius=radius))
        
    # 3. JPEG / DCT quantization artifact
    buf = io.BytesIO()
    quality = random.randint(30, 75)
    img_up.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    return Image.open(buf).convert('RGB')

def extract_real_video_crops(video_path: str, count: int = 250) -> list:
    """Extracts face crops from a real video with spatial jittering."""
    from src.detection.detect_faces import FaceDetector
    detector = FaceDetector(device='cuda')
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    crops = []
    
    # Sample across the entire video
    frame_indices = np.linspace(0, total_frames - 1, min(total_frames, 60), dtype=int)
    for f_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        dets = detector.detect_image(frame)
        for det in dets:
            crop_bgr = det['crop']
            if crop_bgr.size == 0 or crop_bgr.shape[0] < 40 or crop_bgr.shape[1] < 40:
                continue
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil_crop = Image.fromarray(crop_rgb)
            crops.append(pil_crop)
            
            # Augmented variations (jitter / flip)
            crops.append(pil_crop.transpose(Image.FLIP_LEFT_RIGHT))
            if len(crops) >= count:
                break
        if len(crops) >= count:
            break
    cap.release()
    print(f"Extracted {len(crops)} real video crops from {video_path}")
    return crops[:count]

def extract_faceswap_video_crops(zip_path: str, target_count: int = 2500) -> list:
    """Extracts face crops from OpenForensics Face-Swap videos."""
    from src.detection.detect_faces import FaceDetector
    detector = FaceDetector(device='cuda')
    
    z = zipfile.ZipFile(zip_path)
    video_files = [n for n in z.namelist() if n.lower().endswith('.mp4')]
    random.shuffle(video_files)
    
    extracted = []
    tmp_path = Path("data/temp_fs_extract.mp4")
    
    print(f"Extracting face-swap video crops (target: {target_count})...")
    for vf in video_files:
        if len(extracted) >= target_count:
            break
        try:
            with open(tmp_path, "wb") as f_out:
                f_out.write(z.read(vf))
            cap = cv2.VideoCapture(str(tmp_path))
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n_frames <= 0:
                cap.release()
                continue
            
            # Read 2-3 frames per video
            step = max(1, n_frames // 3)
            for idx in range(0, n_frames, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret:
                    continue
                dets = detector.detect_image(frame)
                for det in dets:
                    crop_bgr = det['crop']
                    if crop_bgr.size == 0 or crop_bgr.shape[0] < 40 or crop_bgr.shape[1] < 40:
                        continue
                    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                    extracted.append(Image.fromarray(crop_rgb))
                    if len(extracted) >= target_count:
                        break
                if len(extracted) >= target_count:
                    break
            cap.release()
        except Exception:
            continue
            
    if tmp_path.exists():
        tmp_path.unlink()
    z.close()
    print(f"Total face-swap video crops extracted: {len(extracted)}")
    return extracted

def main():
    out_dir = Path("data/multidomain_dataset")
    if out_dir.exists():
        shutil.rmtree(out_dir)
        
    for split in ['train', 'val']:
        for cls_name in ['real', 'fake']:
            (out_dir / split / cls_name).mkdir(parents=True, exist_ok=True)
            
    # 1. Gather all FFHQ Real Stills
    stills_real_paths = list(Path("data/stills").glob("**/real/*.jpg"))
    random.shuffle(stills_real_paths)
    print(f"Found {len(stills_real_paths)} real still images")
    
    # 2. Gather all StyleGAN Fake Stills
    stills_fake_paths = list(Path("data/stills").glob("**/fake/*.jpg"))
    random.shuffle(stills_fake_paths)
    print(f"Found {len(stills_fake_paths)} fake still images")
    
    # 3. Extract Real Video Crops
    real_video_crops = extract_real_video_crops("data/sample_video.mp4", count=250)
    
    # 4. Extract Face-Swap Video Crops
    fake_video_crops = extract_faceswap_video_crops("data/datasets/OpenForensics/Fake-vid.zip", target_count=2300)
    
    # Split Real:
    # Train: 2,000 clean stills + 2,000 degraded stills + 200 real video crops = 4,200
    # Val: 250 clean stills + 220 degraded stills + 30 real video crops = 500
    print("Writing Real training & validation sets...")
    idx_real_still = 0
    
    # Train Real Clean Stills (2000)
    for i in range(2000):
        img = Image.open(stills_real_paths[idx_real_still]).convert('RGB')
        img.save(out_dir / 'train' / 'real' / f'real_clean_{i:05d}.jpg')
        idx_real_still += 1
        
    # Train Real Degraded Stills (2000)
    for i in range(2000):
        img = Image.open(stills_real_paths[idx_real_still]).convert('RGB')
        deg = simulate_video_degradation(img)
        deg.save(out_dir / 'train' / 'real' / f'real_deg_{i:05d}.jpg')
        idx_real_still += 1
        
    # Train Real Video Crops (200)
    for i, c in enumerate(real_video_crops[:200]):
        c.save(out_dir / 'train' / 'real' / f'real_vid_{i:05d}.jpg')
        
    # Val Real Clean Stills (250)
    for i in range(250):
        img = Image.open(stills_real_paths[idx_real_still]).convert('RGB')
        img.save(out_dir / 'val' / 'real' / f'real_val_clean_{i:05d}.jpg')
        idx_real_still += 1
        
    # Val Real Degraded Stills (220)
    for i in range(220):
        img = Image.open(stills_real_paths[idx_real_still]).convert('RGB')
        deg = simulate_video_degradation(img)
        deg.save(out_dir / 'val' / 'real' / f'real_val_deg_{i:05d}.jpg')
        idx_real_still += 1
        
    # Val Real Video Crops (30)
    for i, c in enumerate(real_video_crops[200:230]):
        c.save(out_dir / 'val' / 'real' / f'real_val_vid_{i:05d}.jpg')
        
    print(f"Total Real Train: {len(list((out_dir / 'train' / 'real').glob('*.jpg')))}")
    print(f"Total Real Val: {len(list((out_dir / 'val' / 'real').glob('*.jpg')))}")
    
    # Split Fake:
    # Train: 2,000 clean StyleGAN stills + 200 degraded StyleGAN stills + 2,000 face-swap video crops = 4,200
    # Val: 250 clean StyleGAN stills + 250 face-swap video crops = 500
    print("Writing Fake training & validation sets...")
    idx_fake_still = 0
    
    # Train Fake Clean Stills (2000)
    for i in range(2000):
        img = Image.open(stills_fake_paths[idx_fake_still]).convert('RGB')
        img.save(out_dir / 'train' / 'fake' / f'fake_clean_{i:05d}.jpg')
        idx_fake_still += 1
        
    # Train Fake Degraded Stills (200)
    for i in range(200):
        img = Image.open(stills_fake_paths[idx_fake_still]).convert('RGB')
        deg = simulate_video_degradation(img)
        deg.save(out_dir / 'train' / 'fake' / f'fake_deg_{i:05d}.jpg')
        idx_fake_still += 1
        
    # Train Fake Video Crops (2000)
    for i, c in enumerate(fake_video_crops[:2000]):
        c.save(out_dir / 'train' / 'fake' / f'fake_vid_{i:05d}.jpg')
        
    # Val Fake Clean Stills (250)
    for i in range(250):
        img = Image.open(stills_fake_paths[idx_fake_still]).convert('RGB')
        img.save(out_dir / 'val' / 'fake' / f'fake_val_clean_{i:05d}.jpg')
        idx_fake_still += 1
        
    # Val Fake Video Crops (250)
    for i, c in enumerate(fake_video_crops[2000:2250]):
        c.save(out_dir / 'val' / 'fake' / f'fake_val_vid_{i:05d}.jpg')
        
    print(f"Total Fake Train: {len(list((out_dir / 'train' / 'fake').glob('*.jpg')))}")
    print(f"Total Fake Val: {len(list((out_dir / 'val' / 'fake').glob('*.jpg')))}")
    print("=== Robust Multi-Domain Dataset Successfully Built! ===")

if __name__ == '__main__':
    main()
