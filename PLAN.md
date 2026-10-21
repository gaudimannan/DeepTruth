# Multimodal Deepfake Detector — Project Plan

## Overview
End-to-end deepfake detection pipeline: face detection (YOLO11n) → two-branch classification (EfficientNet-B0 RGB + FFT CNN) → video-level aggregation → Gradio demo. Built in Python/PyTorch.

## Stack
- **Python 3.10+**, **PyTorch**, **torchvision** (EfficientNet-B0 pretrained)
- **ultralytics** (YOLO11n for face detection)
- **opencv-python** (image/video I/O, FFT)
- **gradio** (web demo)
- **scikit-learn** (metrics)
- **kaggle** API (dataset download)
- **matplotlib** (plots)

## Folder Layout
```
data/
  stills/           # 140k Real and Fake Faces (Kaggle) — train/val/test splits
  ffpp/             # FaceForensics++ (manual access required)
  celebdf/          # Celeb-DF (manual access required)
  dfdc/             # DFDC (manual access required)
src/
  detection/        # YOLO11n face detection
  classification/   # Two-branch classifier + dataset + training
  video/            # Video-level inference pipeline
  eval/             # Evaluation metrics
  demo/             # Gradio app
models/             # Saved model checkpoints
reports/            # Evaluation reports, plots, methodology doc
```

## Step-by-Step Spec

### 1. Data Pipeline (`data/`)
- Download "140k Real and Fake Faces" from Kaggle via API.
- Dataset structure: `real/` and `fake/` folders of face images.
- Split 80/10/10 into `train/`, `val/`, `test/` with class balance.
- Create placeholder dirs for FF++, Celeb-DF, DFDC with README files.

### 2. Face Detection (`src/detection/detect_faces.py`)
- Uses YOLO11n (`yolo11n-face` or general `yolo11n`) to detect faces.
- **Image mode**: returns list of cropped face images + bounding boxes.
- **Video mode**: samples every Nth frame (default N=10, configurable).
- Returns crops as PIL/numpy arrays ready for the classifier.

### 3. Classification Model (`src/classification/`)
- **`model.py`** — `DeepfakeDetector(nn.Module)`:
  - Branch 1: EfficientNet-B0 (ImageNet pretrained), features from penultimate layer.
  - Branch 2: Small 3-layer CNN on 2D FFT magnitude spectrum of the same crop.
  - Concatenated features → FC layers → sigmoid → P(fake).
- **`dataset.py`** — `DeepfakeDataset(Dataset)`:
  - Loads from folder structure `{split}/real/`, `{split}/fake/`.
  - RGB augmentations (flip, color jitter, rotation) on train.
  - Computes FFT magnitude on the fly (grayscale → FFT2 → log magnitude).
  - Returns `(rgb_tensor, fft_tensor, label)`.
- **`train.py`**:
  - Binary cross-entropy loss, AdamW optimizer, cosine LR schedule.
  - Logs loss + accuracy per epoch to console.
  - Saves best-val-accuracy checkpoint to `models/classifier_best.pt`.
  - Smoke test: 2 epochs on the downloaded data.

### 4. Video Inference (`src/video/predict_video.py`)
- Runs `detect_faces.py` on sampled frames of an input video.
- Runs classifier on each detected face crop.
- Mean-pools per-frame fake scores → single video-level prediction.
- Saves a per-frame score plot to `reports/`.
- Returns `(verdict, mean_score, per_frame_scores)`.

### 5. Evaluation (`src/eval/evaluate.py`)
- Takes a dataset folder path as CLI argument.
- Runs classifier on all images in `{folder}/real/` and `{folder}/fake/`.
- Reports: accuracy, precision, recall, F1, AUC.
- Saves results to `reports/eval_results.json`.

### 6. Gradio Demo (`src/demo/app.py`)
- **Image tab**: upload image → detect face → draw bounding box → show fake probability.
- **Video tab**: upload video → run pipeline → show score plot + verdict.
- Reuses `src/detection` and `src/classification` modules; no logic duplication.

### 7. Documentation
- **`README.md`**: setup instructions, pip install, how to run each component.
- **`reports/methodology.md`**: architecture description, dataset notes, results.

## Datasets Requiring Manual Access
- **FaceForensics++**: https://github.com/ondyari/FaceForensics — academic access form
- **Celeb-DF**: https://github.com/yuezunli/celeb-deepfakeforensics — request form
- **DFDC**: https://ai.facebook.com/datasets/dfdc/ — competition terms

These are needed for meaningful cross-dataset generalization evaluation. The 140k stills dataset is sufficient for initial development and smoke testing.

## Key Design Decisions
- FFT branch captures frequency-domain artifacts (GAN fingerprints, compression anomalies).
- EfficientNet-B0 chosen for good accuracy/compute tradeoff.
- YOLO11n used for fast face detection; works on both images and video frames.
- Mean-pooling for video aggregation (simple, effective baseline; can upgrade to temporal models later).
- Class-balanced splits ensure fair evaluation.
