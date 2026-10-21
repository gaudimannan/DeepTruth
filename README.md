# Multimodal Deepfake Detector

A two-branch deepfake detection pipeline combining **spatial (RGB)** and **frequency-domain (FFT)** features to classify images and videos as real or fake.

## Architecture

```
Input Image
    │
    ├─ YOLO11n Face Detection ─── Face Crop
    │                                │
    │                    ┌───────────┴───────────┐
    │                    │                       │
    │           EfficientNet-B0              FFT CNN
    │          (RGB, 1280-d feat)         (Magnitude, 128-d)
    │                    │                       │
    │                    └───────────┬───────────┘
    │                                │
    │                         Concat (1408-d)
    │                                │
    │                     FC → ReLU → Dropout → FC
    │                                │
    │                          P(fake) ∈ [0,1]
    │
    └─ Video mode: mean-pool per-frame scores → verdict
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download dataset

**Option A — Kaggle API (requires credentials):**
```bash
# Set up Kaggle credentials first:
# https://www.kaggle.com/settings/api → "Generate New Token"
python data/download_and_split.py
```

**Option B — Synthetic data (for smoke testing):**
```bash
python data/generate_synthetic.py
```

### 3. Train the model

```bash
# Full training (30 epochs)
python src/classification/train.py --data_dir data/stills --epochs 30

# Quick smoke test (2 epochs)
python src/classification/train.py --data_dir data/stills --epochs 2 --batch_size 16
```

### 4. Evaluate on test set

```bash
python src/eval/evaluate.py --data_dir data/stills
```

Results are saved to `reports/eval_results.json` and `reports/confusion_matrix.png`.

### 5. Predict on a video

```bash
python src/video/predict_video.py --video path/to/video.mp4
```

Score plot saved to `reports/`.

### 6. Launch demo UI

```bash
python src/demo/app.py
```

Opens a Gradio web app at `http://localhost:7860` with Image and Video tabs.

## Project Structure

```
├── PLAN.md                       # Full project spec
├── README.md                     # This file
├── requirements.txt              # Python dependencies
├── data/
│   ├── download_and_split.py     # Kaggle dataset downloader
│   ├── generate_synthetic.py     # Synthetic data for smoke testing
│   ├── README.md                 # Notes on manual-access datasets
│   ├── stills/                   # 140k Real and Fake Faces dataset
│   │   ├── train/{real,fake}/
│   │   ├── val/{real,fake}/
│   │   └── test/{real,fake}/
│   ├── ffpp/                     # FaceForensics++ (manual access)
│   ├── celebdf/                  # Celeb-DF (manual access)
│   └── dfdc/                     # DFDC (manual access)
├── src/
│   ├── detection/
│   │   └── detect_faces.py       # YOLO11n face detector
│   ├── classification/
│   │   ├── model.py              # Two-branch DeepfakeDetector
│   │   ├── dataset.py            # PyTorch dataset with FFT
│   │   └── train.py              # Training loop
│   ├── video/
│   │   └── predict_video.py      # Video-level prediction
│   ├── eval/
│   │   └── evaluate.py           # Metrics evaluation
│   └── demo/
│       └── app.py                # Gradio web demo
├── models/
│   ├── classifier_best.pt        # Best checkpoint (by val accuracy)
│   └── classifier_latest.pt      # Latest epoch checkpoint
└── reports/
    ├── eval_results.json          # Evaluation metrics
    ├── confusion_matrix.png       # Confusion matrix plot
    └── methodology.md             # Architecture & methodology writeup
```

## Face Detection

Uses **YOLO11n** (ultralytics) to detect persons and crops the upper 40% of the bounding box as the face region. For pre-cropped face datasets, images pass through directly.

- `detect_image(image)` → list of face crops + bounding boxes
- `detect_video(video_path, frame_interval=10)` → frame-sampled detections

## Classification Model

**Branch 1 — RGB (EfficientNet-B0):**
- ImageNet-pretrained, outputs 1280-d features

**Branch 2 — FFT CNN:**
- Converts input to grayscale → 2D FFT → log-magnitude spectrum
- 3 conv blocks (32→64→128 channels) → global avg pool → 128-d features
- Captures GAN fingerprints and compression artifacts in frequency domain

**Fusion:** Concatenated 1408-d → FC(512) → ReLU → Dropout(0.5) → FC(1) → BCEWithLogitsLoss

## Manual-Access Datasets

These need separate access requests before data can be added:

| Dataset | Access |
|---------|--------|
| [FaceForensics++](https://github.com/ondyari/FaceForensics) | Google Form |
| [Celeb-DF](https://github.com/yuezunli/celeb-deepfakeforensics) | Email authors |
| [DFDC](https://ai.facebook.com/datasets/dfdc/) | Competition terms |

After downloading, place frames in `data/{dataset}/real/` and `data/{dataset}/fake/`, then run:
```bash
python src/eval/evaluate.py --data_dir data/ffpp
```

## License

Research use. Dataset licenses apply separately.
