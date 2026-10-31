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

## Evaluation Results (Test Set)

Evaluated on the held-out test split of 1,178 images (`data/stills/test`, 589 real, 589 fake) using `models/classifier_best.pt`:

| Metric | Score | Percentage |
|:---|:---:|:---:|
| **Accuracy** | `0.9881` | **98.81%** |
| **Precision** | `0.9881` | **98.81%** |
| **Recall** | `0.9881` | **98.81%** |
| **F1-Score** | `0.9881` | **98.81%** |
| **AUC-ROC** | `0.9986` | **99.86%** |

### Confusion Matrix

| Actual \ Predicted | Predicted Real | Predicted Fake | Total |
|:---|:---:|:---:|:---:|
| **Actual Real** | **580** (TN) | 9 (FP) | 589 |
| **Actual Fake** | 5 (FN) | **584** (TP) | 589 |

- **False Positive Rate**: 1.53% (9 real images misclassified as fake)
- **False Negative Rate**: 0.85% (5 fake images misclassified as real)

## Dataset Shortcut Audit (`data/stills/train`)

To ensure the classifier is not learning trivial non-facial shortcuts (such as format discrepancies, resolution disparities, or compression disparities), an exhaustive audit of all 9,424 training stills was performed:
- **Format**: 100% JPEG across both classes (`4,712` Real, `4,712` Fake).
- **Dimensions**: 100% square ($W=H$). Real has 50.5% at $256\times256$ and 12.9% at $300\times300$; Fake has 60.4% at $256\times256$ and 10.8% at $300\times300$, with both classes spanning identical ranges ($196\times196$ to $360\times360$).
- **Mean File Size**: Real = 19.04 KB (min 3,738B, max 48,222B); Fake = 21.27 KB (min 5,114B, max 47,408B). Fake images are ~2.23 KB (11.7%) larger on average due to high-frequency GAN spectral noise slightly reducing JPEG DCT quantization efficiency. No categorical shortcut or metadata leakage was found.

## Face Detection & Training Pipeline

- **Training**: Performed directly on pre-cropped face stills ($256\times256$) from the 140k Real and Fake Faces dataset (FFHQ reals vs StyleGAN fakes).
- **Inference (Video & Demo)**: Uses **YOLO11n** (COCO pretrained) to detect the `person` class, cropping the upper 40% of the bounding box (`y1 + int(0.4 * (y2 - y1))`) as the face approximation. If no person is detected (e.g., when the input is already a tightly cropped face image), the detector gracefully falls back to the full image (`confidence: 1.0`).

## Classification Architecture

**Branch 1 — RGB (EfficientNet-B0):**
- ImageNet-pretrained, outputs 1280-d spatial feature representations.

**Branch 2 — FFT CNN:**
- Converts input to grayscale → 2D Fast Fourier Transform (`torch.fft.fftshift`) → log-magnitude spectrum.
- 3 convolutional blocks (32 → 64 → 128 channels) → global avg pool → 128-d frequency representations.
- Captures subtle periodic GAN generation artifacts ("GAN fingerprints") and compression disparities in the frequency domain.

**Fusion Head:** Concatenated 1408-d (`1280 + 128`) → Linear(1408 → 512) → ReLU → Dropout(0.5) → Linear(512 → 1) → BCEWithLogitsLoss.

## Ablation Study

Four configurations are evaluated on the exact same test set:
1. **Full Model (Original)**: Two-branch RGB + FFT with standard augmentations.
2. **RGB-Only**: EfficientNet-B0 branch only (no FFT input).
3. **FFT-Only**: FFT CNN branch only (no spatial RGB input).
4. **Clean-FFT Two-Branch**: Two-branch model where FFT is computed from an unaugmented crop (flip + resize only) while RGB receives standard color jitter, rotation, and random resized crop.

Full ablation results are logged to `reports/ablation_results.json`.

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
