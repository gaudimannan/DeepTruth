# DeepTruth — Dual-Branch Deepfake Detection System

A multimodal deepfake detection system engineered to detect deepfakes, face-swaps, and synthetic generative media. Combines **spatial facial domain analysis (RGB)** and **frequency domain analysis (2D Fast Fourier Transform)** accelerated with PyTorch CUDA on an NVIDIA GeForce RTX 4060 GPU.

---

## System Architecture

```
                             Input Image / Video Frame
                                         │
                                         ▼
                             YOLO11n Face Detection
                                         │
                                ┌────────┴────────┐
                                ▼                 ▼
                         RGB Spatial Crop   2D-FFT Transform
                                │                 │
                                ▼                 ▼
                          ResNet-18 Stream   FFT Magnitude CNN
                          (1,280 features)    (128 features)
                                │                 │
                                └────────┬────────┘
                                         ▼
                            Multimodal Fusion Head
                               (1,408 features)
                                         │
                                         ▼
                               Fully-Connected Layers
                              Dropout (p=0.5) + ReLU
                                         │
                                         ▼
                               Calibrated P(fake)
                                         │
                  ┌──────────────────────┴──────────────────────┐
                  ▼                                             ▼
          Still Image Mode                              Video Pipeline Mode
        Instant Forensic Scan                     Top-K Peak Frame Pooling
    Face ROI & Spectral Spectrum             Temporal Anomaly Trajectory Tracking
```

### Key Detection Mechanisms:
1. **Spatial Stream (RGB)**: Extracts high-resolution facial textures, boundary blending seams (Poisson warping), edge gradients, and localized artifacts around jawlines and eyes.
2. **Spectral Stream (2D-FFT Magnitude)**: Centered log-magnitude frequency transform captures periodic upsampling artifacts, checkerboard lattice patterns, and high-frequency spectral attenuation inherent in GANs and Diffusion models.
3. **Temporal Anomaly Tracking**: Video stream samples keyframes and applies Top-K peak frame pooling to catch both persistent manipulations and fleeting, intermittent face-swaps.

---

## Benchmark Performance

Tested across FFHQ (Authentic), StyleGAN2/3 (Synthetic Generations), and OpenForensics (Face-Swap in the wild):

| Metric / Benchmark Domain | V1 Checkpoint | V2 Dual-Domain Checkpoint (Active) |
|---|---|---|
| **Synthetic Face Benchmark (FFHQ / StyleGAN)** | `98.81%` Accuracy | `97.42%` Accuracy |
| **Validation ROC-AUC** | `0.9986` | **`0.9980`** |
| **Authentic Video (`sample_video.mp4`)** | `REAL (Risk: 0.9%)` | **`REAL (Risk: 0.8%)`** |
| **Wild Face-Swap (`c00003_c11507.mp4`)** | `0.0%` *(Blind Spot)* | **`99.98% (Caught as FAKE)`** |
| **Inference Throughput** | ~85 FPS | **`191+ FPS` (GPU Fast-Path)** |
| **Per-Frame Latency** | ~11.8 ms | **`3.1 ms`** |

---

## Quick Start

### 1. Requirements & Setup
- Windows 11 / Linux
- Python 3.12 (with PyTorch CUDA 12.6)
- NVIDIA GPU (RTX 30/40 series recommended)

```powershell
# Clone the repository
git clone https://github.com/gaudimannan/DeepTruth.git
cd DeepTruth

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch the Main Forensic Web Workspace
Launches the modern forensic interface on `http://localhost:7860`:

```powershell
python src/demo/app.py
```

*Open your browser to [http://localhost:7860](http://localhost:7860)*

### 3. Run Command-Line Inference

**Analyze an authentic video:**
```powershell
python src/video/predict_video.py --video data/sample_video.mp4 --checkpoint models/classifier_v2.pt
```

**Analyze a synthetic face-swap video:**
```powershell
python src/video/predict_video.py --video Frontend/sample_fake.mp4 --checkpoint models/classifier_v2.pt
```

**Analyze a single face image:**
```powershell
python src/detection/detect_faces.py --image Frontend/sample_fake.jpg
```

### 4. Evaluate Model on Processed Dataset
```powershell
python src/classification/evaluate.py --data_dir data/processed --checkpoint models/classifier_v2.pt
```

### 5. Launch Legacy Gradio UI (Fallback Mode)
```powershell
python src/demo/app.py --gradio
```

---

## Project Structure

```
├── Frontend/                     # Modern Dark Forensic Web Workspace
│   ├── index.html                # High-density forensic layout & controls
│   ├── style.css                 # Dark theme, typography & visual hierarchy
│   ├── analysis.css              # Forensic dossier & telemetry panel styles
│   ├── app.js                    # UI orchestration & API communication
│   ├── analysis.js               # Dual-branch dossier & SVG trajectory chart
│   ├── sample_real.mp4           # Reference authentic video fixture
│   └── sample_fake.mp4           # Reference synthetic face-swap fixture
├── models/
│   ├── classifier_v2.pt          # Dual-branch multi-domain checkpoint (Active)
│   └── classifier_best.pt        # V1 baseline checkpoint
├── src/
│   ├── classification/
│   │   ├── model.py              # DualBranch deepfake detection architecture
│   │   ├── dataset.py            # Multimodal dataset & 2D-FFT generator
│   │   ├── train.py              # PyTorch training loop
│   │   ├── finetune_v2.py        # Multi-domain balanced fine-tuning routine
│   │   └── evaluate.py           # Evaluation & metrics generation
│   ├── detection/
│   │   └── detect_faces.py       # YOLO11n face detector & boundary extractor
│   ├── video/
│   │   └── predict_video.py      # Video inference pipeline with Top-K pooling
│   ├── patch_cublaslt.py         # Hardware patch for Ryzen AVX-512 VBS stability
│   ├── server.py                 # FastAPI backend for web workspace
│   └── demo/
│       └── app.py                # Unified application entry point
├── reports/                      # Evaluation curves, logs & benchmark dossiers
├── requirements.txt              # Project dependencies
└── README.md                     # Documentation
```

---

## License & Citation
Developed for academic and forensic research into synthetic media analysis and cross-domain deepfake detection.
