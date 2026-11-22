"""
DeepTruth High-Performance Forensics Server.
Serves the custom cybersecurity frontend and exposes fast GPU inference APIs.
"""

import sys
import os
import io
import time
import base64
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

import src
from src.detection.detect_faces import FaceDetector
from src.classification.model import DeepfakeDetector, compute_fft_magnitude
from src.video.predict_video import VideoPredictor

# Initialize FastAPI App
app = FastAPI(title="DeepTruth Forensics API", version="2.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "classifier_v2.pt"
if not CHECKPOINT_PATH.exists():
    CHECKPOINT_PATH = PROJECT_ROOT / "models" / "classifier_best.pt"

# Singletons
_detector: Optional[FaceDetector] = None
_classifier: Optional[DeepfakeDetector] = None
_video_predictor: Optional[VideoPredictor] = None

raw_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)


def get_detector() -> FaceDetector:
    global _detector
    if _detector is None:
        _detector = FaceDetector(model_name="yolo11n.pt", conf_threshold=0.25, device=DEVICE)
    return _detector


def get_classifier() -> DeepfakeDetector:
    global _classifier
    if _classifier is None:
        _classifier = DeepfakeDetector()
        if CHECKPOINT_PATH.exists():
            state = torch.load(str(CHECKPOINT_PATH), map_location=DEVICE, weights_only=True)
            if isinstance(state, dict) and "model_state_dict" in state:
                _classifier.load_state_dict(state["model_state_dict"])
            else:
                _classifier.load_state_dict(state)
        _classifier.to(DEVICE)
        _classifier.eval()
    return _classifier


def get_video_predictor() -> VideoPredictor:
    global _video_predictor
    if _video_predictor is None:
        _video_predictor = VideoPredictor(
            classifier_checkpoint=str(CHECKPOINT_PATH),
            device=DEVICE,
            frame_interval=10,
        )
    return _video_predictor


def tensor_to_base64_image(img_pil: Image.Image) -> str:
    buf = io.BytesIO()
    img_pil.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def fft_to_base64_image(fft_tensor: torch.Tensor) -> str:
    # fft_tensor is (1, 224, 224) in [0, 1]
    arr = (fft_tensor.squeeze().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


@app.get("/api/status")
async def get_status():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    return {
        "status": "online",
        "device": DEVICE,
        "gpu_name": gpu_name,
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "model_version": "DeepTruth v2.1 (Multi-Domain Robust)",
        "active_checkpoint": CHECKPOINT_PATH.name,
    }


@app.post("/api/analyze/image")
async def analyze_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        t0 = time.perf_counter()
        detector = get_detector()
        classifier = get_classifier()

        detections = detector.detect_image(img_bgr)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if not detections:
            return JSONResponse({
                "status": "success",
                "verdict": "NO_FACE_DETECTED",
                "confidence": "N/A",
                "risk_score": 0.0,
                "faces_detected": 0,
                "detections": [],
                "processing_time_ms": round(elapsed_ms, 1),
            })

        rgb_tensors = []
        fft_tensors = []
        crops_pil = []
        boxes = []

        for det in detections:
            crop_bgr = det["crop"]
            if crop_bgr.size == 0:
                continue
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            cp = Image.fromarray(crop_rgb)
            crops_pil.append(cp)

            raw = raw_transform(cp)
            fft = compute_fft_magnitude(raw)
            rgb = normalize(raw)

            rgb_tensors.append(rgb)
            fft_tensors.append(fft)
            boxes.append(det["bbox"])

        if not rgb_tensors:
            return JSONResponse({
                "status": "success",
                "verdict": "NO_FACE_DETECTED",
                "confidence": "N/A",
                "risk_score": 0.0,
                "faces_detected": 0,
                "detections": [],
                "processing_time_ms": round(elapsed_ms, 1),
            })

        rgb_batch = torch.stack(rgb_tensors).to(DEVICE)
        fft_batch = torch.stack(fft_tensors).to(DEVICE)

        with torch.no_grad():
            probs = classifier.predict_proba(rgb_batch, fft_batch).squeeze(1).cpu().tolist()
            if isinstance(probs, float):
                probs = [probs]

        highest_prob = max(probs)
        verdict = "FAKE" if highest_prob >= 0.5 else "REAL"
        confidence = "High" if (highest_prob >= 0.85 or highest_prob <= 0.15) else "Moderate"

        best_idx = int(np.argmax(probs))
        crop_base64 = tensor_to_base64_image(crops_pil[best_idx])
        fft_base64 = fft_to_base64_image(fft_tensors[best_idx])

        det_list = []
        for i, (prob, b) in enumerate(zip(probs, boxes)):
            det_list.append({
                "face_id": i + 1,
                "bbox": [int(x) for x in b],
                "fake_probability": round(float(prob), 4),
                "verdict": "FAKE" if prob >= 0.5 else "REAL"
            })

        return JSONResponse({
            "status": "success",
            "verdict": verdict,
            "confidence": confidence,
            "risk_score": round(float(highest_prob) * 100.0, 2),
            "faces_detected": len(detections),
            "detections": det_list,
            "best_bbox": [int(x) for x in boxes[best_idx]],
            "crop_base64": crop_base64,
            "fft_base64": fft_base64,
            "processing_time_ms": round(elapsed_ms, 1),
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/analyze/video")
async def analyze_video(file: UploadFile = File(...)):
    tmp_path = None
    try:
        suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        t0 = time.perf_counter()
        predictor = get_video_predictor()
        res = predictor.predict(tmp_path)
        total_time = max(0.001, time.perf_counter() - t0)
        fps = round(res["num_frames_analyzed"] / total_time * 10, 1)

        # Normalize per-frame scores for charting
        chart_data = []
        if res.get("per_frame_scores"):
            for f_idx, s in res["per_frame_scores"]:
                chart_data.append([int(f_idx), round(float(s), 4)])

        # Extract peak frame crop if possible
        crop_base64 = None
        fft_base64 = None
        best_bbox = [286, 64, 481, 301]

        peak_f = res.get("peak_frame")
        if peak_f is not None:
            cap = cv2.VideoCapture(tmp_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, peak_f)
            ret, frame = cap.read()
            cap.release()
            if ret:
                detector = get_detector()
                dets = detector.detect_image(frame)
                if dets:
                    cbgr = dets[0]["crop"]
                    best_bbox = [int(x) for x in dets[0]["bbox"]]
                    crgb = cv2.cvtColor(cbgr, cv2.COLOR_BGR2RGB)
                    pil_c = Image.fromarray(crgb)
                    crop_base64 = tensor_to_base64_image(pil_c)

                    raw = raw_transform(pil_c)
                    fft = compute_fft_magnitude(raw)
                    fft_base64 = fft_to_base64_image(fft)

        consistency = (
            f"Compromised · {res.get('suspicious_frames_count', 0)} frame(s) exceeded threshold"
            if res.get("suspicious_frames_count", 0) > 0
            else "Passed · All sampled frames within authentic parameters"
        )

        return JSONResponse({
            "status": "success",
            "verdict": res["verdict"],
            "confidence": res.get("confidence", "High"),
            "risk_score": round(float(res.get("risk_score", res["mean_score"])) * 100.0, 2),
            "mean_score": round(float(res["mean_score"]), 4),
            "peak_anomaly": {
                "probability": round(float(res.get("peak_score", res["mean_score"])) * 100.0, 2),
                "frame": res.get("peak_frame", 1),
            },
            "temporal_consistency": consistency,
            "per_frame_scores": chart_data,
            "num_frames_analyzed": res["num_frames_analyzed"],
            "num_faces_detected": res["num_faces_detected"],
            "processing_fps": fps,
            "crop_base64": crop_base64,
            "fft_base64": fft_base64,
            "best_bbox": best_bbox,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


# Mount Frontend static files
FRONTEND_DIR = PROJECT_ROOT / "Frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    print(f"Starting DeepTruth Forensic Server on http://0.0.0.0:7860 (CUDA: {torch.cuda.is_available()})")
    uvicorn.run("src.server:app", host="0.0.0.0", port=7860, reload=False)
