"""
Gradio demo app for deepfake detection.
Image tab: upload image → detect face → draw bounding box → show fake probability.
Video tab: upload video → run pipeline → show score plot + verdict.
Reuses src/detection and src/classification modules.
"""
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import torch
import numpy as np
import tempfile
import gradio as gr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from src.detection.detect_faces import FaceDetector
from src.classification.model import DeepfakeDetector, compute_fft_magnitude
from src.video.predict_video import VideoPredictor


# --- Globals (loaded once) ---
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "classifier_best.pt"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Lazy-loaded singletons
_detector = None
_classifier = None
_video_predictor = None


def get_detector():
    global _detector
    if _detector is None:
        _detector = FaceDetector(model_name='yolo11n.pt', conf_threshold=0.25, device=DEVICE)
    return _detector


def get_classifier():
    global _classifier
    if _classifier is None:
        _classifier = DeepfakeDetector()
        if CHECKPOINT_PATH.exists():
            state = torch.load(str(CHECKPOINT_PATH), map_location=DEVICE, weights_only=True)
            _classifier.load_state_dict(state)
        else:
            print(f"Warning: No checkpoint at {CHECKPOINT_PATH}, using random weights.")
        _classifier.to(DEVICE)
        _classifier.eval()
    return _classifier


def get_video_predictor():
    global _video_predictor
    if _video_predictor is None:
        _video_predictor = VideoPredictor(
            classifier_checkpoint=str(CHECKPOINT_PATH),
            device=DEVICE,
            frame_interval=10,
        )
    return _video_predictor


# Transforms matching val/test pipeline
raw_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)


def predict_image(input_image):
    """
    Takes an uploaded image, detects faces, classifies each, and returns
    annotated image + text result.
    """
    if input_image is None:
        return None, "Please upload an image."

    # Convert to PIL if numpy
    if isinstance(input_image, np.ndarray):
        pil_image = Image.fromarray(input_image)
    else:
        pil_image = input_image

    # Convert to BGR numpy for detector
    img_bgr = cv2.cvtColor(np.array(pil_image.convert('RGB')), cv2.COLOR_RGB2BGR)

    detector = get_detector()
    classifier = get_classifier()

    detections = detector.detect_image(img_bgr)

    # Draw on a copy of the original
    annotated = pil_image.copy().convert('RGB')
    draw = ImageDraw.Draw(annotated)

    results_text = []
    for i, det in enumerate(detections):
        crop_bgr = det['crop']
        bbox = det['bbox']
        x1, y1, x2, y2 = bbox

        # Prepare crop for classifier
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        crop_pil = Image.fromarray(crop_rgb)

        raw_tensor = raw_transform(crop_pil)
        fft_tensor = compute_fft_magnitude(raw_tensor)
        rgb_tensor = normalize(raw_tensor)

        rgb_batch = rgb_tensor.unsqueeze(0).to(DEVICE)
        fft_batch = fft_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            prob = classifier.predict_proba(rgb_batch, fft_batch).item()

        verdict = "FAKE" if prob >= 0.5 else "REAL"
        color = (255, 0, 0) if prob >= 0.5 else (0, 200, 0)

        # Draw bounding box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"{verdict} ({prob:.1%})"
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except (IOError, OSError):
            font = ImageFont.load_default()
        draw.text((x1, max(0, y1 - 20)), label, fill=color, font=font)

        results_text.append(f"Face {i+1}: {verdict} (P(fake)={prob:.4f})")

    summary = "\n".join(results_text) if results_text else "No faces detected."
    return annotated, summary


def predict_video(input_video):
    """
    Takes an uploaded video, runs the full pipeline, and returns
    score plot image + text result.
    """
    if input_video is None:
        return None, "Please upload a video."

    predictor = get_video_predictor()
    results = predictor.predict(input_video)

    # Generate score plot
    if results['per_frame_scores']:
        frames, scores = zip(*results['per_frame_scores'])

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(frames, scores, marker='o', linestyle='-', color='b', label='Fake Score')
        ax.axhline(y=0.5, color='r', linestyle='--', label='Threshold (0.5)')
        ax.set_ylim(0, 1)
        ax.set_xlabel('Frame Index')
        ax.set_ylabel('Fake Probability')
        ax.set_title(f"Verdict: {results['verdict']} (Mean Score: {results['mean_score']:.4f})")
        ax.legend()
        ax.grid(True)

        # Save to temp file
        plot_path = tempfile.mktemp(suffix='.png')
        fig.savefig(plot_path, bbox_inches='tight')
        plt.close(fig)
        plot_image = Image.open(plot_path)
    else:
        plot_image = None

    summary = (
        f"Verdict: {results['verdict']}\n"
        f"Mean Fake Score: {results['mean_score']:.4f}\n"
        f"Frames Analyzed: {results['num_frames_analyzed']}\n"
        f"Faces Detected: {results['num_faces_detected']}"
    )

    return plot_image, summary


def build_app():
    """Build and return the Gradio app."""
    with gr.Blocks(title="Deepfake Detector", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🔍 Multimodal Deepfake Detector\n"
            "Upload an **image** or **video** to check if it contains deepfake content.\n"
            "Uses YOLO11n for face detection and a two-branch CNN (RGB + FFT) for classification."
        )

        with gr.Tab("🖼️ Image"):
            with gr.Row():
                with gr.Column():
                    img_input = gr.Image(type="numpy", label="Upload Image")
                    img_btn = gr.Button("Analyze Image", variant="primary")
                with gr.Column():
                    img_output = gr.Image(label="Annotated Result")
                    img_text = gr.Textbox(label="Detection Results", lines=5)

            img_btn.click(fn=predict_image, inputs=img_input, outputs=[img_output, img_text])

        with gr.Tab("🎬 Video"):
            with gr.Row():
                with gr.Column():
                    vid_input = gr.Video(label="Upload Video")
                    vid_btn = gr.Button("Analyze Video", variant="primary")
                with gr.Column():
                    vid_output = gr.Image(label="Score Plot")
                    vid_text = gr.Textbox(label="Prediction Results", lines=5)

            vid_btn.click(fn=predict_video, inputs=vid_input, outputs=[vid_output, vid_text])

        gr.Markdown(
            "---\n"
            "**Architecture**: EfficientNet-B0 (RGB) + FFT CNN → Fusion Head\n"
            "**Detection**: YOLO11n person detector with face-region cropping"
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(share=False, server_name="0.0.0.0", server_port=7860)
