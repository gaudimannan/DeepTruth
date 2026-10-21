import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import torch
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Tuple
from tqdm import tqdm
from torchvision import transforms
from PIL import Image
import numpy as np

from src.detection.detect_faces import FaceDetector
from src.classification.model import DeepfakeDetector, compute_fft_magnitude


class VideoPredictor:
    """Predicts whether a video is a deepfake or real."""

    def __init__(self, classifier_checkpoint: str, detector_model: str = 'yolo11n.pt',
                 device: str = None, frame_interval: int = 10, image_size: int = 224,
                 conf_threshold: float = 0.25):
        """
        Initializes the VideoPredictor.

        Args:
            classifier_checkpoint: Path to the trained DeepfakeDetector checkpoint.
            detector_model: Path or name of the YOLO model for face detection.
            device: 'cuda' or 'cpu'. If None, autodetected.
            frame_interval: Analyze one frame every `frame_interval` frames.
            image_size: Size to resize face crops to.
            conf_threshold: Confidence threshold for face detection.
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.frame_interval = frame_interval
        self.image_size = image_size

        # Load detector
        self.detector = FaceDetector(model_name=detector_model, conf_threshold=conf_threshold, device=self.device)

        # Load classifier
        self.classifier = DeepfakeDetector()
        if os.path.exists(classifier_checkpoint):
            state = torch.load(classifier_checkpoint, map_location=self.device, weights_only=True)
            self.classifier.load_state_dict(state)
        else:
            print(f"Warning: Checkpoint not found at {classifier_checkpoint}. Using randomly initialized model.")

        self.classifier.to(self.device)
        self.classifier.eval()

        # Transforms matching val/test in dataset.py
        self.raw_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ])
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def predict(self, video_path: str) -> Dict[str, Any]:
        """
        Runs prediction on a video.

        Args:
            video_path: Path to the video file.

        Returns:
            Dictionary with prediction results.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        frame_idx = 0
        per_frame_scores: List[Tuple[int, float]] = []
        num_faces_detected = 0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        pbar = tqdm(total=total_frames, desc="Processing video frames")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % self.frame_interval == 0:
                # detect_image expects BGR numpy (which cv2 provides)
                detections = self.detector.detect_image(frame)

                for det in detections:
                    crop_bgr = det['crop']
                    if crop_bgr.size == 0:
                        continue

                    num_faces_detected += 1

                    # Convert crop to PIL RGB for transforms
                    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(crop_rgb)

                    # Raw tensor in [0,1] for FFT, then normalize for RGB branch
                    raw_tensor = self.raw_transform(pil_img)           # (3, 224, 224)
                    fft_tensor = compute_fft_magnitude(raw_tensor)     # (1, 224, 224)
                    rgb_tensor = self.normalize(raw_tensor)             # (3, 224, 224)

                    rgb_batch = rgb_tensor.unsqueeze(0).to(self.device)
                    fft_batch = fft_tensor.unsqueeze(0).to(self.device)

                    with torch.no_grad():
                        prob = self.classifier.predict_proba(rgb_batch, fft_batch).item()

                    per_frame_scores.append((frame_idx, prob))

            frame_idx += 1
            pbar.update(1)

        cap.release()
        pbar.close()

        num_frames_analyzed = len(per_frame_scores)
        mean_score = float(np.mean([s for _, s in per_frame_scores])) if num_frames_analyzed > 0 else 0.0
        verdict = 'FAKE' if mean_score >= 0.5 else 'REAL'

        return {
            'verdict': verdict,
            'mean_score': mean_score,
            'per_frame_scores': per_frame_scores,
            'num_frames_analyzed': num_frames_analyzed,
            'num_faces_detected': num_faces_detected,
        }

    def _save_score_plot(self, per_frame_scores: List[Tuple[int, float]],
                         output_path: str, verdict: str, mean_score: float):
        """Saves a plot of fake scores over time."""
        if not per_frame_scores:
            print("No frames analyzed, cannot save plot.")
            return

        frames, scores = zip(*per_frame_scores)

        plt.figure(figsize=(10, 5))
        plt.plot(frames, scores, marker='o', linestyle='-', color='b', label='Fake Score')
        plt.axhline(y=0.5, color='r', linestyle='--', label='Threshold (0.5)')

        plt.ylim(0, 1)
        plt.xlabel('Frame Index')
        plt.ylabel('Fake Probability')
        plt.title(f'Video Deepfake Score\nVerdict: {verdict} (Mean Score: {mean_score:.4f})')
        plt.legend()
        plt.grid(True)

        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        plt.savefig(output_path)
        plt.close()
        print(f"Saved score plot to {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Predict deepfake on a video")
    parser.add_argument('--video', type=str, required=True, help="Path to video file")
    parser.add_argument('--checkpoint', type=str, default="models/classifier_best.pt",
                        help="Path to classifier checkpoint")
    parser.add_argument('--frame_interval', type=int, default=10,
                        help="Analyze one frame every N frames")
    parser.add_argument('--output_dir', type=str, default="reports/",
                        help="Directory to save output plots")

    args = parser.parse_args()

    try:
        predictor = VideoPredictor(
            classifier_checkpoint=args.checkpoint,
            frame_interval=args.frame_interval,
        )

        results = predictor.predict(args.video)

        print("\n=== Prediction Results ===")
        print(f"Video: {args.video}")
        print(f"Verdict: {results['verdict']}")
        print(f"Mean Fake Score: {results['mean_score']:.4f}")
        print(f"Frames Analyzed: {results['num_frames_analyzed']}")
        print(f"Faces Detected: {results['num_faces_detected']}")

        video_name = os.path.splitext(os.path.basename(args.video))[0]
        plot_path = os.path.join(args.output_dir, f"{video_name}_scores.png")
        predictor._save_score_plot(
            results['per_frame_scores'], plot_path,
            results['verdict'], results['mean_score']
        )

    except Exception as e:
        print(f"Error predicting video: {e}")
        import traceback
        traceback.print_exc()
