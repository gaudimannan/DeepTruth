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
            if isinstance(state, dict) and 'model_state_dict' in state:
                self.classifier.load_state_dict(state['model_state_dict'])
            else:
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

        while cap.grab():
            if frame_idx % self.frame_interval == 0:
                ret, frame = cap.retrieve()
                if not ret:
                    break

                # detect_image expects BGR numpy (which cv2 provides)
                detections = self.detector.detect_image(frame)

                rgb_tensors = []
                fft_tensors = []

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

                    rgb_tensors.append(rgb_tensor)
                    fft_tensors.append(fft_tensor)

                if rgb_tensors:
                    rgb_batch = torch.stack(rgb_tensors).to(self.device)
                    fft_batch = torch.stack(fft_tensors).to(self.device)

                    with torch.no_grad():
                        probs = self.classifier.predict_proba(rgb_batch, fft_batch).squeeze(1).cpu().tolist()
                        if isinstance(probs, float):
                            probs = [probs]

                    for prob in probs:
                        per_frame_scores.append((frame_idx, float(prob)))

            frame_idx += 1
            pbar.update(1)

        cap.release()
        pbar.close()

        num_frames_analyzed = len(per_frame_scores)
        if num_frames_analyzed > 0:
            scores_only = [s for _, s in per_frame_scores]
            mean_score = float(np.mean(scores_only))
            peak_score = float(np.max(scores_only))
            peak_frame = per_frame_scores[int(np.argmax(scores_only))][0]
            
            # Robust Top-K pooling (top 15% highest fake scores to catch intermittent manipulations)
            k = max(1, int(np.ceil(num_frames_analyzed * 0.15)))
            top_k_scores = sorted(scores_only, reverse=True)[:k]
            top_k_score = float(np.mean(top_k_scores))
            
            # Combined risk score balancing global trend and local spikes
            risk_score = 0.5 * mean_score + 0.5 * top_k_score
            suspicious_count = sum(1 for s in scores_only if s >= 0.5)
            
            if risk_score >= 0.50 or (peak_score >= 0.85 and top_k_score >= 0.60):
                verdict = 'FAKE'
            elif risk_score >= 0.35 or peak_score >= 0.75:
                verdict = 'SUSPICIOUS'
            else:
                verdict = 'REAL'

            # Confidence level
            if risk_score >= 0.80 or risk_score <= 0.15:
                confidence = 'High'
            elif risk_score >= 0.65 or risk_score <= 0.30:
                confidence = 'Moderate'
            else:
                confidence = 'Borderline / Uncertain'
        else:
            mean_score = 0.0
            peak_score = 0.0
            peak_frame = None
            top_k_score = 0.0
            risk_score = 0.0
            suspicious_count = 0
            verdict = 'NO_FACE_DETECTED'
            confidence = 'N/A'

        return {
            'verdict': verdict,
            'confidence': confidence,
            'risk_score': risk_score,
            'mean_score': mean_score,
            'peak_score': peak_score,
            'peak_frame': peak_frame,
            'top_k_score': top_k_score,
            'suspicious_frames_count': suspicious_count,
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

        fig, ax = plt.subplots(figsize=(10, 5), facecolor="#111827")
        ax.set_facecolor("#111827")
        ax.plot(frames, scores, marker='o', linestyle='-', color='#67e8f9',
                linewidth=2, markersize=5, label='Fake probability')
        
        # Highlight suspicious frames (score >= 0.5) in coral/red
        suspicious = [(f, s) for f, s in per_frame_scores if s >= 0.5]
        if suspicious:
            sf, ss = zip(*suspicious)
            ax.scatter(sf, ss, color='#fb7185', s=70, zorder=5, label='High risk (>0.5)')

        ax.axhline(y=0.5, color='#fb7185', linestyle='--', linewidth=1.5,
                   label='Decision threshold (0.5)')
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel('Frame index', color='#cbd5e1')
        ax.set_ylabel('P(fake)', color='#cbd5e1')
        ax.set_title(f"Deepfake Assessment: {verdict} · Mean P(fake): {mean_score:.3f}",
                     color='#f8fafc', pad=14, fontsize=13, weight='bold')
        ax.tick_params(colors='#94a3b8')
        ax.grid(True, color='#334155', alpha=0.65)
        for spine in ax.spines.values():
            spine.set_color('#334155')
        ax.legend(frameon=False, labelcolor='#cbd5e1')

        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        fig.savefig(output_path, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved score plot to {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Predict deepfake on a video")
    parser.add_argument('--video', type=str, required=True, help="Path to video file")
    default_ckpt = "models/classifier_v2.pt" if os.path.exists("models/classifier_v2.pt") else "models/classifier_best.pt"
    parser.add_argument('--checkpoint', type=str, default=default_ckpt,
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
