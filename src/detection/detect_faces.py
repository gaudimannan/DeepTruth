import argparse
import os
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Union, List, Dict, Any
from ultralytics import YOLO

class FaceDetector:
    """
    Face detector using YOLO11n.
    Uses 'person' class detection and crops upper 40% as a face approximation.
    Note: A face-specific YOLO model can be swapped in for better accuracy.
    """
    def __init__(self, model_name: str = 'yolo11n.pt', conf_threshold: float = 0.25, device: str = None):
        """
        Initializes the FaceDetector.

        Args:
            model_name (str): Name of the YOLO model to load.
            conf_threshold (float): Confidence threshold for detections.
            device (str): Device to run the model on ('cpu', 'cuda', etc.).
        """
        self.conf_threshold = conf_threshold
        try:
            self.model = YOLO(model_name)
            if device:
                self.model.to(device)
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model '{model_name}': {e}")

    def _load_image(self, image: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
        """
        Loads an image into a BGR numpy array.

        Args:
            image: Image path, numpy array, or PIL Image.

        Returns:
            np.ndarray: BGR image.
        """
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image))
            if img is None:
                raise ValueError(f"Could not read image from path: {image}")
            return img
        elif isinstance(image, np.ndarray):
            # Assume BGR if it's 3-channel
            if len(image.shape) == 3 and image.shape[2] == 3:
                return image
            elif len(image.shape) == 2: # Grayscale
                return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            else:
                raise ValueError(f"Unsupported image array shape: {image.shape}")
        elif isinstance(image, Image.Image):
            # PIL is RGB, convert to BGR
            img_np = np.array(image.convert('RGB'))
            return cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

    def detect_image(self, image: Union[str, Path, np.ndarray, Image.Image]) -> List[Dict[str, Any]]:
        """
        Detects faces in an image.

        Args:
            image: Image path, numpy array, or PIL Image.

        Returns:
            List[Dict]: List of dictionaries containing 'crop', 'bbox', and 'confidence'.
        """
        try:
            img_bgr = self._load_image(image)
        except Exception as e:
            print(f"Error loading image: {e}")
            return []

        h, w = img_bgr.shape[:2]
        # Class 0 is 'person' in COCO.
        results = self.model(img_bgr, conf=self.conf_threshold, classes=[0], verbose=False)
        
        detections = []
        if results and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                # box.xyxy[0] has [x1, y1, x2, y2]
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0].cpu().numpy())
                
                # Ensure coordinates are within image bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                box_w = x2 - x1
                box_h = y2 - y1
                if box_w <= 0 or box_h <= 0:
                    continue

                # Refined face region: centered square-aspect crop of the head
                # A human head occupies the upper ~38% of the person box and is centered horizontally.
                head_h = max(16, int(0.38 * box_h))
                head_w = max(16, min(int(box_w * 0.75), int(head_h * 1.05)))
                cx = (x1 + x2) // 2
                
                fx1 = max(0, cx - head_w // 2)
                fx2 = min(w, cx + head_w // 2)
                fy1 = max(0, y1)
                fy2 = min(h, y1 + head_h)
                
                if fy2 > fy1 and fx2 > fx1:
                    crop = img_bgr[fy1:fy2, fx1:fx2].copy()
                    detections.append({
                        'crop': crop,
                        'bbox': (fx1, fy1, fx2, fy2),
                        'confidence': conf
                    })
        
        # If no faces detected, return the whole image as a single crop
        if not detections:
            detections.append({
                'crop': img_bgr.copy(),
                'bbox': (0, 0, w, h),
                'confidence': 1.0
            })
            
        return detections

    def detect_video(self, video_path: Union[str, Path], frame_interval: int = 10) -> List[Dict[str, Any]]:
        """
        Detects faces in a video by sampling frames.

        Args:
            video_path: Path to the video file.
            frame_interval: Interval to sample frames.

        Returns:
            List[Dict]: List of dictionaries containing 'frame_idx', 'crop', 'bbox', and 'confidence'.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Error: Could not open video file {video_path}")
            return []

        detections = []
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_idx % frame_interval == 0:
                frame_detections = self.detect_image(frame)
                for det in frame_detections:
                    det['frame_idx'] = frame_idx
                    detections.append(det)
                    
            frame_idx += 1
            
        cap.release()
        return detections

def main():
    parser = argparse.ArgumentParser(description="Detect faces in image or video using YOLO11n")
    parser.add_argument('--input', type=str, required=True, help="Path to input image or video")
    parser.add_argument('--output_dir', type=str, default='output_crops/', help="Directory to save output crops")
    parser.add_argument('--frame_interval', type=int, default=10, help="Frame interval for video sampling")
    parser.add_argument('--conf', type=float, default=0.25, help="Confidence threshold")
    
    args = parser.parse_args()
    
    detector = FaceDetector(conf_threshold=args.conf)
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not input_path.exists():
        print(f"Error: Input path '{input_path}' does not exist.")
        return

    # Basic check for video vs image extensions
    video_exts = {'.mp4', '.avi', '.mov', '.mkv'}
    is_video = input_path.suffix.lower() in video_exts
    
    if is_video:
        print(f"Processing video: {input_path}")
        detections = detector.detect_video(input_path, frame_interval=args.frame_interval)
        for i, det in enumerate(detections):
            crop = det['crop']
            frame_idx = det['frame_idx']
            out_path = output_dir / f"{input_path.stem}_frame{frame_idx}_det{i}.jpg"
            cv2.imwrite(str(out_path), crop)
            print(f"Saved {out_path} (Conf: {det['confidence']:.2f})")
    else:
        print(f"Processing image: {input_path}")
        detections = detector.detect_image(input_path)
        for i, det in enumerate(detections):
            crop = det['crop']
            out_path = output_dir / f"{input_path.stem}_det{i}.jpg"
            cv2.imwrite(str(out_path), crop)
            print(f"Saved {out_path} (Conf: {det['confidence']:.2f})")
            
if __name__ == '__main__':
    main()
