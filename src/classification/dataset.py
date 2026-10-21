import os
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

try:
    from .model import compute_fft_magnitude
except ImportError:
    from src.classification.model import compute_fft_magnitude

class DeepfakeDataset(Dataset):
    """
    Dataset for deepfake detection, handling RGB images and generating FFT features.
    """
    def __init__(self, root_dir: str, split: str = 'train', image_size: int = 224):
        """
        Args:
            root_dir: Directory with all the images.
            split: Split to load ('train', 'val', or 'test').
            image_size: Target image size.
        """
        self.root_dir = Path(root_dir) / split
        self.split = split
        self.image_size = image_size
        
        # Collect paths and labels
        self.samples = []
        
        # Class mapping: real=0, fake=1
        classes = {'real': 0, 'fake': 1}
        
        for cls_name, label in classes.items():
            cls_dir = self.root_dir / cls_name
            if cls_dir.exists():
                for img_path in cls_dir.glob('*.*'):
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                        self.samples.append((str(img_path), label))

        # Base transformations
        if self.split == 'train':
            self.transform = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
                transforms.RandomResizedCrop(self.image_size, scale=(0.8, 1.0)),
                transforms.ToTensor()
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor()
            ])
            
        # Normalization for RGB
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        img_path, label = self.samples[idx]
        
        try:
            # Load image
            img = Image.open(img_path).convert('RGB')
            
            # Apply base transforms (augmentation + ToTensor)
            tensor_img = self.transform(img)
            
            # Compute FFT on [0, 1] range tensor BEFORE ImageNet normalization
            fft_tensor = compute_fft_magnitude(tensor_img)
            
            # Normalize RGB for the network
            rgb_tensor = self.normalize(tensor_img)
            
            return rgb_tensor, fft_tensor, label
            
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image for both RGB and FFT with label 0
            black_rgb = torch.zeros((3, self.image_size, self.image_size))
            black_rgb = self.normalize(black_rgb)
            black_fft = torch.zeros((1, self.image_size, self.image_size))
            return black_rgb, black_fft, 0
