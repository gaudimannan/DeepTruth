import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

def compute_fft_magnitude(image_tensor: torch.Tensor) -> torch.Tensor:
    """
    Computes the 2D FFT magnitude spectrum of an image tensor.

    Args:
        image_tensor: Tensor of shape (B, 3, H, W) or (3, H, W) in [0, 1] range.

    Returns:
        Tensor of shape (B, 1, H, W) or (1, H, W) representing the normalized
        log-magnitude spectrum.
    """
    # Handle unbatched case
    is_batched = image_tensor.dim() == 4
    if not is_batched:
        image_tensor = image_tensor.unsqueeze(0)

    # Convert to grayscale (mean across channels)
    gray_tensor = image_tensor.mean(dim=1, keepdim=True)

    # Compute 2D FFT
    fft_tensor = torch.fft.fft2(gray_tensor)
    
    # Shift zero-frequency component to center
    fft_shifted = torch.fft.fftshift(fft_tensor, dim=(-2, -1))
    
    # Take magnitude and apply log1p (log(1 + x))
    magnitude = torch.log1p(torch.abs(fft_shifted))
    
    # Normalize to [0, 1] per-image
    B = magnitude.shape[0]
    mag_flat = magnitude.view(B, -1)
    mag_min = mag_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
    mag_max = mag_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
    
    # Avoid division by zero
    mag_norm = (magnitude - mag_min) / (mag_max - mag_min + 1e-8)
    
    if not is_batched:
        mag_norm = mag_norm.squeeze(0)
        
    return mag_norm

class DeepfakeDetector(nn.Module):
    """
    Two-branch model for deepfake detection using RGB and FFT features.
    """
    def __init__(self):
        super().__init__()
        
        # RGB Branch: EfficientNet-B0
        effnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        # Remove the final classification head
        self.rgb_branch = nn.Sequential(*list(effnet.children())[:-1]) # Outputs (B, 1280, 7, 7)
        self.rgb_pool = nn.AdaptiveAvgPool2d(1)
        
        # FFT Branch: 3 Conv blocks
        self.fft_branch = nn.Sequential(
            # Block 1: 1 -> 32
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 2: 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 3: 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.fft_pool = nn.AdaptiveAvgPool2d(1)
        
        # Fusion Head
        # 1280 (RGB) + 128 (FFT) = 1408
        self.fusion = nn.Sequential(
            nn.Linear(1408, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 1)
        )

    def forward(self, rgb: torch.Tensor, fft: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            rgb: RGB image tensor (B, 3, 224, 224)
            fft: FFT magnitude tensor (B, 1, 224, 224)
            
        Returns:
            Logits tensor (B, 1)
        """
        # RGB Features
        rgb_feat = self.rgb_branch(rgb)
        rgb_feat = self.rgb_pool(rgb_feat)
        rgb_feat = torch.flatten(rgb_feat, 1) # (B, 1280)
        
        # FFT Features
        fft_feat = self.fft_branch(fft)
        fft_feat = self.fft_pool(fft_feat)
        fft_feat = torch.flatten(fft_feat, 1) # (B, 128)
        
        # Fusion
        fused_feat = torch.cat((rgb_feat, fft_feat), dim=1) # (B, 1408)
        logits = self.fusion(fused_feat) # (B, 1)
        
        return logits

    def predict_proba(self, rgb: torch.Tensor, fft: torch.Tensor) -> torch.Tensor:
        """
        Predicts probabilities for the given inputs.
        
        Args:
            rgb: RGB image tensor
            fft: FFT magnitude tensor
            
        Returns:
            Probabilities in range [0, 1]
        """
        logits = self.forward(rgb, fft)
        return torch.sigmoid(logits)
