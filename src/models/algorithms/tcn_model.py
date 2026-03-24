"""
Temporal Convolutional Network (TCN) for Sign Language Recognition

Reference: Alyami et al. [17] - "Pose-based Arabic SLR using keypoints 
           and transformer models" (2024)
Reported:  78% accuracy (TCN variant) on Arabic SL keypoint dataset

Architecture:
    - Dilated causal convolutions for temporal modeling
    - Residual connections for gradient flow
    - More efficient than LSTM for fixed-length sequences
    - Parallelizable — faster training than recurrent models
"""

import torch
import torch.nn as nn
from typing import Tuple

from src.models.base_model import BaseModel
from src.models.algorithm_registry import AlgorithmRegistry


class TemporalBlock(nn.Module):
    """Single TCN block with dilated causal convolutions"""
    
    def __init__(self, in_channels, out_channels, kernel_size, dilation, 
                 dropout=0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=padding, dilation=dilation
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size,
            padding=padding, dilation=dilation
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU(inplace=True)
        
        # Residual connection (adjust channels if needed)
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels else None
        )
        
        self.padding = padding
    
    def forward(self, x):
        """x: (batch, channels, seq_len)"""
        residual = x
        
        # First conv block
        out = self.conv1(x)
        out = out[:, :, :x.size(2)]  # Causal: remove future padding
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        
        # Second conv block
        out = self.conv2(out)
        out = out[:, :, :x.size(2)]  # Causal
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout(out)
        
        # Residual
        if self.downsample is not None:
            residual = self.downsample(residual)
        
        return self.relu(out + residual)


@AlgorithmRegistry.register('tcn')
class TCNModel(BaseModel):
    """
    Temporal Convolutional Network for ASL recognition.
    
    Uses dilated causal convolutions with exponentially growing
    dilation factors to capture temporal patterns efficiently.
    More parallelizable than LSTM — faster training.
    
    Args:
        num_classes: Number of output classes (default: 29)
        num_channels: List of channel sizes per block (default: [64, 128, 256])
        kernel_size: Convolution kernel size (default: 3)
        dropout: Dropout rate (default: 0.2)
    """
    
    def __init__(self, num_classes: int = 29, 
                 num_channels: list = None,
                 kernel_size: int = 3, dropout: float = 0.2, **kwargs):
        super().__init__(num_classes=num_classes)
        
        if num_channels is None:
            num_channels = [64, 128, 256]
        
        # Lightweight CNN for image feature extraction
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        input_channels = 128
        
        # Build TCN layers with exponentially growing dilation
        layers = []
        for i, out_channels in enumerate(num_channels):
            dilation = 2 ** i
            layers.append(
                TemporalBlock(
                    input_channels, out_channels, kernel_size,
                    dilation=dilation, dropout=dropout
                )
            )
            input_channels = out_channels
        
        self.tcn = nn.Sequential(*layers)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_channels[-1], 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        batch_size = x.size(0)
        
        if len(x.shape) == 4:
            # Single image: (B, C, H, W)
            features = self.image_encoder(x)
            features = features.view(batch_size, -1)  # (B, 128)
            features = features.unsqueeze(2)  # (B, 128, 1) for Conv1d
        elif len(x.shape) == 5:
            # Sequence: (B, T, C, H, W)
            seq_len = x.size(1)
            x_flat = x.view(batch_size * seq_len, *x.shape[2:])
            feat = self.image_encoder(x_flat)
            feat = feat.view(batch_size, seq_len, -1)  # (B, T, 128)
            features = feat.transpose(1, 2)  # (B, 128, T) for Conv1d
        else:
            # Already feature vectors: (B, T, F) or (B, F)
            if len(x.shape) == 2:
                x = x.unsqueeze(2)  # (B, F, 1)
            else:
                features = x.transpose(1, 2)  # (B, F, T)
        
        # Apply TCN
        tcn_out = self.tcn(features)  # (B, channels[-1], T)
        
        # Global average pooling over time
        pooled = tcn_out.mean(dim=2)  # (B, channels[-1])
        
        return self.classifier(pooled)
    
    @staticmethod
    def get_name() -> str:
        return "TCN"
    
    @staticmethod
    def get_input_type() -> str:
        return "image"
    
    @staticmethod
    def get_input_size() -> Tuple[int, int]:
        return (224, 224)
    
    @staticmethod
    def get_author_reference() -> str:
        return "Alyami et al. [17]"
    
    @staticmethod
    def get_description() -> str:
        return ("Temporal Convolutional Network with dilated causal convolutions. "
                "More parallelizable than LSTM — faster training. "
                "Based on Arabic SL pose-based recognition.")
