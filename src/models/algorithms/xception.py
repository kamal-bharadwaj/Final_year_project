"""
Xception Classifier for Sign Language Recognition

Reference: Sadik et al. [15] - "Deep CNN-based Bengali Sign Language 
           Recognition using InceptionV3 and Xception models" (2024)
Reported:  99.5% accuracy on Bengali SL dataset

Architecture:
    - Xception backbone with depthwise separable convolutions
    - Uses timm library for pretrained weights
    - Custom classification head for ASL classes
    
Note: If timm is not installed, falls back to a custom implementation
      using depthwise separable convolutions.
"""

import torch
import torch.nn as nn
from typing import Tuple

from src.models.base_model import BaseModel
from src.models.algorithm_registry import AlgorithmRegistry


class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution block"""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=3,
            stride=stride, padding=1, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class XceptionBlock(nn.Module):
    """Xception middle flow block with residual connection"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(channels, channels)
        self.conv2 = DepthwiseSeparableConv(channels, channels)
        self.conv3 = DepthwiseSeparableConv(channels, channels)
    
    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return x + residual


@AlgorithmRegistry.register('xception')
class XceptionClassifier(BaseModel):
    """
    Xception with depthwise separable convolutions for ASL recognition.
    
    Uses the Xception architecture known for its efficient use of
    depthwise separable convolutions, achieving 99.5% on Bengali SL.
    
    Args:
        num_classes: Number of output classes (default: 29)
        dropout: Dropout rate (default: 0.4)
        pretrained: Use pretrained weights if available (default: True)
    """
    
    def __init__(self, num_classes: int = 29, dropout: float = 0.4,
                 pretrained: bool = True, **kwargs):
        super().__init__(num_classes=num_classes)
        
        self._use_timm = False
        
        # Try to use timm for pretrained Xception
        try:
            import timm
            self.backbone = timm.create_model(
                'xception', pretrained=pretrained, num_classes=0
            )
            feature_dim = self.backbone.num_features
            self._use_timm = True
        except (ImportError, Exception):
            # Fallback: build custom Xception-like architecture
            self.backbone = self._build_custom_xception()
            feature_dim = 2048
        
        # Classification head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(512, num_classes)
        )
    
    def _build_custom_xception(self) -> nn.Module:
        """Build a custom Xception-like network as fallback"""
        layers = nn.Sequential(
            # Entry flow
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Depthwise separable blocks
            DepthwiseSeparableConv(64, 128, stride=2),
            DepthwiseSeparableConv(128, 256, stride=2),
            DepthwiseSeparableConv(256, 728, stride=2),
            
            # Middle flow (repeated blocks)
            XceptionBlock(728),
            XceptionBlock(728),
            XceptionBlock(728),
            XceptionBlock(728),
            
            # Exit flow
            DepthwiseSeparableConv(728, 1024, stride=2),
            DepthwiseSeparableConv(1024, 1536),
            DepthwiseSeparableConv(1536, 2048),
        )
        return layers
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, 3, 299, 299)
        
        Returns:
            Logits of shape (batch, num_classes)
        """
        if self._use_timm:
            features = self.backbone(x)  # (batch, feature_dim)
        else:
            features = self.backbone(x)
            features = self.avgpool(features)
            features = features.view(features.size(0), -1)
        
        return self.classifier(features)
    
    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    @staticmethod
    def get_name() -> str:
        return "Xception"
    
    @staticmethod
    def get_input_type() -> str:
        return "image"
    
    @staticmethod
    def get_input_size() -> Tuple[int, int]:
        return (299, 299)
    
    @staticmethod
    def get_author_reference() -> str:
        return "Sadik et al. [15]"
    
    @staticmethod
    def get_description() -> str:
        return ("Xception with depthwise separable convolutions. "
                "Most parameter-efficient CNN architecture. "
                "Reported 99.5% on Bengali SL.")
