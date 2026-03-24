"""
VGG19 Classifier for Sign Language Recognition

Reference: Zhou et al. [1] - Hybrid ML-DL approach using CNNs 
           (VGG19, ResNet-50) for Kazakh Sign Language (2025)
Reported:  85% accuracy on Kazakh SL dataset

Architecture:
    - Pretrained VGG19 convolutional feature extractor
    - Custom FC classifier (4096 → 1024 → num_classes)
    - Classic deep CNN baseline for comparison
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Tuple

from src.models.base_model import BaseModel
from src.models.algorithm_registry import AlgorithmRegistry


@AlgorithmRegistry.register('vgg19')
class VGG19Classifier(BaseModel):
    """
    VGG19 with modified classification head for ASL recognition.
    
    Classic deep CNN architecture used as a baseline comparison.
    Heavier model (143M params) but strong feature extraction.
    
    Args:
        num_classes: Number of output classes (default: 29)
        dropout: Dropout rate (default: 0.5)
        pretrained: Use ImageNet pretrained weights (default: True)
    """
    
    def __init__(self, num_classes: int = 29, dropout: float = 0.5,
                 pretrained: bool = True, **kwargs):
        super().__init__(num_classes=num_classes)
        
        # VGG19 backbone
        weights = models.VGG19_Weights.DEFAULT if pretrained else None
        vgg = models.vgg19(weights=weights)
        
        # Keep convolutional features
        self.features = vgg.features
        self.avgpool = vgg.avgpool
        
        # Custom classifier
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(4096, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(1024, num_classes)
        )
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, 3, 224, 224)
        
        Returns:
            Logits of shape (batch, num_classes)
        """
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
    
    def freeze_backbone(self):
        for param in self.features.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        for param in self.features.parameters():
            param.requires_grad = True
    
    @staticmethod
    def get_name() -> str:
        return "VGG19"
    
    @staticmethod
    def get_input_type() -> str:
        return "image"
    
    @staticmethod
    def get_input_size() -> Tuple[int, int]:
        return (224, 224)
    
    @staticmethod
    def get_author_reference() -> str:
        return "Zhou et al. [1]"
    
    @staticmethod
    def get_description() -> str:
        return ("Classic VGG19 deep CNN with custom FC classifier. "
                "Largest model (~143M params), strong baseline. "
                "Based on Kazakh SL recognition study.")
