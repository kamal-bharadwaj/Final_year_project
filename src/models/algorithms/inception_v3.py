"""
InceptionV3 Classifier for Sign Language Recognition

Reference: Sadik et al. [15] - "Deep CNN-based Bengali Sign Language 
           Recognition using InceptionV3 and Xception models" (2024)
Reported:  97% accuracy on Bengali SL dataset

Architecture:
    - Pretrained InceptionV3 backbone (ImageNet)
    - Custom classification head for ASL classes
    - Global average pooling → Dropout → FC layers
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Tuple

from src.models.base_model import BaseModel
from src.models.algorithm_registry import AlgorithmRegistry


@AlgorithmRegistry.register('inception_v3')
class InceptionV3Classifier(BaseModel):
    """
    InceptionV3 with modified classifier head for ASL recognition.
    
    Uses pretrained InceptionV3 as feature extractor with a custom
    fully connected classification head.
    
    Args:
        num_classes: Number of output classes (default: 29)
        dropout: Dropout rate (default: 0.5)
        pretrained: Use ImageNet pretrained weights (default: True)
    """
    
    def __init__(self, num_classes: int = 29, dropout: float = 0.5, 
                 pretrained: bool = True, **kwargs):
        super().__init__(num_classes=num_classes)
        
        # Load pretrained InceptionV3
        weights = models.Inception_V3_Weights.DEFAULT if pretrained else None
        self.backbone = models.inception_v3(weights=weights)
        
        # Replace the final classifier
        in_features = self.backbone.fc.in_features  # 2048
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(512, num_classes)
        )
        
        # Also replace aux classifier if it exists
        if self.backbone.AuxLogits is not None:
            in_features_aux = self.backbone.AuxLogits.fc.in_features
            self.backbone.AuxLogits.fc = nn.Linear(in_features_aux, num_classes)
        
        self._dropout = dropout
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, 3, 299, 299)
        
        Returns:
            Logits of shape (batch, num_classes)
        """
        if self.training:
            # InceptionV3 returns (output, aux_output) during training
            outputs = self.backbone(x)
            if isinstance(outputs, tuple):
                return outputs[0]  # Main output only
            return outputs
        else:
            self.backbone.eval()
            return self.backbone(x)
    
    def freeze_backbone(self):
        """Freeze all InceptionV3 layers except the classifier"""
        for name, param in self.backbone.named_parameters():
            if 'fc' not in name:
                param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze all layers"""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    @staticmethod
    def get_name() -> str:
        return "InceptionV3"
    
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
        return ("Pretrained InceptionV3 with custom FC head. "
                "Uses inception modules for multi-scale feature extraction. "
                "Reported 97% on Bengali SL.")
