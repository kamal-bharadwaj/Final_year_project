"""
ResNet50 + LSTM Classifier for Sign Language Recognition

Reference: Zhou et al. [1] - Hybrid ML-DL approach using CNNs 
           (VGG19, ResNet-50) for Kazakh Sign Language (2025)
Reported:  85% accuracy on Kazakh SL dataset

Architecture:
    - Pretrained ResNet-50 feature extractor (2048-dim)
    - Bidirectional LSTM for temporal modeling
    - Classification head with dropout
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Tuple

from src.models.base_model import BaseModel
from src.models.algorithm_registry import AlgorithmRegistry


@AlgorithmRegistry.register('resnet50_lstm')
class ResNet50LSTM(BaseModel):
    """
    ResNet-50 feature extractor + Bidirectional LSTM classifier.
    
    Heavier than MobileNetV2 but potentially richer feature extraction
    due to ResNet's deeper residual network (2048-dim features vs 1280).
    
    Args:
        num_classes: Number of output classes (default: 29)
        lstm_hidden_size: LSTM hidden state size (default: 256)
        lstm_num_layers: Number of LSTM layers (default: 2)
        dropout: Dropout rate (default: 0.3)
        pretrained: Use ImageNet pretrained weights (default: True)
    """
    
    def __init__(self, num_classes: int = 29, lstm_hidden_size: int = 256,
                 lstm_num_layers: int = 2, dropout: float = 0.3,
                 pretrained: bool = True, **kwargs):
        super().__init__(num_classes=num_classes)
        
        # ResNet-50 backbone
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)
        
        # Remove final FC layer — keep everything else
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        feature_dim = 2048  # ResNet-50 output
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=dropout if lstm_num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Classification head
        lstm_output_size = lstm_hidden_size * 2  # bidirectional
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_output_size, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        batch_size = x.size(0)
        
        if len(x.shape) == 5:  # sequence: (B, T, C, H, W)
            seq_len = x.size(1)
            x = x.view(batch_size * seq_len, *x.shape[2:])
        else:
            seq_len = 1
        
        # Extract features
        features = self.features(x)  # (B*T, 2048, 1, 1)
        features = features.view(features.size(0), -1)  # (B*T, 2048)
        features = features.view(batch_size, seq_len, -1)  # (B, T, 2048)
        
        # LSTM
        lstm_out, _ = self.lstm(features)
        last_output = lstm_out[:, -1, :]
        
        return self.classifier(last_output)
    
    def freeze_backbone(self):
        for param in self.features.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        for param in self.features.parameters():
            param.requires_grad = True
    
    @staticmethod
    def get_name() -> str:
        return "ResNet50 + LSTM"
    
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
        return ("ResNet-50 backbone (2048-dim) + Bi-LSTM. "
                "Deeper features than MobileNetV2 but heavier. "
                "Based on hybrid ML-DL for Kazakh SL.")
