"""
Transformer Model for Sign Language Recognition

Reference: Alyami et al. [17] - "Pose-based Arabic SLR using keypoints 
           and transformer models" (2024)
Reported:  94% accuracy on Arabic SL keypoint dataset

Architecture:
    - Image feature extraction via lightweight CNN
    - Positional encoding for sequence ordering
    - Multi-head self-attention (Transformer encoder)
    - Best for capturing long-range temporal dependencies
"""

import torch
import torch.nn as nn
import math
from typing import Tuple

from src.models.base_model import BaseModel
from src.models.algorithm_registry import AlgorithmRegistry


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequence data"""
    
    def __init__(self, d_model, max_len=500, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """x: (batch, seq_len, d_model)"""
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


@AlgorithmRegistry.register('transformer')
class TransformerModel(BaseModel):
    """
    Transformer encoder for ASL recognition.
    
    Uses multi-head self-attention for capturing long-range dependencies
    in sign language sequences. Includes a lightweight CNN feature 
    extractor for image inputs.
    
    Args:
        num_classes: Number of output classes (default: 29)
        d_model: Transformer model dimension (default: 256)
        nhead: Number of attention heads (default: 8)
        num_encoder_layers: Number of transformer encoder layers (default: 4)
        dim_feedforward: Feedforward dimension (default: 512)
        dropout: Dropout rate (default: 0.1)
    """
    
    def __init__(self, num_classes: int = 29, d_model: int = 256,
                 nhead: int = 8, num_encoder_layers: int = 4,
                 dim_feedforward: int = 512, dropout: float = 0.1, **kwargs):
        super().__init__(num_classes=num_classes)
        
        # Lightweight CNN feature extractor for images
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
        
        # Project CNN features to transformer dimension
        self.feature_proj = nn.Linear(128, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers
        )
        
        # CLS token for classification
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )
        
        self.d_model = d_model
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        batch_size = x.size(0)
        
        if len(x.shape) == 4:
            # Single image: (B, C, H, W) → single token sequence
            features = self.image_encoder(x)
            features = features.view(batch_size, -1)  # (B, 128)
            features = self.feature_proj(features)  # (B, d_model)
            features = features.unsqueeze(1)  # (B, 1, d_model)
        elif len(x.shape) == 5:
            # Image sequence: (B, T, C, H, W)
            seq_len = x.size(1)
            x_flat = x.view(batch_size * seq_len, *x.shape[2:])
            feat = self.image_encoder(x_flat)
            feat = feat.view(batch_size * seq_len, -1)
            feat = self.feature_proj(feat)
            features = feat.view(batch_size, seq_len, -1)
        else:
            # Keypoint input: (B, T, F) or (B, F)
            if len(x.shape) == 2:
                x = x.unsqueeze(1)
            features = self.feature_proj(
                nn.functional.adaptive_avg_pool1d(
                    x.transpose(1, 2), 1
                ).transpose(1, 2)
            ) if x.size(-1) != self.d_model else x
        
        # Prepend CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        features = torch.cat([cls_tokens, features], dim=1)
        
        # Add positional encoding
        features = self.pos_encoder(features)
        
        # Transformer encoder
        encoded = self.transformer_encoder(features)
        
        # Use CLS token output for classification
        cls_output = encoded[:, 0, :]  # (B, d_model)
        
        return self.classifier(cls_output)
    
    @staticmethod
    def get_name() -> str:
        return "Transformer"
    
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
        return ("Transformer encoder with multi-head self-attention. "
                "Best for capturing long-range dependencies. "
                "Includes CLS token for classification. "
                "Reported 94% on Arabic SL.")
