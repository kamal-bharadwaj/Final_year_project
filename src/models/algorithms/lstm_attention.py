"""
LSTM with Attention for Sign Language Recognition

Reference: Abdul Ameer et al. [14] - "Arabic SL recognition using LSTM 
           and attention-based MediaPipe framework" (2024)
Reported:  84% accuracy on Arabic SL (50 words)

Architecture:
    - MediaPipe keypoints as input (no CNN backbone needed!)
    - Bidirectional LSTM for sequence modeling
    - Self-attention mechanism to focus on important frames
    - Lightweight model — suitable for real-time on CPU
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from src.models.base_model import BaseModel
from src.models.algorithm_registry import AlgorithmRegistry


class SelfAttention(nn.Module):
    """Self-attention layer for sequence data"""
    
    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )
    
    def forward(self, lstm_output):
        """
        Args:
            lstm_output: (batch, seq_len, hidden_size)
        
        Returns:
            context: (batch, hidden_size) - attention-weighted sum
            weights: (batch, seq_len) - attention weights
        """
        # Compute attention scores
        scores = self.attention(lstm_output).squeeze(-1)  # (batch, seq_len)
        weights = F.softmax(scores, dim=1)  # (batch, seq_len)
        
        # Weighted sum
        context = torch.bmm(
            weights.unsqueeze(1), lstm_output
        ).squeeze(1)  # (batch, hidden_size)
        
        return context, weights


@AlgorithmRegistry.register('lstm_attention')
class LSTMAttentionModel(BaseModel):
    """
    LSTM + Self-Attention for keypoint-based ASL recognition.
    
    Takes MediaPipe hand keypoints (21 landmarks × 3 coordinates = 63 features)
    as flat input. No CNN backbone needed — extremely lightweight.
    
    For image-based training, a simple CNN feature extractor is included
    to convert images to feature vectors first.
    
    Args:
        num_classes: Number of output classes (default: 29)
        input_features: Input feature size (default: 63 for hand keypoints)
        hidden_size: LSTM hidden state size (default: 128)
        num_layers: Number of LSTM layers (default: 2)
        dropout: Dropout rate (default: 0.3)
        use_image_input: If True, add CNN feature extractor (default: True)
    """
    
    def __init__(self, num_classes: int = 29, input_features: int = 63,
                 hidden_size: int = 128, num_layers: int = 2,
                 dropout: float = 0.3, use_image_input: bool = True, **kwargs):
        super().__init__(num_classes=num_classes)
        
        self._use_image_input = use_image_input
        
        if use_image_input:
            # Lightweight CNN to extract features from images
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
            lstm_input_size = 128
        else:
            self.image_encoder = None
            lstm_input_size = input_features
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Self-attention
        self.attention = SelfAttention(hidden_size * 2)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        batch_size = x.size(0)
        
        if self._use_image_input and len(x.shape) == 4:
            # Image input: (B, C, H, W) → extract features
            features = self.image_encoder(x)
            features = features.view(batch_size, -1)  # (B, 128)
            features = features.unsqueeze(1)  # (B, 1, 128)
        elif len(x.shape) == 3:
            # Sequence of keypoints: (B, T, features)
            features = x
        else:
            # Single keypoint vector: (B, features) → add time dim
            features = x.unsqueeze(1)  # (B, 1, features)
        
        # LSTM
        lstm_out, _ = self.lstm(features)  # (B, T, hidden*2)
        
        # Attention
        context, attn_weights = self.attention(lstm_out)  # (B, hidden*2)
        
        # Classify
        return self.classifier(context)
    
    @staticmethod
    def get_name() -> str:
        return "LSTM + Attention"
    
    @staticmethod
    def get_input_type() -> str:
        return "image"
    
    @staticmethod
    def get_input_size() -> Tuple[int, int]:
        return (224, 224)
    
    @staticmethod
    def get_author_reference() -> str:
        return "Abdul Ameer et al. [14]"
    
    @staticmethod
    def get_description() -> str:
        return ("LSTM with self-attention mechanism. "
                "Originally designed for MediaPipe keypoints. "
                "Includes lightweight CNN for image input. "
                "Most parameter-efficient RNN approach.")
