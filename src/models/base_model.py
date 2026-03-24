"""
Base Model Interface for Multi-Algorithm SLR System

All algorithm implementations must extend BaseModel to ensure
a consistent interface for training, inference, and benchmarking.

Design Pattern: Strategy + Template Method
- BaseModel defines the interface (what every algorithm must do)
- Each algorithm implements the specifics (how it does it)
- AlgorithmRegistry manages instantiation by name
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Tuple, Optional


class BaseModel(ABC, nn.Module):
    """
    Abstract base class for all SLR algorithms.
    
    Every algorithm module must extend this class and implement
    all abstract methods. This ensures uniform training, inference,
    and benchmarking across all algorithms.
    """
    
    def __init__(self, num_classes: int = 29, **kwargs):
        super().__init__()
        self._num_classes = num_classes
    
    # ────────────────────────── REQUIRED METHODS ──────────────────────────
    
    @abstractmethod
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor. Shape depends on algorithm:
               - Image-based: (batch, C, H, W) or (batch, seq, C, H, W)
               - Keypoint-based: (batch, seq, features)
        
        Returns:
            Logits tensor of shape (batch, num_classes)
        """
        pass
    
    @staticmethod
    @abstractmethod
    def get_name() -> str:
        """Return human-readable algorithm name, e.g. 'MobileNetV2 + Bi-LSTM'"""
        pass
    
    @staticmethod
    @abstractmethod
    def get_input_type() -> str:
        """
        Return input type this algorithm expects.
        Must be one of: 'image', 'keypoint', 'sequence'
        
        - 'image': expects (batch, 3, H, W) image tensors
        - 'keypoint': expects (batch, num_keypoints * 3) feature vectors
        - 'sequence': expects (batch, seq_len, 3, H, W) image sequences
        """
        pass
    
    @staticmethod
    @abstractmethod
    def get_input_size() -> Tuple[int, int]:
        """Return expected input image size as (height, width)"""
        pass
    
    @staticmethod
    @abstractmethod
    def get_author_reference() -> str:
        """Return paper reference, e.g. 'Sadik et al. [15]'"""
        pass
    
    @staticmethod
    @abstractmethod
    def get_description() -> str:
        """Return brief description of the algorithm approach"""
        pass
    
    # ────────────────────────── UTILITY METHODS ──────────────────────────
    
    @property
    def num_classes(self) -> int:
        """Number of output classes"""
        return self._num_classes
    
    def count_parameters(self) -> Dict[str, int]:
        """Count model parameters"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'total': total,
            'trainable': trainable,
            'frozen': total - trainable
        }
    
    def get_model_size_mb(self) -> float:
        """Get model size in megabytes"""
        total_params = sum(p.numel() for p in self.parameters())
        # Each parameter is float32 = 4 bytes
        return (total_params * 4) / (1024 * 1024)
    
    def get_model_info(self) -> Dict:
        """Get complete model information dictionary"""
        params = self.count_parameters()
        return {
            'name': self.get_name(),
            'author': self.get_author_reference(),
            'description': self.get_description(),
            'input_type': self.get_input_type(),
            'input_size': self.get_input_size(),
            'num_classes': self.num_classes,
            'total_params': params['total'],
            'trainable_params': params['trainable'],
            'size_mb': self.get_model_size_mb()
        }
    
    def freeze_backbone(self):
        """
        Freeze the backbone/feature extractor for fine-tuning.
        Override in subclass if the algorithm has a backbone.
        """
        pass
    
    def unfreeze_backbone(self):
        """
        Unfreeze the backbone/feature extractor for full training.
        Override in subclass if the algorithm has a backbone.
        """
        pass
    
    def __repr__(self):
        params = self.count_parameters()
        return (
            f"{self.get_name()} | "
            f"Ref: {self.get_author_reference()} | "
            f"Params: {params['trainable']:,} trainable / {params['total']:,} total | "
            f"Size: {self.get_model_size_mb():.1f} MB"
        )
