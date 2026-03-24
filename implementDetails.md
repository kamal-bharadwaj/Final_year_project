# Project Implementation Details: Sign Language Recognition (SLR) System

This document provides a comprehensive technical overview of the implementation, configuration, and parameters used in the Sign Language Recognition project.

## 1. Project Overview
The goal of this project is to develop a robust, real-time system for recognizing American Sign Language (ASL) gestures using Deep Learning. The system processes video input (or image sequences) and predicts the corresponding ASL characters.

## 2. Model Architecture
The primary architecture used is a hybrid **MobileNetV2 + Bidirectional LSTM** model, designed for both spatial feature extraction and temporal sequence modeling.

### Core Components:
- **Feature Extractor (Backbone):** 
  - **MobileNetV2:** Pretrained on ImageNet.
  - **Purpose:** Extracts high-level spatial features from individual frames.
  - **Output Dimension:** 1280-dimensional feature vector (after Global Average Pooling).
- **Temporal Modeling Layer:**
  - **Bidirectional LSTM (Bi-LSTM):**
    - **Hidden Size:** 128
    - **Number of Layers:** 2
    - **Dropout:** 0.3
  - **Purpose:** Captures the temporal dependencies and motion patterns in a sequence of frames.
- **Classification Head:**
  - **Layers:** 
    - `Linear(256)`
    - `ReLU` (Activation Function)
    - `Dropout(0.3)`
    - `Linear(num_classes)` (e.g., 29 classes for A-Z + special tokens)

### Other Supported Architectures:
The system supports a variety of other models via an `Algorithm Registry`:
- **Transformer:** Multi-head self-attention for long-range dependencies.
- **InceptionV3 / ResNet50-LSTM:** Heavier backbones for complex feature extraction.
- **TCN (Temporal Convolutional Network):** 1D convolutions for temporal modeling.
- **VGG19 / Xception:** Alternative CNN backbones.

## 3. Training Parameters & Configuration
The model is trained using the following hyperparameters and settings:

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Optimizer** | Adam | Adaptive Moment Estimation |
| **Learning Rate** | 0.0001 | Initial learning rate |
| **Weight Decay** | 0.0001 | L2 Regularization to prevent overfitting |
| **Loss Function** | Cross Entropy | `nn.CrossEntropyLoss()` in PyTorch |
| **Batch Size** | 32 | Number of samples per gradient update |
| **Epochs** | 1+ | Configurable (default 1 for quick tests) |
| **LR Scheduler** | ReduceLROnPlateau | Factor: 0.5, Patience: 5 (Mode: 'min') |
| **Early Stopping** | Enabled | Patience: 10 epochs (based on Val Accuracy) |
| **Train/Val/Test Split** | 70 / 15 / 15 | Dataset partitioning ratio |

## 4. Activation Functions & Layers
The following activation functions are utilized across the architecture:
- **ReLU6:** Used within the MobileNetV2 feature extractor layers.
- **ReLU:** Used in the intermediary dense layers of the classification head.
- **Softmax:** Applied implicitly via the loss function during training to produce class probabilities.
- **LayerNorm / BatchNorm:** Used in Transformer and CNN layers respectively for normalization.

## 5. Data Preprocessing & Augmentation
To improve model generalization, the following preprocessing steps are applied:
- **Input Resolution:** 224 x 224 pixels.
- **Normalization:** Standard ImageNet mean and standard deviation.
- **MediaPipe Integration:**
  - Hand detection confidence: 0.7
  - Hand tracking confidence: 0.5
  - Max number of hands: 1
- **Augmentation Techniques:**
  - Rotation Range: 15°
  - Brightness/Contrast Range: [0.8, 1.2]
  - Horizontal Flip: Enabled

## 6. Inference & Performance Goals
For real-time application, the system is optimized for high throughput:
- **Confidence Threshold:** 0.7 (predictions below this are ignored).
- **Temporal Smoothing:** Window of 5 frames.
- **Target FPS (GPU):** 35 FPS.
- **Target FPS (CPU):** 12 FPS.
- **Accuracy Target:** >98.2% on the 26-class ASL dataset.

---
*Created on: 2026-03-24*
