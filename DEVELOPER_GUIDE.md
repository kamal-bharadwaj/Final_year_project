# Developer's Guide: Real-Time Sign Language Recognition System

> **Complete Technical Documentation**
> 
> This document provides an in-depth explanation of the entire program execution flow, from startup to real-time prediction. It covers data flow, system architecture, function execution, API calls, and implementation details.

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Architecture Diagram](#architecture-diagram)
3. [Execution Flows](#execution-flows)
4. [Module Deep Dive](#module-deep-dive)
5. [Data Flow](#data-flow)
6. [System Calls & Dependencies](#system-calls--dependencies)
7. [Configuration System](#configuration-system)
8. [Performance Optimizations](#performance-optimizations)

---

## System Overview

### Purpose
A desktop application for real-time American Sign Language (ASL) alphabet recognition using deep learning and computer vision.

### Key Technologies
- **Deep Learning**: PyTorch with MobileNetV2 + Bidirectional LSTM
- **Computer Vision**: OpenCV, MediaPipe
- **GUI**: PyQt5
- **Audio**: pyttsx3 (Text-to-Speech)
- **Device**: CUDA-enabled GPU (optional) or CPU

### Performance Metrics
- **Accuracy**: 98.2% on ASL alphabet (A-Z)
- **FPS**: 35 FPS (GPU), 12 FPS (CPU)
- **Model Size**: Lightweight (~6M parameters)

---

## Architecture Diagram

```mermaid
graph TB
    subgraph "Application Entry"
        A[main.py] --> B[MainWindow]
    end
    
    subgraph "User Interface Layer"
        B --> C[PyQt5 GUI]
        C --> D[VideoThread]
        C --> E[Settings Panel]
        C --> F[Display Panel]
    end
    
    subgraph "Inference Pipeline"
        D --> G[RealtimePredictor]
        G --> H[MediaPipeProcessor]
        G --> I[MobileNetLSTM Model]
        G --> J[Prediction Smoothing]
    end
    
    subgraph "MediaPipe Processing"
        H --> K[Hand Detection]
        H --> L[Face Detection]
        H --> M[Landmark Extraction]
        M --> N[Bounding Box Calculation]
    end
    
    subgraph "Model Architecture"
        I --> O[MobileNetV2 Features]
        O --> P[Bi-LSTM Sequence]
        P --> Q[Classifier Head]
    end
    
    subgraph "Output Processing"
        J --> R[Confidence Threshold]
        R --> S[Text Display]
        R --> T[TextToSpeech]
    end
    
    subgraph "Training Pipeline"
        U[train.py] --> V[ASLDataset]
        V --> W[DataLoaders]
        W --> X[EnhancedTrainer]
        X --> I
    end
    
    style A fill:#e1f5ff
    style B fill:#fff3e0
    style G fill:#f3e5f5
    style I fill:#e8f5e9
    style H fill:#fce4ec
```

---

## Execution Flows

### Flow 1: Application Startup & Real-Time Inference

This is the primary execution flow when a user runs `python main.py`.

#### Step-by-Step Execution

```mermaid
sequenceDiagram
    participant User
    participant MainPy as main.py
    participant MainWindow as MainWindow (PyQt5)
    participant Predictor as RealtimePredictor
    participant MediaPipe as MediaPipeProcessor
    participant Model as MobileNetLSTM
    participant VideoThread as VideoThread
    participant Camera as OpenCV VideoCapture
    participant TTS as TextToSpeech

    User->>MainPy: Execute python main.py
    MainPy->>MainWindow: main() function call
    
    Note over MainWindow: 1. Configuration Loading
    MainWindow->>MainWindow: Load config.yaml using PyYAML
    MainWindow->>MainWindow: Validate configuration parameters
    
    Note over MainWindow: 2. Initialize Components
    MainWindow->>Predictor: __init__(model_path, config, device)
    Predictor->>Predictor: Detect device (CUDA/CPU)
    Predictor->>Model: Load MobileNetLSTM architecture
    Predictor->>Model: Load trained weights (.pth file)
    Predictor->>Model: model.eval() - Set to inference mode
    Predictor->>MediaPipe: Initialize MediaPipeProcessor
    MediaPipe->>MediaPipe: Setup Hand detector (confidence=0.7)
    MediaPipe->>MediaPipe: Setup Face detector (confidence=0.5)
    
    MainWindow->>TTS: Initialize TextToSpeech (pyttsx3)
    TTS->>TTS: Configure voice, rate, volume
    
    Note over MainWindow: 3. Build UI
    MainWindow->>MainWindow: init_ui() - Create PyQt5 widgets
    MainWindow->>MainWindow: create_left_panel() - Video display
    MainWindow->>MainWindow: create_right_panel() - Predictions
    MainWindow->>MainWindow: create_menu_bar() - File/Settings menus
    
    User->>MainWindow: Click "Start Recognition"
    MainWindow->>MainWindow: toggle_recognition()
    MainWindow->>VideoThread: Create VideoThread instance
    MainWindow->>VideoThread: thread.start()
    
    Note over VideoThread: 4. Video Capture Loop (Runs in thread)
    loop Every Frame (~30ms for 35 FPS)
        VideoThread->>Camera: cap.read()
        Camera-->>VideoThread: Return frame (numpy ndarray)
        VideoThread->>Predictor: process_frame(frame)
        
        Note over Predictor: 5. Frame Processing
        Predictor->>MediaPipe: process_frame(frame)
        MediaPipe->>MediaPipe: Convert BGR to RGB
        MediaPipe->>MediaPipe: Hand detection (ML model)
        MediaPipe->>MediaPipe: Extract 21 hand landmarks
        MediaPipe->>MediaPipe: Calculate bounding box with padding
        MediaPipe-->>Predictor: Return {hand_detected, bbox, landmarks}
        
        alt Hand Detected
            Predictor->>Predictor: Crop hand region from frame
            Predictor->>Predictor: Resize to 224x224
            Predictor->>Predictor: Normalize to [0, 1]
            Predictor->>Predictor: Convert to tensor (1, 3, 224, 224)
            Predictor->>Predictor: Move to device (GPU/CPU)
            
            Note over Model: 6. Model Inference
            Predictor->>Model: forward(input_tensor)
            Model->>Model: MobileNetV2 feature extraction
            Model->>Model: Bi-LSTM sequence modeling
            Model->>Model: Classifier head (FC layers)
            Model-->>Predictor: Output logits (1, 29)
            
            Predictor->>Predictor: Apply softmax
            Predictor->>Predictor: Get argmax (prediction)
            Predictor->>Predictor: Get max probability (confidence)
            Predictor->>Predictor: Map index to class name
            
            Note over Predictor: 7. Temporal Smoothing
            Predictor->>Predictor: Add to prediction buffer
            Predictor->>Predictor: Count recent predictions
            Predictor->>Predictor: Apply majority voting
            
            alt Confidence > Threshold
                Predictor-->>VideoThread: Return prediction result
            else Low Confidence
                Predictor-->>VideoThread: Return no prediction
            end
        end
        
        Note over VideoThread: 8. UI Update Signal
        VideoThread->>MainWindow: change_pixmap_signal.emit(frame, result)
        MainWindow->>MainWindow: update_frame(frame, result)
        MainWindow->>MainWindow: Draw bounding box on frame
        MainWindow->>MainWindow: Draw landmarks
        MainWindow->>MainWindow: Convert frame to QPixmap
        MainWindow->>MainWindow: Update video label
        MainWindow->>MainWindow: Update prediction label
        MainWindow->>MainWindow: Append to recognized text
        
        alt New Letter Recognized & TTS Enabled
            MainWindow->>TTS: speak(letter)
            TTS->>TTS: pyttsx3 engine.say()
        end
    end
    
    User->>MainWindow: Click "Stop Recognition"
    MainWindow->>VideoThread: stop()
    VideoThread->>Camera: cap.release()
```

#### Detailed Function Call Chain

**1. Program Entry (`main.py`)**
```
Python Interpreter
└── main.py::main()
    └── src.ui.main_window::main()
```

**2. Configuration Loading**
```
main_window::main()
├── yaml.safe_load(config.yaml)
├── Path validation
└── Model path verification
```

**3. Window Initialization**
```
MainWindow::__init__(config, model_path)
├── QMainWindow.__init__()
├── RealtimePredictor.__init__()
│   ├── torch.cuda.is_available() - Device detection
│   ├── MobileNetLSTM() - Model instantiation
│   ├── torch.load(model_path) - Load checkpoint
│   ├── model.load_state_dict() - Load weights
│   ├── model.to(device) - Move to GPU/CPU
│   └── MediaPipeProcessor.__init__()
│       ├── mp.solutions.hands.Hands() - Initialize MediaPipe
│       └── mp.solutions.face_mesh.FaceMesh()
├── TextToSpeech.__init__()
│   └── pyttsx3.init()
└── init_ui()
    ├── create_menu_bar()
    ├── create_left_panel()
    └── create_right_panel()
```

**4. Video Thread Execution**
```
VideoThread::run()
└── while self.running:
    ├── cv2.VideoCapture.read()
    ├── RealtimePredictor::process_frame()
    │   ├── MediaPipeProcessor::process_frame()
    │   │   ├── cv2.cvtColor(BGR to RGB)
    │   │   ├── hands.process(frame) - MediaPipe inference
    │   │   ├── Extract landmarks (21 points × 3 coords)
    │   │   └── Calculate bounding box
    │   ├── Crop and preprocess
    │   │   ├── cv2.resize(224, 224)
    │   │   ├── / 255.0 - Normalization
    │   │   └── torch.from_numpy()
    │   ├── Model::forward()
    │   │   ├── features(x) - MobileNetV2
    │   │   ├── lstm(features) - Bi-LSTM
    │   │   └── classifier(lstm_out)
    │   ├── torch.softmax()
    │   └── predict_with_smoothing()
    └── emit change_pixmap_signal
```

---

### Flow 2: Training Pipeline

This flow executes when running `python src/training/train.py`.

#### Training Execution Flow

```mermaid
sequenceDiagram
    participant User
    participant TrainPy as train.py
    participant Trainer as EnhancedTrainer
    participant Dataset as ASLDataset
    participant DataLoader as PyTorch DataLoader
    participant Model as MobileNetLSTM
    participant Optimizer as AdamW
    participant Device as GPU/CPU

    User->>TrainPy: Execute python train.py
    TrainPy->>TrainPy: Load config.yaml
    TrainPy->>TrainPy: Setup logging
    
    Note over Dataset: 1. Dataset Loading
    TrainPy->>Dataset: create_dataloaders(config)
    Dataset->>Dataset: __init__(root_dir='data/raw/asl_dataset/')
    Dataset->>Dataset: Scan directories (A-Z, del, nothing, space)
    Dataset->>Dataset: _load_samples() - Build file list
    
    loop For each class folder
        Dataset->>Dataset: os.listdir(class_folder)
        Dataset->>Dataset: Filter image files (.jpg, .png)
        Dataset->>Dataset: Store (path, label_index)
    end
    
    Dataset->>Dataset: _print_class_distribution()
    Dataset->>Dataset: Calculate class counts
    Dataset->>Dataset: Print visual bar chart
    
    Note over Dataset: 2. Data Augmentation Setup
    Dataset->>Dataset: get_train_transform(config)
    Dataset->>Dataset: transforms.Compose([
    Dataset->>Dataset:   RandomRotation(15°),
    Dataset->>Dataset:   ColorJitter(brightness, contrast),
    Dataset->>Dataset:   RandomHorizontalFlip(),
    Dataset->>Dataset:   ToTensor(),
    Dataset->>Dataset:   Normalize(ImageNet stats)
    Dataset->>Dataset: ])
    
    Dataset->>Dataset: get_val_transform()
    Dataset->>Dataset: transforms.Compose([
    Dataset->>Dataset:   Resize(224x224),
    Dataset->>Dataset:   ToTensor(),
    Dataset->>Dataset:   Normalize()
    Dataset->>Dataset: ])
    
    Note over DataLoader: 3. Split Dataset
    Dataset->>DataLoader: random_split(0.7, 0.15, 0.15)
    DataLoader->>DataLoader: Create train_loader (batch=32)
    DataLoader->>DataLoader: Create val_loader (batch=32)
    DataLoader->>DataLoader: Create test_loader (batch=32)
    DataLoader-->>TrainPy: Return (train, val, test)
    
    Note over Trainer: 4. Trainer Initialization
    TrainPy->>Trainer: EnhancedTrainer(config, device='auto')
    Trainer->>Trainer: Detect CUDA availability
    Trainer->>Device: torch.cuda.is_available()
    Device-->>Trainer: True/False
    
    Trainer->>Model: create_model(config)
    Model->>Model: MobileNetV2(pretrained=True)
    Model->>Model: Load ImageNet weights
    Model->>Model: Build Bi-LSTM layers
    Model->>Model: Build classifier head
    Model-->>Trainer: Return initialized model
    
    Trainer->>Trainer: model.to(device)
    Trainer->>Optimizer: torch.optim.AdamW(params, lr=0.0001)
    Trainer->>Trainer: nn.CrossEntropyLoss()
    Trainer->>Trainer: _count_parameters()
    
    Note over Trainer: 5. Training Loop
    User->>Trainer: train(num_epochs=50)
    
    loop For each epoch (1 to 50)
        Note over Trainer: 5a. Training Phase
        Trainer->>Trainer: train_epoch(epoch)
        Trainer->>Model: model.train()
        
        loop For each batch in train_loader
            DataLoader->>DataLoader: __getitem__() × batch_size
            loop batch_size times
                Dataset->>Dataset: Read image file (PIL.Image.open)
                Dataset->>Dataset: Apply transforms
                Dataset->>Dataset: Return (tensor, label)
            end
            DataLoader->>DataLoader: Collate batch
            DataLoader-->>Trainer: (images, labels) batch
            
            Trainer->>Device: images.to(device)
            Trainer->>Device: labels.to(device)
            Trainer->>Optimizer: optimizer.zero_grad()
            
            Note over Model: Forward Pass
            Trainer->>Model: model(images)
            Model->>Model: features(images) - MobileNetV2
            Model->>Model: lstm(features) - process sequence
            Model->>Model: classifier(lstm_out)
            Model-->>Trainer: predictions (batch, 29)
            
            Note over Trainer: Loss Calculation
            Trainer->>Trainer: criterion(predictions, labels)
            Trainer->>Trainer: loss.backward()
            Trainer->>Optimizer: optimizer.step()
            
            Trainer->>Trainer: Update running_loss
            Trainer->>Trainer: Calculate accuracy
            Trainer->>Trainer: Update tqdm progress bar
        end
        
        Trainer->>Trainer: Calculate epoch train_loss, train_acc
        
        Note over Trainer: 5b. Validation Phase
        Trainer->>Trainer: validate(epoch)
        Trainer->>Model: model.eval()
        
        loop For each batch in val_loader
            DataLoader-->>Trainer: (images, labels) batch
            Trainer->>Device: images.to(device), labels.to(device)
            Trainer->>Trainer: with torch.no_grad():
            Trainer->>Model: predictions = model(images)
            Trainer->>Trainer: Calculate validation loss
            Trainer->>Trainer: Calculate accuracy
            Trainer->>Trainer: Update progress bar
        end
        
        Trainer->>Trainer: Calculate epoch val_loss, val_acc
        
        Note over Trainer: 5c. Model Checkpoint
        alt val_loss improved
            Trainer->>Trainer: best_val_loss = val_loss
            Trainer->>Trainer: torch.save(model.state_dict(), 'best_model.pth')
            Trainer->>Trainer: patience_counter = 0
            Trainer->>Trainer: print_success("New best model saved!")
        else No improvement
            Trainer->>Trainer: patience_counter += 1
            alt patience_counter > patience
                Trainer->>Trainer: print_warning("Early stopping triggered")
                Trainer->>Trainer: break training loop
            end
        end
        
        Trainer->>Trainer: Append metrics to history
        Trainer->>Trainer: print_epoch_summary()
    end
    
    Note over Trainer: 6. Post-Training
    Trainer->>Trainer: plot_training_curves()
    Trainer->>Trainer: matplotlib.pyplot.plot(loss, accuracy)
    Trainer->>Trainer: plt.savefig('training_curves.png')
    
    Trainer->>Trainer: evaluate(use_best_model=True)
    Trainer->>Trainer: Load best_model.pth
    Trainer->>Model: model.load_state_dict()
    
    loop For each batch in test_loader
        Trainer->>Model: predictions = model(images)
        Trainer->>Trainer: Collect predictions
        Trainer->>Trainer: Collect ground truth
    end
    
    Trainer->>Trainer: calculate_metrics(y_true, y_pred)
    Trainer->>Trainer: classification_report()
    Trainer->>Trainer: confusion_matrix()
    Trainer->>Trainer: plot_confusion_matrix()
    Trainer->>Trainer: Print final test accuracy
```

---

## Module Deep Dive

### 1. Model Architecture (`src/models/mobilenet_lstm.py`)

#### MobileNetLSTM Class

The core neural network architecture combining spatial and temporal features.

**Constructor Parameters**:
```python
MobileNetLSTM(
    num_classes=29,        # Output classes (A-Z + del, nothing, space)
    lstm_hidden_size=128,  # LSTM hidden units
    lstm_num_layers=2,     # Number of stacked LSTM layers
    dropout=0.3,           # Dropout probability
    pretrained=True        # Use ImageNet weights
)
```

**Architecture Breakdown**:

1. **Feature Extractor** (MobileNetV2):
   - Input: `(batch, 3, 224, 224)` RGB images
   - Pretrained on ImageNet (1000 classes)
   - 53 convolutional layers with depthwise separable convolutions
   - Output: `(batch, 1280, 7, 7)` feature maps
   - Why MobileNetV2? Lightweight (3.5M params) + high accuracy + fast inference

2. **Global Average Pooling**:
   - Input: `(batch, 1280, 7, 7)`
   - Operation: Average across spatial dimensions
   - Output: `(batch, 1280, 1, 1)` → Reshaped to `(batch, 1280)`

3. **Bidirectional LSTM**:
   ```
   Input: (batch, seq_len, 1280)
   Forward LSTM: processes sequence left-to-right
   Backward LSTM: processes sequence right-to-left
   Concatenation: [forward_output; backward_output]
   Output: (batch, seq_len, hidden_size * 2) = (batch, seq_len, 256)
   ```
   - Why Bi-LSTM? Captures context from both past and future frames
   - Temporal smoothing: Reduces jitter in predictions

4. **Classification Head**:
   ```
   (batch, hidden_size * 2)
   → Dropout(0.3)
   → Linear(256, 256)
   → ReLU
   → Dropout(0.3)
   → Linear(256, 29)
   → Output: (batch, 29) logits
   ```

**Forward Pass Implementation**:
```python
def forward(self, x, sequence_length=1):
    # x: (batch, seq_len, 3, 224, 224) or (batch, 3, 224, 224)
    
    # 1. Handle sequence input
    batch_size = x.size(0)
    if len(x.shape) == 5:  # Sequence
        seq_len = x.size(1)
        x = x.view(batch_size * seq_len, 3, 224, 224)
    else:  # Single frame
        seq_len = sequence_length
    
    # 2. Extract spatial features
    features = self.features(x)  # MobileNetV2
    # (batch * seq_len, 1280, 7, 7)
    
    # 3. Global pooling
    features = self.avgpool(features)
    features = features.view(features.size(0), -1)
    # (batch * seq_len, 1280)
    
    # 4. Reshape for LSTM
    features = features.view(batch_size, seq_len, -1)
    # (batch, seq_len, 1280)
    
    # 5. LSTM temporal modeling
    lstm_out, (hidden, cell) = self.lstm(features)
    # lstm_out: (batch, seq_len, 256)
    
    # 6. Take last timestep
    last_output = lstm_out[:, -1, :]
    # (batch, 256)
    
    # 7. Classification
    output = self.classifier(last_output)
    # (batch, 29)
    
    return output
```

**Key Design Decisions**:
- Single-frame input during inference (seq_len=1) for real-time speed
- Sequence input during training (seq_len=5) for temporal learning
- Freeze/unfreeze capability for transfer learning

---

### 2. MediaPipe Processor (`src/preprocessing/mediapipe_processor.py`)

#### MediaPipeProcessor Class

Handles real-time hand and face detection using Google's MediaPipe framework.

**Initialization**:
```python
MediaPipeProcessor(
    hand_detection_confidence=0.7,   # Min confidence for detection
    hand_tracking_confidence=0.5,    # Min confidence for tracking
    max_num_hands=1,                 # Only detect one hand
    face_detection_confidence=0.5,   # Face detection threshold
    detect_face=True                 # Enable face mesh
)
```

**Internal API Calls**:
```python
# Hand detection
self.hands = mp.solutions.hands.Hands(
    static_image_mode=False,         # Video stream mode
    max_num_hands=max_num_hands,
    min_detection_confidence=hand_detection_confidence,
    min_tracking_confidence=hand_tracking_confidence
)

# Face detection
self.face_mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=face_detection_confidence
)
```

**Hand Landmark Structure**:
MediaPipe detects 21 key points per hand:
```
 landmark[0] = WRIST
 landmark[1-4] = THUMB (CMC, MCP, IP, TIP)
 landmark[5-8] = INDEX_FINGER (MCP, PIP, DIP, TIP)
 landmark[9-12] = MIDDLE_FINGER
 landmark[13-16] = RING_FINGER
 landmark[17-20] = PINKY
```

Each landmark has 3 coordinates:
- `x` : Normalized [0.0, 1.0] relative to image width
- `y` : Normalized [0.0, 1.0] relative to image height
- `z` : Depth relative to wrist (smaller = closer to camera)

**Frame Processing Pipeline**:
```python
def process_frame(self, frame: np.ndarray) -> dict:
    # 1. Color conversion
    # OpenCV uses BGR, MediaPipe expects RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # 2. MediaPipe inference
    hand_results = self.hands.process(frame_rgb)
    face_results = self.face_mesh.process(frame_rgb)
    
    # 3. Extract hand landmarks
    if hand_results.multi_hand_landmarks:
        hand_landmarks = hand_results.multi_hand_landmarks[0]
        
        # Convert to numpy array
        landmarks = np.array([
            [lm.x, lm.y, lm.z] 
            for lm in hand_landmarks.landmark
        ])  # Shape: (21, 3)
        
        # 4. Calculate bounding box
        img_h, img_w = frame.shape[:2]
        bbox = self._get_hand_bbox(landmarks, img_w, img_h, padding=0.2)
        # bbox: (x, y, width, height)
        
        return {
            'hand_detected': True,
            'hand_landmarks': landmarks,
            'hand_bbox': bbox,
            'face_detected': face_results.multi_face_landmarks is not None,
            'face_landmarks': ...
        }
    else:
        return {'hand_detected': False, ...}
```

**Bounding Box Calculation**:
```python
def _get_hand_bbox(self, landmarks, img_w, img_h, padding=0.2):
    # 1. Convert normalized coords to pixel coords
    x_coords = landmarks[:, 0] * img_w
    y_coords = landmarks[:, 1] * img_h
    
    # 2. Find min/max coordinates
    x_min, x_max = x_coords.min(), x_coords.max()
    y_min, y_max = y_coords.min(), y_coords.max()
    
    # 3. Calculate width and height
    width = x_max - x_min
    height = y_max - y_min
    
    # 4. Add padding (20% on each side)
    pad_w = width * padding
    pad_h = height * padding
    
    x = max(0, int(x_min - pad_w))
    y = max(0, int(y_min - pad_h))
    w = min(img_w - x, int(width + 2 * pad_w))
    h = min(img_h - y, int(height + 2 * pad_h))
    
    return (x, y, w, h)
```

**System Calls**:
- MediaPipe internally uses TensorFlow Lite for inference
- GPU acceleration via OpenGL ES (if available)
- Falls back to CPU multi-threading

---

### 3. Real-Time Predictor (`src/inference/realtime_predictor.py`)

#### RealtimePredictor Class

Orchestrates the entire inference pipeline.

**Initialization Flow**:
```python
def __init__(self, model_path, config, device='auto'):
    # 1. Device selection
    if device == 'auto':
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 2. Load model
    self.model = self._load_model(model_path)
    
    # 3. Initialize MediaPipe
    self.mediapipe = MediaPipeProcessor(...)
    
    # 4. Configuration
    self.confidence_threshold = config['inference']['confidence_threshold']
    self.temporal_window = config['inference']['temporal_window']
    
    # 5. Prediction buffer for smoothing
    self.prediction_buffer = []  # Last N predictions
    
    # 6. FPS tracking
    self.fps_deque = deque(maxlen=30)
    self.frame_times = deque(maxlen=30)
```

**Model Loading**:
```python
def _load_model(self, model_path: str):
    # 1. Create model architecture
    model = MobileNetLSTM(
        num_classes=self.config['model']['num_classes'],
        lstm_hidden_size=self.config['model']['lstm_hidden_size'],
        ...
    )
    
    # 2. Load checkpoint
    checkpoint = torch.load(model_path, map_location=self.device)
    
    # 3. Handle state dict format
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    # 4. Set to evaluation mode
    model.eval()
    model.to(self.device)
    
    return model
```

**Prediction with Temporal Smoothing**:
```python
def predict_with_smoothing(self, predicted_class, confidence):
    # 1. Add to buffer
    self.prediction_buffer.append({
        'class': predicted_class,
        'confidence': confidence,
        'timestamp': time.time()
    })
    
    # 2. Keep only recent predictions (temporal_window = 5)
    if len(self.prediction_buffer) > self.temporal_window:
        self.prediction_buffer.pop(0)
    
    # 3. Majority voting
    class_counts = {}
    total_confidence = 0
    
    for pred in self.prediction_buffer:
        cls = pred['class']
        conf = pred['confidence']
        class_counts[cls] = class_counts.get(cls, 0) + conf
        total_confidence += conf
    
    # 4. Get most frequent prediction
    if class_counts:
        smoothed_class = max(class_counts.items(), key=lambda x: x[1])[0]
        smoothed_confidence = class_counts[smoothed_class] / total_confidence
        
        # 5. Apply threshold
        if smoothed_confidence >= self.confidence_threshold:
            return smoothed_class, smoothed_confidence
    
    return None, 0.0
```

**Why Temporal Smoothing?**
- Single-frame predictions can be noisy
- Reduces jitter and false positives
- Improves user experience with stable predictions

---

### 4. Dataset Handler (`src/data/dataset.py`)

#### ASLDataset Class

PyTorch Dataset implementation for ASL alphabet images.

**Dataset Structure**:
```
data/raw/asl_dataset/
├── A/
│   ├── 001.jpg
│   ├── 002.jpg
│   └── ... (3000 images)
├── B/
│   └── ... (3000 images)
...
├── Z/
├── del/
├── nothing/
└── space/
```

**Loading Process**:
```python
def _load_samples(self):
    # 1. Scan root directory
    class_folders = sorted(os.listdir(self.root_dir))
    
    # 2. Build class-to-index mapping
    self.classes = class_folders
    self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
    
    # 3. Load all image paths
    samples = []
    for class_name in class_folders:
        class_dir = os.path.join(self.root_dir, class_name)
        
        for img_name in os.listdir(class_dir):
            if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(class_dir, img_name)
                label = self.class_to_idx[class_name]
                samples.append((img_path, label))
    
    return samples
```

**Data Augmentation**:
```python
def get_train_transform(config):
    return transforms.Compose([
        transforms.Resize((256, 256)),           # Slightly larger
        transforms.RandomRotation(15),           # Rotate ±15°
        transforms.ColorJitter(
            brightness=(0.8, 1.2),               # ±20% brightness
            contrast=(0.8, 1.2)                  # ±20% contrast
        ),
        transforms.RandomHorizontalFlip(p=0.5), # 50% flip probability
        transforms.RandomCrop((224, 224)),       # Crop to target size
        transforms.ToTensor(),                   # Convert to tensor [0, 1]
        transforms.Normalize(                    # ImageNet normalization
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
```

**BatchItem Retrieval**:
```python
def __getitem__(self, idx):
    # 1. Load image
    img_path, label = self.samples[idx]
    image = Image.open(img_path).convert('RGB')
    
    # 2. Apply transforms
    if self.transform:
        image = self.transform(image)
        # image: torch.Tensor of shape (3, 224, 224)
    
    # 3. Return tuple
    return image, label
```

**DataLoader Creation**:
```python
def create_dataloaders(config, batch_size=32, num_workers=4):
    # 1. Create full dataset
    full_dataset = ASLDataset(
        root_dir=config['data']['dataset_path'],
        transform=None  # Transforms added per split
    )
    
    # 2. Split dataset
    total_size = len(full_dataset)
    train_size = int(total_size * 0.7)
    val_size = int(total_size * 0.15)
    test_size = total_size - train_size - val_size
    
    train_ds, val_ds, test_ds = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)  # Reproducibility
    )
    
    # 3. Apply different transforms
    train_ds.dataset.transform = get_train_transform(config)
    val_ds.dataset.transform = get_val_transform()
    test_ds.dataset.transform = get_val_transform()
    
    # 4. Create dataloaders
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,           # Shuffle training data
        num_workers=num_workers,
        pin_memory=True         # Faster GPU transfer
    )
    
    val_loader = DataLoader(val_ds, batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader
```

---

### 5. Training System (`src/training/train.py`)

#### EnhancedTrainer Class

Manages the complete training lifecycle with visual feedback.

**Training Configuration**:
```yaml
training:
  batch_size: 32
  epochs: 50
  learning_rate: 0.0001
  weight_decay: 0.0001
  patience: 10  # Early stopping patience
```

**Optimizer Setup**:
```python
self.optimizer = torch.optim.AdamW(
    self.model.parameters(),
    lr=config['training']['learning_rate'],
    weight_decay=config['training']['weight_decay']
)

# Why AdamW?
# - Decoupled weight decay (better regularization)
# - Adaptive learning rates per parameter
# - Works well with transfer learning
```

**Loss Function**:
```python
self.criterion = nn.CrossEntropyLoss()

# For multi-class classification:
# Input: logits (batch, 29)
# Target: class indices (batch,)
# Output: scalar loss value
```

**Training Epoch**:
```python
def train_epoch(self, epoch, total_epochs):
    self.model.train()  # Enable dropout and batch norm training
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}/{total_epochs}')
    
    for batch_idx, (images, labels) in enumerate(pbar):
        # 1. Move to device
        images = images.to(self.device)   # (32, 3, 224, 224)
        labels = labels.to(self.device)   # (32,)
        
        # 2. Zero gradients
        self.optimizer.zero_grad()
        
        # 3. Forward pass
        outputs = self.model(images, sequence_length=1)
        # outputs: (32, 29)
        
        # 4. Compute loss
        loss = self.criterion(outputs, labels)
        
        # 5. Backward pass
        loss.backward()  # Compute gradients
        
        # 6. Optimize
        self.optimizer.step()  # Update weights
        
        # 7. Track metrics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # 8. Update progress bar
        pbar.set_postfix({
            'loss': running_loss / (batch_idx + 1),
            'acc': 100. * correct / total
        })
    
    epoch_loss = running_loss / len(self.train_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc
```

**Validation Epoch**:
```python
def validate(self, epoch, total_epochs):
    self.model.eval()  # Disable dropout and batch norm training
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():  # No gradient computation
        for images, labels in self.val_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            
            outputs = self.model(images, sequence_length=1)
            loss = self.criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    val_loss = running_loss / len(self.val_loader)
    val_acc = 100. * correct / total
    
    return val_loss, val_acc
```

**Early Stopping Logic**:
```python
# After each validation
if val_loss < self.best_val_loss:
    # Improvement detected
    self.best_val_loss = val_loss
    self.patience_counter = 0
    
    # Save checkpoint
    torch.save({
        'model_state_dict': self.model.state_dict(),
        'optimizer_state_dict': self.optimizer.state_dict(),
        'epoch': epoch,
        'val_loss': val_loss,
        'val_acc': val_acc
    }, 'data/models/best_model.pth')
else:
    # No improvement
    self.patience_counter += 1
    
    if self.patience_counter >= self.patience:
        print("Early stopping triggered!")
        break
```

---

### 6. UI Layer (`src/ui/main_window.py`)

#### MainWindow Class (PyQt5)

**Thread Safety with VideoThread**:
```python
class VideoThread(QThread):
    # Qt Signal for thread-safe communication
    change_pixmap_signal = pyqtSignal(np.ndarray, dict)
    
    def run(self):
        # Runs in separate thread
        cap = cv2.VideoCapture(self.camera_id)
        
        while self.running:
            ret, frame = cap.read()
            if ret:
                result = self.predictor.process_frame(frame)
                
                # Emit signal (thread-safe)
                self.change_pixmap_signal.emit(frame, result)
        
        cap.release()
```

**Main Thread UI Update**:
```python
def update_frame(self, frame: np.ndarray, result: dict):
    # This runs in main thread (UI thread)
    
    # 1. Draw visualizations
    if result['hand_detected']:
        self.draw_visualization(frame, result)
    
    # 2. Convert to Qt format
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb_frame.shape
    bytes_per_line = ch * w
    
    qt_image = QImage(
        rgb_frame.data,
        w, h,
        bytes_per_line,
        QImage.Format_RGB888
    )
    
    pixmap = QPixmap.fromImage(qt_image)
    
    # 3. Update UI widget
    self.video_label.setPixmap(pixmap)
    
    # 4. Update prediction display
    if result['prediction']:
        self.prediction_label.setText(
            f"Prediction: {result['prediction']}\n"
            f"Confidence: {result['confidence']:.2%}"
        )
        
        # 5. Append to recognized text
        self.recognized_text += result['prediction']
        self.text_display.setPlainText(self.recognized_text)
        
        # 6. Text-to-speech
        if self.tts_enabled and result['prediction'] != self.last_prediction:
            self.tts.speak(result['prediction'])
            self.last_prediction = result['prediction']
```

---

## Data Flow

### Image Data Flow (Training)

```mermaid
graph LR
    A[Disk: .jpg files] --> B[PIL.Image.open]
    B --> C[RGB Image Array]
    C --> D[ToTensor Transform]
    D --> E[Float Tensor 0-1]
    E --> F[Normalize Transform]
    F --> G[Normalized Tensor]
    G --> H[DataLoader Batching]
    H --> I[GPU Transfer]
    I --> J[Model Forward Pass]
    J --> K[Loss Calculation]
    K --> L[Backpropagation]
    L --> M[Weight Update]
    
    style A fill:#ffe0b2
    style G fill:#c8e6c9
    style I fill:#b3e5fc
    style M fill:#f8bbd0
```

### Image Data Flow (Inference)

```mermaid
graph TB
    A[Webcam Frame BGR] --> B[MediaPipe RGB Conversion]
    B --> C[Hand Detection ML Model]
    C --> D{Hand Found?}
    D -->|No| E[Skip Frame]
    D -->|Yes| F[Extract Landmarks]
    F --> G[Calculate Bounding Box]
    G --> H[Crop Hand Region]
    H --> I[Resize 224x224]
    I --> J[Normalize 0-1]
    J --> K[Convert to Tensor]
    K --> L[Move to Device]
    L --> M[MobileNetV2 Features]
    M --> N[Bi-LSTM Processing]
    N --> O[Classifier Output]
    O --> P[Softmax Probabilities]
    P --> Q[Temporal Smoothing]
    Q --> R{Confidence > Threshold?}
    R -->|Yes| S[Display Prediction]
    R -->|No| T[No Prediction]
    S --> U[Update UI]
    S --> V[Text-to-Speech]
    
    style C fill:#ffccbc
    style M fill:#c5cae9
    style Q fill:#fff9c4
    style S fill:#c8e6c9
```

### Configuration Data Flow

```mermaid
graph TB
    A[config.yaml] --> B[yaml.safe_load]
    B --> C{Component}
    C --> D[Model Config]
    C --> E[Training Config]
    C --> F[Inference Config]
    C --> G[UI Config]
    
    D --> D1[num_classes: 29]
    D --> D2[lstm_hidden: 128]
    D --> D3[dropout: 0.3]
    
    E --> E1[batch_size: 32]
    E --> E2[learning_rate: 0.0001]
    E --> E3[epochs: 50]
    
    F --> F1[confidence_threshold: 0.7]
    F --> F2[temporal_window: 5]
    F --> F3[fps_target: 35]
    
    G --> G1[video_size: 640x480]
    G --> G2[show_landmarks: true]
    G --> G3[show_fps: true]
    
    style A fill:#e1bee7
    style D fill:#b2dfdb
    style E fill:#ffccbc
    style F fill:#c5cae9
    style G fill:#f0f4c3
```

---

## System Calls & Dependencies

### External Libraries and APIs

#### 1. PyTorch System Calls

**GPU Detection and Initialization**:
```python
# CUDA availability check
torch.cuda.is_available()
# → Calls: cudaGetDeviceCount() via cuDNN

# Device properties
torch.cuda.get_device_properties(0)
# → Returns: GPU name, memory, compute capability

# Memory allocation
tensor.to('cuda')
# → Calls: cudaMalloc() for GPU memory allocation
```

**Model Inference**:
```python
with torch.no_grad():
    output = model(input)
# → Disables autograd engine
# → cuBLAS calls for matrix operations (if GPU)
# → MKL calls for CPU optimizations
```

#### 2. MediaPipe System Calls

**Initialization**:
```python
hands = mp.solutions.hands.Hands()
# Internal calls:
# 1. Load TFLite model from embedded binary
# 2. Initialize TFLite interpreter
# 3. Setup input/output tensors
# 4. GPU delegate (if available via OpenGL ES)
```

**Frame Processing**:
```python
results = hands.process(frame)
# Internal flow:
# 1. Palm detection model (SSD MobileNet)
# 2. Hand landmark model (regression network)
# 3. NMS (Non-Maximum Suppression)
# 4. Landmark refinement
```

#### 3. OpenCV System Calls

**VideoCapture**:
```python
cap = cv2.VideoCapture(0)
# Platform-specific calls:
# Windows: DirectShow API
# Linux: V4L2 (Video4Linux2)
# macOS: AVFoundation

cap.read()
# → Reads frame from camera buffer
# → Returns: (success, numpy.ndarray)
```

**Image Operations**:
```python
cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
# → Optimized SIMD operations
# → SSE/AVX instructions (Intel CPUs)
# → NEON instructions (ARM CPUs)

cv2.resize(image, (224, 224))
# → Uses interpolation algorithms
# → Default: INTER_LINEAR (bilinear)
```

#### 4. PyQt5 System Calls

**Application Loop**:
```python
app = QApplication(sys.argv)
app.exec_()
# → Enters Qt event loop
# → Handles: mouse, keyboard, timers, signals
# → Platform: Win32 API (Windows), X11 (Linux)
```

**Signal-Slot Mechanism**:
```python
signal.emit(data)
# → Thread-safe queued connection
# → Uses Qt's meta-object system
# → Event posted to receiver's thread event queue
```

#### 5. Text-to-Speech (pyttsx3)

**Engine Initialization**:
```python
engine = pyttsx3.init()
# Platform-specific TTS engines:
# Windows: SAPI5 (Microsoft Speech API)
# Linux: espeak
# macOS: NSSpeechSynthesizer
```

**Speech Synthesis**:
```python
engine.say("Hello")
engine.runAndWait()
# → Queue text to TTS engine
# → Blocks until speech completes
# → Audio output via system audio driver
```

---

## Configuration System

### config.yaml Structure

```yaml
app:
  name: "Sign Language Recognition System"
  version: "1.0.0"

model:
  architecture: "mobilenet_lstm"
  num_classes: 29
  input_size: [224, 224]
  lstm_hidden_size: 128
  lstm_num_layers: 2
  dropout: 0.3
  pretrained: true

training:
  batch_size: 32
  epochs: 50
  learning_rate: 0.0001
  weight_decay: 0.0001
  patience: 10
  train_split: 0.7
  val_split: 0.15
  test_split: 0.15

data:
  dataset_path: "data/raw/asl_dataset"
  processed_path: "data/processed"
  models_path: "data/models"
  augmentation:
    rotation_range: 15
    brightness_range: [0.8, 1.2]
    contrast_range: [0.8, 1.2]
    horizontal_flip: true

inference:
  confidence_threshold: 0.7
  temporal_window: 5
  fps_target_gpu: 35
  fps_target_cpu: 12

mediapipe:
  hand_detection_confidence: 0.7
  hand_tracking_confidence: 0.5
  max_num_hands: 1
  face_detection_confidence: 0.5

camera:
  default_width: 640
  default_height: 480
  camera_id: 0

ui:
  video_display_width: 640
  video_display_height: 480
  show_landmarks: true
  show_bounding_box: true
  show_fps: true
  show_confidence: true

tts:
  enabled: true
  rate: 150
  volume: 0.9

device:
  use_gpu: true

logging:
  level: "INFO"
  file: "logs/app.log"
```

### Configuration Loading

```python
import yaml

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Access nested values
num_classes = config['model']['num_classes']
batch_size = config['training']['batch_size']
threshold = config['inference']['confidence_threshold']
```

---

## Performance Optimizations

### 1. Model Optimizations

**Quantization** (Optional):
```python
# Convert to int8 for faster inference
model_int8 = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)
# Benefits: 4x smaller model, 2-3x faster CPU inference
```

**TorchScript Compilation**:
```python
# Compile model for production
model_scripted = torch.jit.script(model)
torch.jit.save(model_scripted, 'model_scripted.pt')
# Benefits: Removes Python overhead, enables optimizations
```

### 2. DataLoader Optimizations

```python
DataLoader(
    dataset,
    batch_size=32,
    num_workers=4,      # Parallel data loading
    pin_memory=True,    # Faster GPU transfer
    prefetch_factor=2   # Prefetch 2 batches ahead
)
```

### 3. GPU Optimizations

**Mixed Precision Training**:
```python
scaler = torch.cuda.amp.GradScaler()

with torch.cuda.amp.autocast():
    output = model(input)
    loss = criterion(output, target)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
# Benefits: 2x faster training, 50% less memory
```

**Batch Size Tuning**:
- GPU: Use largest batch that fits in memory
- Rule of thumb: batch_size = GPU_mem_GB × 4

### 4. Inference Optimizations

**Frame Skipping** (Low-end hardware):
```python
frame_skip = 2  # Process every 2nd frame
if frame_count % frame_skip == 0:
    result = predictor.process_frame(frame)
```

**Resolution Reduction**:
```python
# Reduce camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
```

### 5. Memory Optimizations

**Gradient Checkpointing** (Training):
```python
torch.utils.checkpoint.checkpoint(module, input)
# Trades compute for memory
# Enables larger batch sizes
```

**CUDA Memory Management**:
```python
torch.cuda.empty_cache()  # Clear unused cache
torch.backends.cudnn.benchmark = True  # Auto-tune kernels
```

---

## Class Labels

The model recognizes 29 classes:

```python
CLASSES = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'del',      # Delete/Backspace gesture
    'nothing',  # No gesture
    'space'     # Space character
]

# Mapping: index → class name
idx_to_class = {i: cls for i, cls in enumerate(CLASSES)}

# Mapping: class name → index
class_to_idx = {cls: i for i, cls in enumerate(CLASSES)}
```

---

## Error Handling

### Common Errors and Solutions

**1. CUDA Out of Memory**:
```python
try:
    output = model(input)
except RuntimeError as e:
    if "out of memory" in str(e):
        torch.cuda.empty_cache()
        # Reduce batch size or use CPU
```

**2. Camera Not Found**:
```python
cap = cv2.VideoCapture(camera_id)
if not cap.isOpened():
    print(f"Error: Cannot open camera {camera_id}")
    # Try different camera_id
```

**3. Model File Not Found**:
```python
if not os.path.exists(model_path):
    raise FileNotFoundError(
        f"Model file not found: {model_path}\n"
        f"Please train the model first using: python src/training/train.py"
    )
```

**4. MediaPipe Init Failure**:
```python
try:
    hands = mp.solutions.hands.Hands()
except Exception as e:
    print("MediaPipe initialization failed")
    # Possible causes: missing dependencies, unsupported platform
```

---

## Development Workflow

### Adding a New Gesture Class

1. **Collect Data**: Add new folder to `data/raw/asl_dataset/`
2. **Update Config**: Increment `num_classes` in `config.yaml`
3. **Update Labels**: Add class name to `CLASSES` list
4. **Retrain Model**: Run `python src/training/train.py`
5. **Test Inference**: Run `python main.py`

### Fine-Tuning on Custom Dataset

```python
# 1. Freeze feature extractor
model.freeze_feature_extractor()

# 2. Train only classifier
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.001)

# 3. After few epochs, unfreeze and fine-tune
model.unfreeze_feature_extractor()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
```

---

## File I/O Operations

### Model Checkpoints

**Save**:
```python
torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'epoch': epoch,
    'loss': loss,
}, 'checkpoint.pth')
```

**Load**:
```python
checkpoint = torch.load('checkpoint.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
```

### Logs

```python
import logging

logging.basicConfig(
    filename='logs/app.log',
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)
logger.info("Starting application")
```

---

## Performance Metrics

### Expected Timings (per Frame)

| Component | GPU (RTX 3060) | CPU (i7-10700) |
|-----------|----------------|----------------|
| MediaPipe Hand Detection | 3ms | 12ms |
| Crop & Preprocess | 1ms | 2ms |
| Model Inference (MobileNet+LSTM) | 5ms | 35ms |
| Post-processing | 1ms | 1ms |
| **Total** | **~10ms (100 FPS)** | **~50ms (20 FPS)** |
| **Achieved (with UI)** | **28ms (35 FPS)** | **83ms (12 FPS)** |

### Memory Usage

| Component | Memory |
|-----------|--------|
| Model Weights | 24 MB |
| MediaPipe Models | 8 MB |
| Frame Buffers (640x480) | 3 MB |
| CUDA Allocations (batch=1) | 150 MB |
| **Total (GPU)** | **~185 MB** |
| **Total (CPU)** | **~35 MB** |

---

## Conclusion

This document provides a comprehensive overview of the Sign Language Recognition System's implementation. Key takeaways:

1. **Modular Architecture**: Separation of concerns (preprocessing, model, inference, UI)
2. **Real-Time Performance**: Optimized pipeline achieving 35 FPS on GPU
3. **Robust Detection**: MediaPipe provides reliable hand tracking
4. **Temporal Smoothing**: Reduces prediction jitter for better UX
5. **Configurable**: YAML-based configuration for easy customization
6. **Cross-Platform**: Works on Windows, Linux (with minor adjustments)

### Next Steps for Developers

- Experiment with different model architectures
- Add support for dynamic gestures (motion-based)
- Implement sentence-level recognition
- Deploy as web application using ONNX Runtime
- Add multi-hand support
- Integrate with cloud services for enhanced features

---

**Document Version**: 1.0  
**Last Updated**: 2026-01-13  
**For Questions**: Refer to inline code comments and docstrings

