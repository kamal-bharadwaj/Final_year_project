"""
Training GUI - PyQt5 Dashboard for Dynamic Algorithm Training

Features:
- Algorithm selection dropdown (all 8 registered algorithms)
- Dynamic parameter controls (epochs, batch size, LR, optimizer, etc.)
- Dataset auto-detection from data/raw/ folder
- Real-time training progress with live charts
- Auto-save results per training run
- Launch comparison dialog for saved runs
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QLabel, QComboBox, QSpinBox, QDoubleSpinBox, QPushButton,
    QTextEdit, QProgressBar, QSplitter, QMessageBox, QFrame,
    QGridLayout, QFileDialog, QApplication, QSizePolicy
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QColor, QPalette, QIcon

try:
    import matplotlib
    matplotlib.use('Qt5Agg')
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from src.models.algorithm_registry import AlgorithmRegistry
from src.training.training_worker import TrainingWorker
from src.training.comparison_report import ComparisonReport, get_available_results

# Determine optimal number of worker threads for data loading
def get_optimal_num_workers():
    """Calculate optimal number of data loading workers"""
    try:
        cpu_count = os.cpu_count() or 1
        # Use CPU count - 1, capped at 8 to avoid overhead
        # On Windows, keep it conservative to avoid multiprocessing issues
        optimal = min(cpu_count - 1, 8)
        return max(optimal, 2) if optimal > 0 else 0
    except Exception:
        return 4  # Safe default


# ─────────────────────── Style Constants ───────────────────────

STYLE_SHEET = """
QMainWindow {
    background-color: #0f172a;
}
QGroupBox {
    font-weight: bold;
    font-size: 13px;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 20px;
    background-color: #1e293b;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QLabel {
    color: #cbd5e1;
    font-size: 12px;
}
QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #334155;
    color: #e2e8f0;
    border: 1px solid #475569;
    border-radius: 4px;
    padding: 4px 8px;
    min-height: 28px;
    font-size: 12px;
}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {
    border-color: #60a5fa;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QPushButton {
    font-size: 13px;
    font-weight: bold;
    border-radius: 6px;
    padding: 8px 20px;
    min-height: 36px;
}
QPushButton#startBtn {
    background-color: #22c55e;
    color: white;
    border: none;
}
QPushButton#startBtn:hover {
    background-color: #16a34a;
}
QPushButton#startBtn:disabled {
    background-color: #4b5563;
    color: #9ca3af;
}
QPushButton#stopBtn {
    background-color: #ef4444;
    color: white;
    border: none;
}
QPushButton#stopBtn:hover {
    background-color: #dc2626;
}
QPushButton#compareBtn {
    background-color: #8b5cf6;
    color: white;
    border: none;
}
QPushButton#compareBtn:hover {
    background-color: #7c3aed;
}
QProgressBar {
    border: 1px solid #475569;
    border-radius: 4px;
    background-color: #334155;
    text-align: center;
    color: #e2e8f0;
    min-height: 22px;
    font-size: 11px;
}
QProgressBar::chunk {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #3b82f6, stop:1 #8b5cf6);
    border-radius: 3px;
}
QTextEdit {
    background-color: #1e293b;
    color: #94a3b8;
    border: 1px solid #334155;
    border-radius: 6px;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 11px;
    padding: 8px;
}
"""


class LiveChart(QWidget):
    """Real-time training chart widget using matplotlib"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        if not HAS_MATPLOTLIB:
            layout = QVBoxLayout(self)
            layout.addWidget(QLabel("matplotlib not available for charts"))
            return
        
        self.figure = Figure(figsize=(8, 3.5), facecolor='#1e293b')
        self.canvas = FigureCanvas(self.figure)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)
        
        # Data storage
        self.epochs = []
        self.train_loss = []
        self.val_loss = []
        self.train_acc = []
        self.val_acc = []
        
        self._setup_axes()
    
    def _setup_axes(self):
        self.figure.clear()
        self.ax_loss = self.figure.add_subplot(121)
        self.ax_acc = self.figure.add_subplot(122)
        
        for ax in [self.ax_loss, self.ax_acc]:
            ax.set_facecolor('#1e293b')
            ax.tick_params(colors='#94a3b8', labelsize=8)
            ax.spines['bottom'].set_color('#475569')
            ax.spines['left'].set_color('#475569')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.grid(True, alpha=0.15, color='#475569')
        
        self.ax_loss.set_title('Loss', color='#e2e8f0', fontsize=10, fontweight='bold')
        self.ax_acc.set_title('Accuracy (%)', color='#e2e8f0', fontsize=10, fontweight='bold')
        try:
            self.figure.tight_layout(pad=2.5)
        except Exception:
            pass
        self.canvas.draw()
    
    def update_chart(self, epoch_data):
        """Update chart with new epoch data"""
        if not HAS_MATPLOTLIB:
            return
        
        self.epochs.append(epoch_data['epoch'])
        self.train_loss.append(epoch_data['train_loss'])
        self.val_loss.append(epoch_data['val_loss'])
        self.train_acc.append(epoch_data['train_acc'])
        self.val_acc.append(epoch_data['val_acc'])
        
        self.ax_loss.clear()
        self.ax_acc.clear()
        
        # Re-setup axes appearance
        for ax in [self.ax_loss, self.ax_acc]:
            ax.set_facecolor('#1e293b')
            ax.tick_params(colors='#94a3b8', labelsize=8)
            ax.spines['bottom'].set_color('#475569')
            ax.spines['left'].set_color('#475569')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.grid(True, alpha=0.15, color='#475569')
        
        # Plot loss
        self.ax_loss.plot(self.epochs, self.train_loss, '#60a5fa', label='Train', linewidth=1.5)
        self.ax_loss.plot(self.epochs, self.val_loss, '#f472b6', label='Val', linewidth=2)
        self.ax_loss.set_title('Loss', color='#e2e8f0', fontsize=10, fontweight='bold')
        self.ax_loss.legend(fontsize=7, facecolor='#1e293b', edgecolor='#475569',
                           labelcolor='#94a3b8')
        
        # Plot accuracy
        self.ax_acc.plot(self.epochs, self.train_acc, '#60a5fa', label='Train', linewidth=1.5)
        self.ax_acc.plot(self.epochs, self.val_acc, '#34d399', label='Val', linewidth=2)
        self.ax_acc.set_title('Accuracy (%)', color='#e2e8f0', fontsize=10, fontweight='bold')
        self.ax_acc.legend(fontsize=7, facecolor='#1e293b', edgecolor='#475569',
                           labelcolor='#94a3b8')
        
        self.figure.tight_layout(pad=2.0)
        self.canvas.draw()
    
    def reset(self):
        """Clear all data"""
        self.epochs.clear()
        self.train_loss.clear()
        self.val_loss.clear()
        self.train_acc.clear()
        self.val_acc.clear()
        self._setup_axes()


class TrainingGUI(QMainWindow):
    """
    Main Training Dashboard Window.
    
    Allows dynamic selection of algorithm, dataset, and hyperparameters
    for training with real-time visual feedback.
    """
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SLR Training Dashboard")
        self.setMinimumSize(1100, 750)
        self.setStyleSheet(STYLE_SHEET)
        
        self.worker = None
        self._is_training = False
        
        self._build_ui()
        self._populate_algorithms()
        self._detect_datasets()
    
    # ─────────────────────── UI Construction ───────────────────────
    
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setSpacing(8)
        main_layout.setContentsMargins(12, 8, 12, 8)
        
        # Title bar
        title_label = QLabel("SLR Multi-Algorithm Training Dashboard")
        title_label.setFont(QFont("Segoe UI", 16, QFont.Bold))
        title_label.setStyleSheet("color: #f1f5f9; padding: 4px 0;")
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)
        
        # Top section: Config panels
        top_splitter = QSplitter(Qt.Horizontal)
        top_splitter.addWidget(self._build_algorithm_panel())
        top_splitter.addWidget(self._build_params_panel())
        top_splitter.addWidget(self._build_stats_panel())
        top_splitter.setSizes([320, 360, 320])
        main_layout.addWidget(top_splitter)
        
        # Middle section: Chart
        self.chart = LiveChart()
        chart_group = QGroupBox("Training Progress")
        chart_layout = QVBoxLayout(chart_group)
        chart_layout.addWidget(self.chart)
        main_layout.addWidget(chart_group)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setFormat("Ready")
        self.progress_bar.setValue(0)
        main_layout.addWidget(self.progress_bar)
        
        # Bottom section: Log + Buttons
        bottom_layout = QHBoxLayout()
        
        # Log panel
        log_group = QGroupBox("📝 Training Log")
        log_layout = QVBoxLayout(log_group)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(140)
        log_layout.addWidget(self.log_text)
        bottom_layout.addWidget(log_group, stretch=3)
        
        # Buttons panel
        btn_layout = QVBoxLayout()
        btn_layout.setSpacing(8)
        
        self.start_btn = QPushButton("▶  Start Training")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.clicked.connect(self.start_training)
        btn_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("⏹  Stop")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_training)
        btn_layout.addWidget(self.stop_btn)
        
        self.compare_btn = QPushButton("📊  Compare Results")
        self.compare_btn.setObjectName("compareBtn")
        self.compare_btn.clicked.connect(self.open_comparison)
        btn_layout.addWidget(self.compare_btn)
        
        btn_layout.addStretch()
        bottom_layout.addLayout(btn_layout, stretch=1)
        
        main_layout.addLayout(bottom_layout)
    
    def _build_algorithm_panel(self):
        group = QGroupBox("Algorithm Selection")
        layout = QGridLayout(group)
        layout.setSpacing(8)
        
        # Algorithm dropdown
        layout.addWidget(QLabel("Algorithm:"), 0, 0)
        self.algo_combo = QComboBox()
        self.algo_combo.currentTextChanged.connect(self._on_algorithm_changed)
        layout.addWidget(self.algo_combo, 0, 1)
        
        # Algorithm info labels
        layout.addWidget(QLabel("Author:"), 1, 0)
        self.author_label = QLabel("-")
        self.author_label.setStyleSheet("color: #60a5fa;")
        layout.addWidget(self.author_label, 1, 1)
        
        layout.addWidget(QLabel("Type:"), 2, 0)
        self.type_label = QLabel("-")
        self.type_label.setStyleSheet("color: #34d399;")
        layout.addWidget(self.type_label, 2, 1)
        
        layout.addWidget(QLabel("Input Size:"), 3, 0)
        self.size_label = QLabel("-")
        layout.addWidget(self.size_label, 3, 1)
        
        # Description
        layout.addWidget(QLabel("Description:"), 4, 0)
        self.desc_label = QLabel("-")
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        layout.addWidget(self.desc_label, 4, 1)
        
        # Dataset selection
        layout.addWidget(QLabel("Dataset:"), 5, 0)
        self.dataset_combo = QComboBox()
        layout.addWidget(self.dataset_combo, 5, 1)
        
        layout.setRowStretch(6, 1)
        return group
    
    def _build_params_panel(self):
        group = QGroupBox("⚙️ Training Parameters")
        layout = QGridLayout(group)
        layout.setSpacing(8)
        
        # Epochs
        layout.addWidget(QLabel("Epochs:"), 0, 0)
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 500)
        self.epochs_spin.setValue(50)
        layout.addWidget(self.epochs_spin, 0, 1)
        
        # Batch Size
        layout.addWidget(QLabel("Batch Size:"), 1, 0)
        self.batch_combo = QComboBox()
        self.batch_combo.addItems(['8', '16', '32', '64', '128'])
        self.batch_combo.setCurrentText('32')
        layout.addWidget(self.batch_combo, 1, 1)
        
        # Learning Rate
        layout.addWidget(QLabel("Learning Rate:"), 2, 0)
        self.lr_combo = QComboBox()
        self.lr_combo.addItems(['0.1', '0.01', '0.001', '0.0001', '0.00001'])
        self.lr_combo.setCurrentText('0.001')
        layout.addWidget(self.lr_combo, 2, 1)
        
        # Optimizer
        layout.addWidget(QLabel("Optimizer:"), 3, 0)
        self.optim_combo = QComboBox()
        self.optim_combo.addItems(['Adam', 'AdamW', 'SGD', 'RMSprop'])
        layout.addWidget(self.optim_combo, 3, 1)
        
        # Early Stop Patience
        layout.addWidget(QLabel("ES Patience:"), 4, 0)
        self.patience_spin = QSpinBox()
        self.patience_spin.setRange(3, 100)
        self.patience_spin.setValue(10)
        layout.addWidget(self.patience_spin, 4, 1)
        
        # Device
        layout.addWidget(QLabel("Device:"), 5, 0)
        self.device_combo = QComboBox()
        devices = ['Auto']
        if torch.cuda.is_available():
            devices.append('CUDA')
        devices.append('CPU')
        self.device_combo.addItems(devices)
        layout.addWidget(self.device_combo, 5, 1)
        
        # Num Classes
        layout.addWidget(QLabel("Classes:"), 6, 0)
        self.classes_spin = QSpinBox()
        self.classes_spin.setRange(2, 1000)
        self.classes_spin.setValue(29)
        layout.addWidget(self.classes_spin, 6, 1)
        
        # Mixed Precision
        layout.addWidget(QLabel("Mixed Precision:"), 7, 0)
        self.amp_combo = QComboBox()
        self.amp_combo.addItems(['Auto', 'Enabled', 'Disabled'])
        self.amp_combo.setCurrentText('Auto')
        layout.addWidget(self.amp_combo, 7, 1)
        
        # Gradient Accumulation Steps
        layout.addWidget(QLabel("Grad Accum:"), 8, 0)
        self.grad_accum_combo = QComboBox()
        self.grad_accum_combo.addItems(['1', '2', '4', '8'])
        layout.addWidget(self.grad_accum_combo, 8, 1)
        
        # Num Workers
        layout.addWidget(QLabel("Data Workers:"), 9, 0)
        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(0, 16)
        self.workers_spin.setValue(get_optimal_num_workers())
        self.workers_spin.setToolTip("Number of parallel data loading workers (0 = single-threaded)")
        layout.addWidget(self.workers_spin, 9, 1)
        
        layout.setRowStretch(10, 1)
        return group
    
    def _build_stats_panel(self):
        group = QGroupBox("📈 Current Stats")
        layout = QGridLayout(group)
        layout.setSpacing(10)
        
        stats_style = "font-size: 18px; font-weight: bold; color: {};"
        label_style = "font-size: 11px; color: #64748b;"
        
        # Train Loss
        layout.addWidget(self._make_stat_label("Train Loss", label_style), 0, 0)
        self.train_loss_val = QLabel("—")
        self.train_loss_val.setStyleSheet(stats_style.format('#60a5fa'))
        self.train_loss_val.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.train_loss_val, 1, 0)
        
        # Val Loss
        layout.addWidget(self._make_stat_label("Val Loss", label_style), 0, 1)
        self.val_loss_val = QLabel("—")
        self.val_loss_val.setStyleSheet(stats_style.format('#f472b6'))
        self.val_loss_val.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.val_loss_val, 1, 1)
        
        # Train Acc
        layout.addWidget(self._make_stat_label("Train Acc", label_style), 2, 0)
        self.train_acc_val = QLabel("—")
        self.train_acc_val.setStyleSheet(stats_style.format('#60a5fa'))
        self.train_acc_val.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.train_acc_val, 3, 0)
        
        # Val Acc
        layout.addWidget(self._make_stat_label("Val Acc", label_style), 2, 1)
        self.val_acc_val = QLabel("—")
        self.val_acc_val.setStyleSheet(stats_style.format('#34d399'))
        self.val_acc_val.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.val_acc_val, 3, 1)
        
        # Best Acc
        layout.addWidget(self._make_stat_label("Best Val Acc", label_style), 4, 0)
        self.best_acc_val = QLabel("—")
        self.best_acc_val.setStyleSheet(stats_style.format('#fbbf24'))
        self.best_acc_val.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.best_acc_val, 5, 0)
        
        # Epoch
        layout.addWidget(self._make_stat_label("Epoch", label_style), 4, 1)
        self.epoch_val = QLabel("—")
        self.epoch_val.setStyleSheet(stats_style.format('#c084fc'))
        self.epoch_val.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.epoch_val, 5, 1)
        
        layout.setRowStretch(6, 1)
        return group
    
    def _make_stat_label(self, text, style):
        lbl = QLabel(text)
        lbl.setStyleSheet(style)
        lbl.setAlignment(Qt.AlignCenter)
        return lbl
    
    # ─────────────────────── Population ───────────────────────
    
    def _populate_algorithms(self):
        """Fill algorithm dropdown from registry"""
        algorithms = AlgorithmRegistry.list_algorithms()
        self.algo_combo.clear()
        for algo in algorithms:
            self.algo_combo.addItem(
                f"{algo['name']}", 
                algo['id']
            )
        if algorithms:
            self._on_algorithm_changed()
    
    def _on_algorithm_changed(self):
        """Update info labels when algorithm is selected"""
        algo_id = self.algo_combo.currentData()
        if not algo_id:
            return
        
        try:
            info = AlgorithmRegistry.get_info(algo_id)
            self.author_label.setText(info.get('author', '-'))
            self.type_label.setText(info.get('input_type', '-').upper())
            self.size_label.setText(f"{info.get('input_size', (0,0))}")
            self.desc_label.setText(info.get('description', '-'))
        except Exception:
            pass
    
    def _detect_datasets(self):
        """Auto-detect available datasets from data/raw/"""
        self.dataset_combo.clear()
        
        datasets_dir = Path('data/raw')
        if datasets_dir.exists():
            for subdir in sorted(datasets_dir.iterdir()):
                if subdir.is_dir():
                    # Count classes (subdirectories)
                    num_classes = len([d for d in subdir.iterdir() if d.is_dir()])
                    if num_classes > 0:
                        self.dataset_combo.addItem(
                            f"{subdir.name} ({num_classes} classes)",
                            str(subdir)
                        )
        
        if self.dataset_combo.count() == 0:
            self.dataset_combo.addItem("No datasets found — add folders to data/raw/")
    
    # ─────────────────────── Training Control ───────────────────────
    
    def start_training(self):
        """Start training with current configuration"""
        if self._is_training:
            return
        
        algo_id = self.algo_combo.currentData()
        dataset_path = self.dataset_combo.currentData()
        
        if not algo_id:
            QMessageBox.warning(self, "Error", "Please select an algorithm.")
            return
        
        if not dataset_path or not os.path.isdir(str(dataset_path)):
            QMessageBox.warning(self, "Error",
                "No valid dataset found. Please add dataset folders to data/raw/")
            return
        
        # Build config
        config = {
            'epochs': self.epochs_spin.value(),
            'batch_size': int(self.batch_combo.currentText()),
            'learning_rate': float(self.lr_combo.currentText()),
            'optimizer': self.optim_combo.currentText(),
            'patience': self.patience_spin.value(),
            'device': self.device_combo.currentText().lower(),
            'num_classes': self.classes_spin.value(),
            'use_amp': self._get_amp_setting(),
            'grad_accumulation_steps': int(self.grad_accum_combo.currentText()),
            'num_workers': self.workers_spin.value()
        }
        
        # Get input size for this algorithm
        try:
            algo_info = AlgorithmRegistry.get_info(algo_id)
            input_size = algo_info.get('input_size', (224, 224))
        except Exception:
            input_size = (224, 224)
        
        # Create data loaders
        try:
            num_workers = config.get('num_workers', get_optimal_num_workers())
            train_loader, val_loader = self._create_data_loaders(
                dataset_path, config['batch_size'], input_size, num_workers
            )
        except Exception as e:
            QMessageBox.critical(self, "Dataset Error", f"Failed to load dataset:\n{str(e)}")
            return
        
        # Reset chart
        self.chart.reset()
        self.log_text.clear()
        self._reset_stats()
        
        # Create worker
        self.worker = TrainingWorker(algo_id, config, train_loader, val_loader)
        self.worker.signals.epoch_complete.connect(self._on_epoch_complete)
        self.worker.signals.batch_complete.connect(self._on_batch_complete)
        self.worker.signals.training_complete.connect(self._on_training_complete)
        self.worker.signals.training_error.connect(self._on_training_error)
        self.worker.signals.log_message.connect(self._on_log_message)
        self.worker.signals.status_update.connect(self._on_status_update)
        
        # Update UI state
        self._is_training = True
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.algo_combo.setEnabled(False)
        
        self._on_log_message(f"🎯 Algorithm: {algo_info.get('name', algo_id)}")
        self._on_log_message(f"📂 Dataset: {dataset_path}")
        self._on_log_message(f"⚙️ Config: {json.dumps(config, indent=2)}")
        
        self.worker.start()
    
    def stop_training(self):
        """Stop training after current epoch"""
        if self.worker:
            self.worker.stop()
            self.stop_btn.setEnabled(False)
            self._on_log_message("⏹️ Stopping after current epoch...")
    
    def _create_data_loaders(self, dataset_path, batch_size, input_size, num_workers=None):
        """Create train/val data loaders from dataset directory"""
        if num_workers is None:
            num_workers = get_optimal_num_workers()
            
        transform = transforms.Compose([
            transforms.Resize(input_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Load full dataset
        full_dataset = datasets.ImageFolder(dataset_path, transform=transform)
        
        # Split 80/20
        total = len(full_dataset)
        train_size = int(0.8 * total)
        val_size = total - train_size
        
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        # Apply val transform (no augmentation for validation)
        # Note: random_split doesn't support different transforms per subset easily,
        # so we keep the same transform for simplicity
        
        # Determine if we should use persistent workers
        use_persistent = num_workers > 0 and torch.cuda.is_available()
        
        # DataLoader configuration for optimal performance
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=use_persistent,
            prefetch_factor=2 if num_workers > 0 else None,
            multiprocessing_context='spawn' if num_workers > 0 else None  # Windows compatibility
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=batch_size, 
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=use_persistent,
            prefetch_factor=2 if num_workers > 0 else None,
            multiprocessing_context='spawn' if num_workers > 0 else None
        )
        
        # Update num_classes if auto-detected
        num_classes = len(full_dataset.classes)
        self.classes_spin.setValue(num_classes)
        self._on_log_message(f"📊 Dataset: {total} images, {num_classes} classes")
        self._on_log_message(f"   Train: {train_size} | Val: {val_size}")
        self._on_log_message(f"   Workers: {num_workers} | Prefetch: {2 if num_workers > 0 else 0}")
        
        return train_loader, val_loader
    
    def _get_amp_setting(self) -> bool:
        """Determine AMP setting from combo box"""
        amp_text = self.amp_combo.currentText()
        if amp_text == 'Auto':
            return torch.cuda.is_available()
        elif amp_text == 'Enabled':
            return True
        else:  # 'Disabled'
            return False
    
    # ─────────────────────── Signal Handlers ───────────────────────
    
    def _on_epoch_complete(self, data):
        """Handle epoch completion signal"""
        self.chart.update_chart(data)
        
        # Update stats
        self.train_loss_val.setText(f"{data['train_loss']:.4f}")
        self.val_loss_val.setText(f"{data['val_loss']:.4f}")
        self.train_acc_val.setText(f"{data['train_acc']:.1f}%")
        self.val_acc_val.setText(f"{data['val_acc']:.1f}%")
        self.best_acc_val.setText(f"{data['best_val_acc']:.1f}%")
        self.epoch_val.setText(f"{data['epoch']}/{data['total_epochs']}")
        
        # Update progress
        progress = int(100 * data['epoch'] / data['total_epochs'])
        self.progress_bar.setValue(progress)
        self.progress_bar.setFormat(
            f"Epoch {data['epoch']}/{data['total_epochs']} — "
            f"Best: {data['best_val_acc']:.1f}%"
        )
    
    def _on_batch_complete(self, data):
        """Handle batch completion signal"""
        batch_progress = int(100 * data['batch'] / data['total_batches'])
        epoch = data['epoch']
        self.progress_bar.setFormat(
            f"Epoch {epoch} — Batch {data['batch']}/{data['total_batches']} "
            f"({batch_progress}%)"
        )
    
    def _on_training_complete(self, data):
        """Handle training completion"""
        self._is_training = False
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.algo_combo.setEnabled(True)
        
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat(
            f"✅ Complete — Best: {data['best_val_acc']:.1f}% (Epoch {data['best_epoch']})"
        )
        
        QMessageBox.information(self, "Training Complete",
            f"🏆 Training finished!\n\n"
            f"Algorithm: {data['algorithm']}\n"
            f"Best Val Accuracy: {data['best_val_acc']:.2f}%\n"
            f"Best Epoch: {data['best_epoch']}\n\n"
            f"Results saved to:\n{data['results_dir']}")
    
    def _on_training_error(self, error_msg):
        """Handle training error"""
        self._is_training = False
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.algo_combo.setEnabled(True)
        
        self.progress_bar.setFormat("❌ Error occurred")
        self._on_log_message(f"\n❌ ERROR: {error_msg}")
        
        QMessageBox.critical(self, "Training Error", 
            f"An error occurred during training:\n\n{error_msg[:500]}")
    
    def _on_log_message(self, message):
        """Append message to log"""
        self.log_text.append(message)
        # Auto-scroll to bottom
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
    
    def _on_status_update(self, status):
        """Update progress bar text"""
        if not self._is_training:
            return
        self.progress_bar.setFormat(status)
    
    def _reset_stats(self):
        """Reset all stat labels"""
        for lbl in [self.train_loss_val, self.val_loss_val, 
                     self.train_acc_val, self.val_acc_val,
                     self.best_acc_val, self.epoch_val]:
            lbl.setText("—")
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Starting...")
    
    # ─────────────────────── Comparison ───────────────────────
    
    def open_comparison(self):
        """Open comparison dialog for saved training runs"""
        from src.ui.comparison_dialog import ComparisonDialog
        dialog = ComparisonDialog(self)
        dialog.exec_()


def launch_training_gui():
    """Launch the Training GUI as standalone application"""
    app = QApplication.instance() or QApplication(sys.argv)
    window = TrainingGUI()
    window.show()
    return app.exec_()


if __name__ == '__main__':
    launch_training_gui()
