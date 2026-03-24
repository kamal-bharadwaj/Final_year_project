"""
Training Worker - Background thread for model training

Runs training in a separate QThread to keep the GUI responsive.
Emits signals for real-time progress updates.
"""

import os
import sys
import json
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from PyQt5.QtCore import QThread, pyqtSignal, QObject
except ImportError:
    # Fallback for running without PyQt5
    class QThread:
        pass
    class QObject:
        pass
    def pyqtSignal(*args):
        return None

from src.models.algorithm_registry import AlgorithmRegistry
from src.utils.exceptions import TrainingError
from src.utils.performance_monitor import PerformanceMonitor


class TrainingSignals(QObject):
    """Signals emitted during training for GUI updates"""
    epoch_complete = pyqtSignal(dict)      # epoch metrics
    batch_complete = pyqtSignal(dict)      # batch progress
    training_complete = pyqtSignal(dict)   # final results
    training_error = pyqtSignal(str)       # error message
    log_message = pyqtSignal(str)          # log text
    status_update = pyqtSignal(str)        # status bar text


class TrainingWorker(QThread):
    """
    Background training worker.
    
    Runs the training loop in a separate thread, emitting signals
    for real-time GUI updates.
    
    Args:
        algorithm_name: Name of algorithm from registry
        config: Training configuration dict
        train_loader: Training data loader
        val_loader: Validation data loader
        results_dir: Directory to save results
    """
    
    def __init__(self, algorithm_name, config, train_loader, val_loader,
                 results_dir=None):
        super().__init__()
        self.signals = TrainingSignals()
        
        self.algorithm_name = algorithm_name
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self._stop_requested = False
        
        # Performance optimizations
        self.use_amp = config.get('use_amp', True) and torch.cuda.is_available()
        self.grad_accumulation_steps = config.get('grad_accumulation_steps', 1)
        self.performance_monitor = PerformanceMonitor()
        
        # Results directory
        if results_dir is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            results_dir = os.path.join(
                'data', 'results', f'{algorithm_name}_{timestamp}'
            )
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Training state
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        self.device = None
        self.scaler = None  # For mixed precision training
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'learning_rates': [], 'epoch_times': []
        }
        self.best_val_acc = 0.0
        self.best_epoch = 0
    
    def stop(self):
        """Request training to stop after current epoch"""
        self._stop_requested = True
    
    def run(self):
        """Main training loop (runs in background thread)"""
        try:
            self._setup()
            self._train()
            self._save_final_results()
        except Exception as e:
            error_msg = f"Training error: {str(e)}\n{traceback.format_exc()}"
            self.signals.training_error.emit(error_msg)
    
    def _setup(self):
        """Initialize model, optimizer, criterion"""
        self.signals.status_update.emit("Setting up model...")
        self.signals.log_message.emit(f"📦 Loading algorithm: {self.algorithm_name}")
        
        # Print performance info
        self.performance_monitor.print_startup_info()
        
        # Device
        device_pref = self.config.get('device', 'auto')
        if device_pref == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device_pref)
        self.signals.log_message.emit(f"🖥️ Device: {self.device}")
        
        # Mixed precision setup
        if self.use_amp:
            self.scaler = GradScaler()
            self.signals.log_message.emit("⚡ Mixed Precision (AMP): Enabled")
        else:
            self.signals.log_message.emit("⚡ Mixed Precision (AMP): Disabled")
            
        if self.grad_accumulation_steps > 1:
            self.signals.log_message.emit(f"📊 Gradient Accumulation: {self.grad_accumulation_steps} steps")
        
        # Create model
        num_classes = self.config.get('num_classes', 29)
        self.model = AlgorithmRegistry.create(
            self.algorithm_name, num_classes=num_classes
        )
        self.model = self.model.to(self.device)
        
        # Log model info
        if hasattr(self.model, 'count_parameters'):
            params = self.model.count_parameters()
            self.signals.log_message.emit(
                f"📊 Parameters: {params['trainable']:,} trainable / {params['total']:,} total"
            )
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        lr = self.config.get('learning_rate', 0.001)
        optimizer_name = self.config.get('optimizer', 'Adam')
        
        if optimizer_name == 'Adam':
            self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        elif optimizer_name == 'AdamW':
            self.optimizer = optim.AdamW(self.model.parameters(), lr=lr)
        elif optimizer_name == 'SGD':
            self.optimizer = optim.SGD(
                self.model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4
            )
        elif optimizer_name == 'RMSprop':
            self.optimizer = optim.RMSprop(self.model.parameters(), lr=lr)
        else:
            self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        self.signals.log_message.emit(f"⚙️ Optimizer: {optimizer_name}, LR: {lr}")
        
        # LR Scheduler
        patience = self.config.get('patience', 10)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=patience // 2
        )
        
        # Save config
        config_path = os.path.join(self.results_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump({
                'algorithm': self.algorithm_name,
                'config': {k: v for k, v in self.config.items() 
                          if isinstance(v, (int, float, str, bool))},
                'device': str(self.device),
                'timestamp': datetime.now().isoformat()
            }, f, indent=2)
    
    def _train(self):
        """Run training for specified epochs"""
        epochs = self.config.get('epochs', 50)
        patience = self.config.get('patience', 10)
        no_improve_count = 0
        
        self.signals.log_message.emit(f"\n🚀 Starting training for {epochs} epochs...")
        self.signals.log_message.emit(f"   Early stopping patience: {patience}")
        
        for epoch in range(1, epochs + 1):
            if self._stop_requested:
                self.signals.log_message.emit("\n⏹️ Training stopped by user")
                break
            
            epoch_start = time.time()
            
            # Train one epoch
            train_loss, train_acc = self._train_epoch(epoch, epochs)
            
            # Validate
            val_loss, val_acc = self._validate(epoch, epochs)
            
            epoch_time = time.time() - epoch_start
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['learning_rates'].append(current_lr)
            self.history['epoch_times'].append(epoch_time)
            
            # Check improvement
            improved = val_acc > self.best_val_acc
            if improved:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                no_improve_count = 0
                # Save best model (full checkpoint with metadata)
                model_path = os.path.join(self.results_dir, 'model_best.pth')
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'algorithm_name': self.algorithm_name,
                    'val_acc': val_acc,
                    'epoch': epoch,
                    'num_classes': self.config.get('num_classes', 29),
                }, model_path)
                self.signals.log_message.emit(f"   💾 Best model saved! (acc: {val_acc:.2f}%)")
            else:
                no_improve_count += 1
            
            # LR scheduling
            self.scheduler.step(val_loss)
            
            # Emit epoch results
            epoch_data = {
                'epoch': epoch,
                'total_epochs': epochs,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'best_val_acc': self.best_val_acc,
                'best_epoch': self.best_epoch,
                'epoch_time': epoch_time,
                'learning_rate': current_lr,
                'improved': improved
            }
            self.signals.epoch_complete.emit(epoch_data)
            
            # Log
            marker = "⬆️" if improved else "  "
            self.signals.log_message.emit(
                f"   {marker} Epoch {epoch}/{epochs} | "
                f"Train: {train_loss:.4f}/{train_acc:.1f}% | "
                f"Val: {val_loss:.4f}/{val_acc:.1f}% | "
                f"Time: {epoch_time:.1f}s"
            )
            
            # Early stopping
            if no_improve_count >= patience:
                self.signals.log_message.emit(
                    f"\n⏸️ Early stopping at epoch {epoch} "
                    f"(no improvement for {patience} epochs)"
                )
                break
    
    def _train_epoch(self, epoch, total_epochs):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        self.signals.status_update.emit(f"Training epoch {epoch}/{total_epochs}...")
        
        # Start epoch timing
        num_samples = len(self.train_loader.dataset)
        self.performance_monitor.training_metrics.start_epoch(num_samples)
        
        # Zero gradients at start if using gradient accumulation
        if self.grad_accumulation_steps > 1:
            self.optimizer.zero_grad()
        
        for batch_idx, (inputs, targets) in enumerate(self.train_loader):
            if self._stop_requested:
                break
            
            # Profile data loading
            self.performance_monitor.dataloader_profiler.data_ready()
            
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            
            # Zero gradients (if not using gradient accumulation)
            if self.grad_accumulation_steps == 1:
                self.optimizer.zero_grad()
            
            # Mixed precision forward pass
            if self.use_amp:
                with autocast():
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
                
                # Scale loss for gradient accumulation
                loss = loss / self.grad_accumulation_steps
                
                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                
                # Optimizer step (every N accumulation steps)
                if (batch_idx + 1) % self.grad_accumulation_steps == 0:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    if self.grad_accumulation_steps > 1:
                        self.optimizer.zero_grad()
            else:
                # Standard training without AMP
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                loss = loss / self.grad_accumulation_steps
                loss.backward()
                
                if (batch_idx + 1) % self.grad_accumulation_steps == 0:
                    self.optimizer.step()
                    if self.grad_accumulation_steps > 1:
                        self.optimizer.zero_grad()
            
            # Profile compute time
            self.performance_monitor.dataloader_profiler.compute_done()
            self.performance_monitor.dataloader_profiler.start_batch()
            
            # Track metrics
            running_loss += loss.item() * self.grad_accumulation_steps
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Emit batch progress
            if (batch_idx + 1) % 10 == 0 or batch_idx == len(self.train_loader) - 1:
                self.signals.batch_complete.emit({
                    'epoch': epoch,
                    'batch': batch_idx + 1,
                    'total_batches': len(self.train_loader),
                    'loss': loss.item() * self.grad_accumulation_steps,
                    'acc': 100.0 * correct / total
                })
        
        # End epoch timing
        self.performance_monitor.training_metrics.end_epoch()
        
        avg_loss = running_loss / len(self.train_loader) if len(self.train_loader) > 0 else 0
        accuracy = 100.0 * correct / total if total > 0 else 0
        return avg_loss, accuracy
    
    def _validate(self, epoch, total_epochs):
        """Validate the model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        self.signals.status_update.emit(f"Validating epoch {epoch}/{total_epochs}...")
        
        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                
                # Use AMP for validation too (faster inference)
                if self.use_amp:
                    with autocast():
                        outputs = self.model(inputs)
                        loss = self.criterion(outputs, targets)
                else:
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        # Clear GPU cache after validation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        avg_loss = running_loss / len(self.val_loader) if len(self.val_loader) > 0 else 0
        accuracy = 100.0 * correct / total if total > 0 else 0
        return avg_loss, accuracy
    
    def _save_final_results(self):
        """Save training history and emit completion signal"""
        # Save training log
        log_path = os.path.join(self.results_dir, 'training_log.json')
        with open(log_path, 'w') as f:
            json.dump({
                'algorithm': self.algorithm_name,
                'history': self.history,
                'best_val_acc': self.best_val_acc,
                'best_epoch': self.best_epoch,
                'total_epochs_run': len(self.history['train_loss']),
                'completed_at': datetime.now().isoformat()
            }, f, indent=2)
        
        self.signals.log_message.emit(f"\n📁 Results saved to: {self.results_dir}")
        self.signals.log_message.emit(
            f"🏆 Best validation accuracy: {self.best_val_acc:.2f}% (epoch {self.best_epoch})"
        )
        
        # Emit completion
        self.signals.training_complete.emit({
            'algorithm': self.algorithm_name,
            'best_val_acc': self.best_val_acc,
            'best_epoch': self.best_epoch,
            'results_dir': self.results_dir,
            'history': self.history
        })
