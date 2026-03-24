"""
Performance Monitoring Utilities for Training

Provides GPU monitoring, data loading profiling, and training metrics tracking
to help identify bottlenecks and measure optimization improvements.
"""

import time
import os
from typing import Dict, Optional, List
from datetime import datetime
import torch


class GPUMonitor:
    """Monitor GPU utilization, memory usage, and performance metrics"""
    
    def __init__(self):
        self.cuda_available = torch.cuda.is_available()
        self.device_count = torch.cuda.device_count() if self.cuda_available else 0
        self.device_name = torch.cuda.get_device_name(0) if self.cuda_available else "N/A"
        
    def get_gpu_memory_info(self, device_id: int = 0) -> Dict[str, float]:
        """
        Get current GPU memory usage
        
        Args:
            device_id: CUDA device ID
            
        Returns:
            Dict with allocated, reserved, and free memory in MB
        """
        if not self.cuda_available:
            return {
                'allocated_mb': 0.0,
                'reserved_mb': 0.0,
                'free_mb': 0.0,
                'total_mb': 0.0
            }
        
        allocated = torch.cuda.memory_allocated(device_id) / 1024**2
        reserved = torch.cuda.memory_reserved(device_id) / 1024**2
        total = torch.cuda.get_device_properties(device_id).total_memory / 1024**2
        free = total - allocated
        
        return {
            'allocated_mb': allocated,
            'reserved_mb': reserved,
            'free_mb': free,
            'total_mb': total
        }
    
    def get_gpu_utilization(self) -> Optional[float]:
        """
        Get current GPU utilization percentage (if available)
        
        Note: Requires nvidia-ml-py3 package for detailed GPU stats
        Returns None if not available
        """
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            pynvml.nvmlShutdown()
            return util.gpu
        except Exception:
            return None
    
    def print_gpu_info(self):
        """Print GPU information and current status"""
        if not self.cuda_available:
            print("🖥️  No CUDA GPU available - using CPU")
            return
        
        print(f"\n{'='*60}")
        print(f"🖥️  GPU Information")
        print(f"{'='*60}")
        print(f"Device: {self.device_name}")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"Number of GPUs: {self.device_count}")
        
        mem_info = self.get_gpu_memory_info()
        print(f"\n💾 Memory Status:")
        print(f"  Total:     {mem_info['total_mb']:.0f} MB")
        print(f"  Allocated: {mem_info['allocated_mb']:.0f} MB")
        print(f"  Free:      {mem_info['free_mb']:.0f} MB")
        print(f"{'='*60}\n")


class DataLoaderProfiler:
    """Profile data loading performance to identify bottlenecks"""
    
    def __init__(self):
        self.data_load_times = []
        self.compute_times = []
        self.batch_start_time = None
        self.data_ready_time = None
        
    def start_batch(self):
        """Mark start of batch (before data loading)"""
        self.batch_start_time = time.perf_counter()
        
    def data_ready(self):
        """Mark data loading complete"""
        self.data_ready_time = time.perf_counter()
        if self.batch_start_time:
            load_time = self.data_ready_time - self.batch_start_time
            self.data_load_times.append(load_time)
            
    def compute_done(self):
        """Mark compute (forward + backward) complete"""
        if self.data_ready_time:
            compute_time = time.perf_counter() - self.data_ready_time
            self.compute_times.append(compute_time)
            
    def get_summary(self) -> Dict[str, float]:
        """Get profiling summary statistics"""
        if not self.data_load_times:
            return {}
            
        avg_load = sum(self.data_load_times) / len(self.data_load_times)
        avg_compute = sum(self.compute_times) / len(self.compute_times) if self.compute_times else 0
        
        total_time = avg_load + avg_compute
        load_pct = (avg_load / total_time * 100) if total_time > 0 else 0
        compute_pct = (avg_compute / total_time * 100) if total_time > 0 else 0
        
        return {
            'avg_data_load_ms': avg_load * 1000,
            'avg_compute_ms': avg_compute * 1000,
            'data_load_pct': load_pct,
            'compute_pct': compute_pct,
            'total_batches': len(self.data_load_times)
        }
    
    def reset(self):
        """Reset all collected metrics"""
        self.data_load_times.clear()
        self.compute_times.clear()
        self.batch_start_time = None
        self.data_ready_time = None


class TrainingMetrics:
    """Track and calculate training performance metrics"""
    
    def __init__(self):
        self.epoch_times = []
        self.samples_per_epoch = []
        self.epoch_start_time = None
        
    def start_epoch(self, num_samples: int):
        """Mark start of epoch"""
        self.epoch_start_time = time.perf_counter()
        self.samples_per_epoch.append(num_samples)
        
    def end_epoch(self):
        """Mark end of epoch and record time"""
        if self.epoch_start_time:
            epoch_time = time.perf_counter() - self.epoch_start_time
            self.epoch_times.append(epoch_time)
            self.epoch_start_time = None
            
    def get_throughput(self, epoch_idx: int = -1) -> float:
        """
        Calculate throughput (samples/second) for given epoch
        
        Args:
            epoch_idx: Epoch index (-1 for last epoch)
            
        Returns:
            Samples per second
        """
        if not self.epoch_times or not self.samples_per_epoch:
            return 0.0
            
        samples = self.samples_per_epoch[epoch_idx]
        time_sec = self.epoch_times[epoch_idx]
        
        return samples / time_sec if time_sec > 0 else 0.0
    
    def get_avg_epoch_time(self) -> float:
        """Get average time per epoch in seconds"""
        if not self.epoch_times:
            return 0.0
        return sum(self.epoch_times) / len(self.epoch_times)
    
    def get_estimated_time_remaining(self, current_epoch: int, total_epochs: int) -> float:
        """
        Estimate remaining training time based on average epoch time
        
        Args:
            current_epoch: Current epoch number
            total_epochs: Total number of epochs
            
        Returns:
            Estimated remaining time in seconds
        """
        avg_time = self.get_avg_epoch_time()
        remaining_epochs = total_epochs - current_epoch
        return avg_time * remaining_epochs
    
    def format_time(self, seconds: float) -> str:
        """Format seconds into human-readable string"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            mins = int(seconds / 60)
            secs = int(seconds % 60)
            return f"{mins}m {secs}s"
        else:
            hours = int(seconds / 3600)
            mins = int((seconds % 3600) / 60)
            return f"{hours}h {mins}m"


class PerformanceMonitor:
    """
    Unified performance monitoring for training
    
    Combines GPU monitoring, data loading profiling, and training metrics
    """
    
    def __init__(self):
        self.gpu_monitor = GPUMonitor()
        self.dataloader_profiler = DataLoaderProfiler()
        self.training_metrics = TrainingMetrics()
        
    def print_startup_info(self):
        """Print system information at training start"""
        self.gpu_monitor.print_gpu_info()
        
        print(f"🔧 PyTorch Configuration:")
        print(f"  PyTorch version: {torch.__version__}")
        print(f"  CPU threads: {torch.get_num_threads()}")
        print(f"  cuDNN enabled: {torch.backends.cudnn.enabled}")
        print(f"  cuDNN version: {torch.backends.cudnn.version() if torch.backends.cudnn.enabled else 'N/A'}")
        print()
        
    def get_performance_summary(self, epoch: int, total_epochs: int) -> str:
        """
        Generate performance summary string
        
        Args:
            epoch: Current epoch
            total_epochs: Total epochs
            
        Returns:
            Formatted summary string
        """
        lines = []
        
        # GPU memory
        if self.gpu_monitor.cuda_available:
            mem = self.gpu_monitor.get_gpu_memory_info()
            lines.append(f"GPU Memory: {mem['allocated_mb']:.0f}/{mem['total_mb']:.0f} MB")
        
        # Throughput
        throughput = self.training_metrics.get_throughput()
        if throughput > 0:
            lines.append(f"Throughput: {throughput:.1f} samples/sec")
        
        # Time estimate
        time_remaining = self.training_metrics.get_estimated_time_remaining(epoch, total_epochs)
        if time_remaining > 0:
            formatted_time = self.training_metrics.format_time(time_remaining)
            lines.append(f"ETA: {formatted_time}")
        
        # Data loading stats
        dl_stats = self.dataloader_profiler.get_summary()
        if dl_stats:
            lines.append(f"Data Load: {dl_stats['data_load_pct']:.1f}% | Compute: {dl_stats['compute_pct']:.1f}%")
        
        return " | ".join(lines)


# Convenience function
def create_performance_monitor() -> PerformanceMonitor:
    """Factory function to create a performance monitor"""
    return PerformanceMonitor()


if __name__ == "__main__":
    # Test the monitoring utilities
    monitor = PerformanceMonitor()
    monitor.print_startup_info()
    
    if monitor.gpu_monitor.cuda_available:
        print("Testing GPU monitoring...")
        mem_info = monitor.gpu_monitor.get_gpu_memory_info()
        print(f"GPU Memory: {mem_info}")
        
        util = monitor.gpu_monitor.get_gpu_utilization()
        if util:
            print(f"GPU Utilization: {util}%")
    
    print("\n✅ Performance monitoring utilities initialized successfully!")
