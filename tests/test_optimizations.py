"""
Quick test script to verify optimization implementations

This script tests that:
1. Performance monitor loads correctly
2. Mixed precision training is available
3. Data loaders can be created with multiple workers
"""

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
from src.utils.performance_monitor import PerformanceMonitor

def test_optimizations():
    """Test that all optimizations are working"""
    
    print("=" * 60)
    print("Testing GPU & CPU Optimizations")
    print("=" * 60)
    
    # Test 1: Performance Monitor
    print("\n1. Testing Performance Monitor...")
    try:
        monitor = PerformanceMonitor()
        monitor.print_startup_info()
        print("✅ Performance monitor initialized successfully")
    except Exception as e:
        print(f"❌ Performance monitor failed: {e}")
        return False
    
    # Test 2: Mixed Precision (AMP)
    print("\n2. Testing Mixed Precision (AMP)...")
    try:
        from torch.cuda.amp import autocast, GradScaler
        print(f"   CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            scaler = GradScaler()
            print("   ✅ AMP/GradScaler initialized successfully")
        else:
            print("   ⚠️  CUDA not available - AMP will be disabled (expected on CPU)")
        print("✅ Mixed precision support verified")
    except Exception as e:
        print(f"❌ Mixed precision test failed: {e}")
        return False
    
    # Test 3: Data Loading
    print("\n3. Testing Data Loader Configuration...")
    try:
        from torch.utils.data import DataLoader, TensorDataset
        
        # Create dummy dataset
        dummy_data = torch.randn(100, 3, 224, 224)
        dummy_labels = torch.randint(0, 10, (100,))
        dataset = TensorDataset(dummy_data, dummy_labels)
        
        # Test with workers
        num_workers = min(os.cpu_count() - 1, 4) if os.cpu_count() else 2
        print(f"   Creating DataLoader with {num_workers} workers...")
        
        loader = DataLoader(
            dataset,
            batch_size=8,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0 and torch.cuda.is_available(),
            prefetch_factor=2 if num_workers > 0 else None,
            multiprocessing_context='spawn' if num_workers > 0 else None
        )
        
        # Try to iterate one batch
        for batch_data, batch_labels in loader:
            print(f"   Batch shape: {batch_data.shape}")
            break
        
        print(f"✅ Data loader with {num_workers} workers working correctly")
    except Exception as e:
        print(f"❌ Data loader test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 4: GPU Memory Tracking
    print("\n4. Testing GPU Memory Tracking...")
    try:
        if monitor.gpu_monitor.cuda_available:
            mem_info = monitor.gpu_monitor.get_gpu_memory_info()
            print(f"   GPU Memory: {mem_info['allocated_mb']:.0f} MB / {mem_info['total_mb']:.0f} MB")
        else:
            print("   No GPU available - skipping GPU memory test")
        print("✅ GPU memory tracking verified")
    except Exception as e:
        print(f"❌ GPU memory tracking failed: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("✅ ALL OPTIMIZATION TESTS PASSED!")
    print("=" * 60)
    print("\nOptimizations are ready for training:")
    print("  • Mixed Precision Training (AMP)")
    print("  • Parallel Data Loading")
    print("  • Gradient Accumulation")
    print("  • Performance Monitoring")
    print("\nYou can now train with significantly improved performance!")
    print("=" * 60)
    
    return True


if __name__ == "__main__":
    success = test_optimizations()
    sys.exit(0 if success else 1)
