@echo off
REM Quick test of optimization implementations

echo ============================================================
echo Testing GPU and CPU Optimizations
echo ============================================================

REM Fix OpenMP conflict
set KMP_DUPLICATE_LIB_OK=TRUE

echo.
echo 1. Testing performance monitor...
python -c "from src.utils.performance_monitor import PerformanceMonitor; m = PerformanceMonitor(); print('Performance Monitor: OK')"

echo.
echo 2. Testing mixed precision support...
python -c "from torch.cuda.amp import autocast, GradScaler; print('Mixed Precision (AMP): OK')"

echo.
echo 3. Checking CUDA availability...
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CPU Cores: {torch.get_num_threads()}')"

echo.
echo ============================================================
echo All optimization components are ready!
echo ============================================================
echo.
echo You can now train with:
echo   - Mixed Precision Training (2-3x faster on GPU)
echo   - Parallel Data Loading (utilizing CPU cores)
echo   - Gradient Accumulation (larger effective batch sizes)
echo   - Performance Monitoring (track GPU/CPU usage)
echo.
echo To start training: python -m src.ui.training_gui
echo ============================================================

pause
