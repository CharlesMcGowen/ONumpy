#!/usr/bin/env python3
"""
Basic usage examples for Onumpy
Demonstrates common patterns and best practices
"""
import sys
from pathlib import Path

# Add numpy_bridge to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from numpy_bridge import np
import numpy as np_standard  # For comparison

def example_1_basic_usage():
    """Example 1: Basic usage - works like NumPy"""
    print("=" * 60)
    print("Example 1: Basic Usage")
    print("=" * 60)
    
    # Create arrays - works exactly like NumPy
    arr1 = np.array([1, 2, 3, 4, 5])
    arr2 = np.array([6, 7, 8, 9, 10])
    
    # Standard operations
    result = arr1 + arr2
    print(f"arr1 + arr2 = {result}")
    
    # Mathematical operations
    result = np.sin(arr1)
    print(f"sin(arr1) = {result}")
    
    print()

def example_2_automatic_gpu():
    """Example 2: Automatic GPU acceleration"""
    print("=" * 60)
    print("Example 2: Automatic GPU Acceleration")
    print("=" * 60)
    
    if not np.GPU_AVAILABLE:
        print("⚠️  GPU not available, skipping GPU examples")
        return
    
    # Create large array
    large_array = np.random.rand(1000000).astype(np.float32)
    print(f"Created array of size: {large_array.size:,}")
    
    # This will automatically use GPU if array is large enough
    result = np.exp(large_array)
    print(f"Computed exp() on {large_array.size:,} elements")
    print(f"Result shape: {result.shape}, dtype: {result.dtype}")
    
    print()

def example_3_explicit_gpu():
    """Example 3: Explicit GPU methods"""
    print("=" * 60)
    print("Example 3: Explicit GPU Methods")
    print("=" * 60)
    
    if not np.GPU_AVAILABLE:
        print("⚠️  GPU not available, skipping GPU examples")
        return
    
    # Create arrays
    arr = np.random.rand(1000000).astype(np.float32)
    
    # Explicit GPU methods
    result_exp = np.gpu_exp(arr)
    result_log = np.gpu_log(arr + 1)  # +1 to avoid log(0)
    result_sin = np.gpu_sin(arr)
    
    print(f"Computed gpu_exp(), gpu_log(), gpu_sin()")
    print(f"Results shape: {result_exp.shape}")
    
    print()

def example_4_matrix_operations():
    """Example 4: Matrix operations"""
    print("=" * 60)
    print("Example 4: Matrix Operations")
    print("=" * 60)
    
    if not np.GPU_AVAILABLE:
        print("⚠️  GPU not available, skipping GPU examples")
        return
    
    # Create large matrices
    size = 2000
    a = np.random.rand(size, size).astype(np.float32)
    b = np.random.rand(size, size).astype(np.float32)
    
    print(f"Created matrices of size: {size}x{size}")
    
    # Matrix multiplication - automatically uses GPU for large matrices
    result = np.matmul(a, b)
    print(f"Computed matmul() - result shape: {result.shape}")
    
    # Explicit GPU matrix multiplication
    result_gpu = np.gpu_matmul(a, b)
    print(f"Computed gpu_matmul() - result shape: {result_gpu.shape}")
    
    print()

def example_5_performance_comparison():
    """Example 5: Performance comparison"""
    print("=" * 60)
    print("Example 5: Performance Comparison")
    print("=" * 60)
    
    if not np.GPU_AVAILABLE:
        print("⚠️  GPU not available, skipping performance comparison")
        return
    
    import time
    
    # Create large array
    size = 10000000
    arr = np.random.rand(size).astype(np.float32)
    print(f"Testing with array size: {size:,}")
    
    # NumPy (CPU) benchmark
    start = time.perf_counter()
    result_np = np_standard.exp(arr)
    time_np = (time.perf_counter() - start) * 1000
    
    # Onumpy (GPU) benchmark
    start = time.perf_counter()
    result_gpu = np.gpu_exp(arr)
    time_gpu = (time.perf_counter() - start) * 1000
    
    speedup = time_np / time_gpu if time_gpu > 0 else 0
    
    print(f"NumPy (CPU): {time_np:.2f} ms")
    print(f"Onumpy (GPU): {time_gpu:.2f} ms")
    print(f"Speedup: {speedup:.2f}x")
    
    # Verify results are similar
    max_diff = np_standard.abs(result_np - result_gpu).max()
    print(f"Max difference: {max_diff:.2e}")
    
    print()

def example_6_gpu_availability():
    """Example 6: Check GPU availability"""
    print("=" * 60)
    print("Example 6: GPU Availability")
    print("=" * 60)
    
    print(f"GPU Available: {np.GPU_AVAILABLE}")
    print(f"Custom NumPy Available: {np.CUSTOM_NUMPY_AVAILABLE}")
    
    if np.GPU_AVAILABLE:
        print("✅ GPU acceleration is enabled!")
        print("Large operations will automatically use GPU")
    else:
        print("⚠️  GPU acceleration not available")
        print("Operations will use CPU (standard NumPy)")
    
    print()

def main():
    """Run all examples"""
    print("\n" + "=" * 60)
    print("Onumpy - Basic Usage Examples")
    print("=" * 60 + "\n")
    
    example_1_basic_usage()
    example_2_automatic_gpu()
    example_3_explicit_gpu()
    example_4_matrix_operations()
    example_5_performance_comparison()
    example_6_gpu_availability()
    
    print("=" * 60)
    print("Examples completed!")
    print("=" * 60)

if __name__ == '__main__':
    main()

