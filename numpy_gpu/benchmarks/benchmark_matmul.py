#!/usr/bin/env python3
"""
Benchmark matrix multiplication: NumPy vs NumPy GPU
"""

import time
import numpy as np
import sys

# Try to import our GPU extension
try:
    import numpy_gpu as npg
    GPU_AVAILABLE = npg.GPU_AVAILABLE
except ImportError:
    GPU_AVAILABLE = False
    npg = None

def benchmark_matmul(sizes=[100, 500, 1000, 2000, 5000]):
    """Benchmark matrix multiplication for different sizes"""
    print("=" * 80)
    print("Matrix Multiplication Benchmark")
    print("=" * 80)
    print(f"{'Size':<10} {'NumPy (ms)':<15} {'GPU (ms)':<15} {'Speedup':<15} {'Status':<20}")
    print("-" * 80)
    
    results = []
    
    for size in sizes:
        # Create test matrices
        a = np.random.rand(size, size).astype(np.float32)
        b = np.random.rand(size, size).astype(np.float32)
        
        # NumPy benchmark
        num_runs = 3
        times_np = []
        for _ in range(num_runs):
            start = time.time()
            result_np = np.matmul(a, b)
            times_np.append((time.time() - start) * 1000)  # Convert to ms
        
        avg_time_np = np.mean(times_np)
        
        # GPU benchmark (if available)
        if GPU_AVAILABLE and npg:
            times_gpu = []
            for _ in range(num_runs):
                try:
                    start = time.time()
                    result_gpu = npg.matmul(a, b)
                    times_gpu.append((time.time() - start) * 1000)
                except Exception as e:
                    print(f"⚠️  GPU matmul failed for size {size}: {e}")
                    times_gpu = None
                    break
            
            if times_gpu:
                avg_time_gpu = np.mean(times_gpu)
                speedup = avg_time_np / avg_time_gpu if avg_time_gpu > 0 else 0
                status = "✅ GPU" if speedup > 1 else "⚠️  CPU faster"
                
                print(f"{size:<10} {avg_time_np:<15.2f} {avg_time_gpu:<15.2f} {speedup:<15.2f}x {status:<20}")
                results.append({
                    'size': size,
                    'numpy_ms': avg_time_np,
                    'gpu_ms': avg_time_gpu,
                    'speedup': speedup
                })
            else:
                print(f"{size:<10} {avg_time_np:<15.2f} {'N/A':<15} {'N/A':<15} {'❌ Failed':<20}")
        else:
            print(f"{size:<10} {avg_time_np:<15.2f} {'N/A':<15} {'N/A':<15} {'⏭️  GPU N/A':<20}")
            results.append({
                'size': size,
                'numpy_ms': avg_time_np,
                'gpu_ms': None,
                'speedup': None
            })
    
    print("=" * 80)
    return results

def benchmark_elementwise(sizes=[10000, 100000, 1000000, 10000000]):
    """Benchmark element-wise operations"""
    print("\n" + "=" * 80)
    print("Element-wise Operations Benchmark (exp)")
    print("=" * 80)
    print(f"{'Size':<15} {'NumPy (ms)':<15} {'GPU (ms)':<15} {'Speedup':<15} {'Status':<20}")
    print("-" * 80)
    
    results = []
    
    for size in sizes:
        # Create test array
        arr = np.random.rand(size).astype(np.float32)
        
        # NumPy benchmark
        num_runs = 3
        times_np = []
        for _ in range(num_runs):
            start = time.time()
            result_np = np.exp(arr)
            times_np.append((time.time() - start) * 1000)
        
        avg_time_np = np.mean(times_np)
        
        # GPU benchmark (if available)
        if GPU_AVAILABLE and npg:
            times_gpu = []
            for _ in range(num_runs):
                try:
                    start = time.time()
                    result_gpu = npg.gpu_exp(arr)
                    times_gpu.append((time.time() - start) * 1000)
                except Exception as e:
                    times_gpu = None
                    break
            
            if times_gpu:
                avg_time_gpu = np.mean(times_gpu)
                speedup = avg_time_np / avg_time_gpu if avg_time_gpu > 0 else 0
                status = "✅ GPU" if speedup > 1 else "⚠️  CPU faster"
                
                print(f"{size:<15} {avg_time_np:<15.2f} {avg_time_gpu:<15.2f} {speedup:<15.2f}x {status:<20}")
                results.append({
                    'size': size,
                    'numpy_ms': avg_time_np,
                    'gpu_ms': avg_time_gpu,
                    'speedup': speedup
                })
            else:
                print(f"{size:<15} {avg_time_np:<15.2f} {'N/A':<15} {'N/A':<15} {'❌ Failed':<20}")
        else:
            print(f"{size:<15} {avg_time_np:<15.2f} {'N/A':<15} {'N/A':<15} {'⏭️  GPU N/A':<20}")
    
    print("=" * 80)
    return results

def main():
    """Run all benchmarks"""
    print("\n🚀 NumPy GPU Benchmark Suite")
    print(f"GPU Available: {GPU_AVAILABLE}\n")
    
    # Run benchmarks
    matmul_results = benchmark_matmul()
    elementwise_results = benchmark_elementwise()
    
    # Summary
    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    
    if GPU_AVAILABLE:
        print("✅ GPU extension is available")
        print("📊 Check results above for performance comparisons")
    else:
        print("⚠️  GPU extension not available")
        print("   Build the extension with: python setup.py build_ext --inplace")
    
    return 0

if __name__ == '__main__':
    sys.exit(main())

