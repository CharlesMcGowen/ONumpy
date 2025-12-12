#!/usr/bin/env python3
"""
Comprehensive benchmark suite for Onumpy
Generates markdown report with actual performance data
"""
import time
import numpy as np
import sys
from pathlib import Path
from datetime import datetime

# Add numpy_bridge to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from numpy_bridge import np as np_gpu
    GPU_AVAILABLE = np_gpu.GPU_AVAILABLE
    CUSTOM_NUMPY_AVAILABLE = np_gpu.CUSTOM_NUMPY_AVAILABLE
except ImportError:
    GPU_AVAILABLE = False
    CUSTOM_NUMPY_AVAILABLE = False
    np_gpu = None

def benchmark_operation(name, np_func, gpu_func, sizes, warmup=3, runs=10):
    """Benchmark a single operation"""
    results = []
    
    for size in sizes:
        # Create test data
        if 'matmul' in name.lower() or 'dot' in name.lower():
            a = np.random.rand(size, size).astype(np.float32)
            b = np.random.rand(size, size).astype(np.float32)
            test_data = (a, b)
        else:
            arr = np.random.rand(size).astype(np.float32)
            test_data = arr
        
        # Warmup
        for _ in range(warmup):
            if isinstance(test_data, tuple):
                _ = np_func(*test_data)
            else:
                _ = np_func(test_data)
        
        # NumPy benchmark
        times_np = []
        for _ in range(runs):
            start = time.perf_counter()
            if isinstance(test_data, tuple):
                result_np = np_func(*test_data)
            else:
                result_np = np_func(test_data)
            times_np.append((time.perf_counter() - start) * 1000)
        
        avg_np = np.mean(times_np)
        std_np = np.std(times_np)
        
        # GPU benchmark
        if GPU_AVAILABLE and gpu_func:
            times_gpu = []
            for _ in range(runs):
                try:
                    start = time.perf_counter()
                    if isinstance(test_data, tuple):
                        result_gpu = gpu_func(*test_data)
                    else:
                        result_gpu = gpu_func(test_data)
                    times_gpu.append((time.perf_counter() - start) * 1000)
                except Exception as e:
                    print(f"⚠️  GPU {name} failed for size {size}: {e}")
                    times_gpu = None
                    break
            
            if times_gpu:
                avg_gpu = np.mean(times_gpu)
                std_gpu = np.std(times_gpu)
                speedup = avg_np / avg_gpu if avg_gpu > 0 else 0
                
                results.append({
                    'size': size,
                    'numpy_ms': avg_np,
                    'numpy_std': std_np,
                    'gpu_ms': avg_gpu,
                    'gpu_std': std_gpu,
                    'speedup': speedup
                })
            else:
                results.append({
                    'size': size,
                    'numpy_ms': avg_np,
                    'numpy_std': std_np,
                    'gpu_ms': None,
                    'gpu_std': None,
                    'speedup': None
                })
        else:
            results.append({
                'size': size,
                'numpy_ms': avg_np,
                'numpy_std': std_np,
                'gpu_ms': None,
                'gpu_std': None,
                'speedup': None
            })
    
    return results

def generate_report(results_dict):
    """Generate markdown benchmark report"""
    report = f"""# Onumpy Performance Benchmarks

**Generated**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## System Information

- **Python**: {sys.version.split()[0]}
- **NumPy**: {np.__version__}
- **GPU Available**: {GPU_AVAILABLE}
- **Custom NumPy Available**: {CUSTOM_NUMPY_AVAILABLE}

## Results

"""
    
    for op_name, results in results_dict.items():
        report += f"### {op_name}\n\n"
        report += "| Array Size | NumPy (ms) | GPU (ms) | Speedup |\n"
        report += "|------------|------------|----------|----------|\n"
        
        for r in results:
            if r['speedup'] is not None:
                speedup_str = f"**{r['speedup']:.2f}x**"
                if r['speedup'] > 1:
                    speedup_str = f"✅ {speedup_str}"
                else:
                    speedup_str = f"⚠️  {speedup_str}"
                report += f"| {r['size']:,} | {r['numpy_ms']:.2f} ± {r['numpy_std']:.2f} | {r['gpu_ms']:.2f} ± {r['gpu_std']:.2f} | {speedup_str} |\n"
            else:
                report += f"| {r['size']:,} | {r['numpy_ms']:.2f} ± {r['numpy_std']:.2f} | N/A | N/A |\n"
        
        report += "\n"
    
    # Add summary
    all_speedups = []
    for results in results_dict.values():
        for r in results:
            if r['speedup'] is not None and r['speedup'] > 1:
                all_speedups.append(r['speedup'])
    
    if all_speedups:
        report += "## Summary\n\n"
        report += f"- **Average Speedup**: {np.mean(all_speedups):.2f}x\n"
        report += f"- **Maximum Speedup**: {np.max(all_speedups):.2f}x\n"
        report += f"- **Minimum Speedup**: {np.min(all_speedups):.2f}x\n"
        report += f"- **Operations Tested**: {len(results_dict)}\n"
    
    return report

def main():
    """Run all benchmarks"""
    print("=" * 80)
    print("Onumpy Comprehensive Benchmark Suite")
    print("=" * 80)
    print(f"GPU Available: {GPU_AVAILABLE}")
    print(f"Custom NumPy Available: {CUSTOM_NUMPY_AVAILABLE}")
    print()
    
    results = {}
    
    # Matrix multiplication
    if GPU_AVAILABLE and np_gpu:
        print("Benchmarking matrix multiplication...")
        try:
            gpu_matmul = getattr(np_gpu, 'gpu_matmul', None)
            if gpu_matmul:
                results['Matrix Multiplication'] = benchmark_operation(
                    'matmul',
                    np.matmul,
                    gpu_matmul,
                    [100, 500, 1000, 2000]
                )
        except Exception as e:
            print(f"⚠️  Matrix multiplication benchmark failed: {e}")
    
    # Element-wise operations
    ops = [
        ('exp', np.exp),
        ('log', lambda x: np.log(x + 1)),  # +1 to avoid log(0)
        ('sin', np.sin),
        ('cos', np.cos),
    ]
    
    for op_name, np_func in ops:
        if GPU_AVAILABLE and np_gpu:
            print(f"Benchmarking element-wise {op_name}...")
            try:
                gpu_func = getattr(np_gpu, f'gpu_{op_name}', None)
                if gpu_func:
                    results[f'Element-wise {op_name}'] = benchmark_operation(
                        op_name,
                        np_func,
                        gpu_func,
                        [10000, 100000, 1000000, 10000000]
                    )
            except Exception as e:
                print(f"⚠️  {op_name} benchmark failed: {e}")
    
    # Generate report
    if results:
        report = generate_report(results)
        
        # Save report
        report_path = Path(__file__).parent.parent / 'docs' / 'BENCHMARKS.md'
        report_path.parent.mkdir(exist_ok=True)
        report_path.write_text(report)
        
        print("\n" + "=" * 80)
        print(f"✅ Benchmark report saved to: {report_path}")
        print("=" * 80)
        print("\n" + report)
    else:
        print("\n⚠️  No benchmarks completed. Check GPU availability and installation.")
        return 1
    
    return 0

if __name__ == '__main__':
    sys.exit(main())

