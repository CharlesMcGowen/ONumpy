#!/usr/bin/env python3
"""
NumPy Memory Usage Analysis
===========================

Analyzes memory usage patterns in NumPy operations to identify optimization opportunities.
"""

import sys
import tracemalloc
import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Any
import gc

# Add workspace root
workspace_root = Path(__file__).parent.parent.parent
if str(workspace_root) not in sys.path:
    sys.path.insert(0, str(workspace_root))


class NumPyMemoryProfiler:
    """Profile NumPy memory usage for common operations"""
    
    def __init__(self):
        self.results = []
        self.numpy_version = np.__version__
    
    def profile_operation(self, name: str, operation_func, *args, **kwargs):
        """Profile memory usage of a NumPy operation"""
        # Force garbage collection before measurement
        gc.collect()
        
        # Start memory tracing
        tracemalloc.start()
        
        # Execute operation
        result = operation_func(*args, **kwargs)
        
        # Get memory snapshot
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        # Store results
        profile_data = {
            'operation': name,
            'current_memory_mb': current / 1024 / 1024,
            'peak_memory_mb': peak / 1024 / 1024,
            'numpy_version': self.numpy_version,
            'result_shape': str(result.shape) if hasattr(result, 'shape') else 'N/A',
            'result_dtype': str(result.dtype) if hasattr(result, 'dtype') else 'N/A',
        }
        
        self.results.append(profile_data)
        return result, profile_data
    
    def analyze_array_creation(self):
        """Analyze memory usage of array creation operations"""
        print("🔍 Analyzing array creation operations...")
        
        sizes = [1000, 10000, 100000, 1000000]
        
        for size in sizes:
            # zeros
            _, data = self.profile_operation(
                f'zeros({size})',
                np.zeros,
                (size,)
            )
            print(f"  zeros({size}): {data['peak_memory_mb']:.2f} MB")
            
            # ones
            _, data = self.profile_operation(
                f'ones({size})',
                np.ones,
                (size,)
            )
            print(f"  ones({size}): {data['peak_memory_mb']:.2f} MB")
            
            # empty
            _, data = self.profile_operation(
                f'empty({size})',
                np.empty,
                (size,)
            )
            print(f"  empty({size}): {data['peak_memory_mb']:.2f} MB")
            
            # arange
            _, data = self.profile_operation(
                f'arange({size})',
                np.arange,
                size
            )
            print(f"  arange({size}): {data['peak_memory_mb']:.2f} MB")
    
    def analyze_matrix_operations(self):
        """Analyze memory usage of matrix operations"""
        print("\n🔍 Analyzing matrix operations...")
        
        sizes = [(100, 100), (1000, 1000), (2000, 2000)]
        
        for size in sizes:
            # Create test matrices
            a = np.random.rand(*size)
            b = np.random.rand(*size)
            
            # Matrix multiplication
            _, data = self.profile_operation(
                f'matmul({size[0]}x{size[1]})',
                np.matmul,
                a, b
            )
            print(f"  matmul({size[0]}x{size[1]}): {data['peak_memory_mb']:.2f} MB")
            
            # Dot product
            _, data = self.profile_operation(
                f'dot({size[0]}x{size[1]})',
                np.dot,
                a, b
            )
            print(f"  dot({size[0]}x{size[1]}): {data['peak_memory_mb']:.2f} MB")
    
    def analyze_inplace_operations(self):
        """Analyze memory savings from in-place operations"""
        print("\n🔍 Analyzing in-place operations...")
        
        size = 1000000
        arr = np.random.rand(size)
        
        # Regular operation (creates new array)
        _, data1 = self.profile_operation(
            'regular_add',
            lambda x: x + 1,
            arr
        )
        print(f"  Regular add: {data1['peak_memory_mb']:.2f} MB")
        
        # In-place operation
        _, data2 = self.profile_operation(
            'inplace_add',
            lambda x: x.__iadd__(1),
            arr.copy()
        )
        print(f"  In-place add: {data2['peak_memory_mb']:.2f} MB")
        print(f"  Memory saved: {data1['peak_memory_mb'] - data2['peak_memory_mb']:.2f} MB")
    
    def analyze_views_vs_copies(self):
        """Analyze memory efficiency of views vs copies"""
        print("\n🔍 Analyzing views vs copies...")
        
        size = 1000000
        arr = np.random.rand(size)
        
        # Slice (view)
        _, data1 = self.profile_operation(
            'slice_view',
            lambda x: x[::2],
            arr
        )
        print(f"  Slice (view): {data1['peak_memory_mb']:.2f} MB")
        
        # Copy
        _, data2 = self.profile_operation(
            'slice_copy',
            lambda x: x[::2].copy(),
            arr
        )
        print(f"  Slice (copy): {data2['peak_memory_mb']:.2f} MB")
        print(f"  Memory saved with view: {data2['peak_memory_mb'] - data1['peak_memory_mb']:.2f} MB")
    
    def run_full_analysis(self):
        """Run complete memory analysis"""
        print(f"📊 NumPy Memory Analysis - Version {self.numpy_version}\n")
        print("=" * 60)
        
        self.analyze_array_creation()
        self.analyze_matrix_operations()
        self.analyze_inplace_operations()
        self.analyze_views_vs_copies()
        
        print("\n" + "=" * 60)
        print("✅ Analysis complete!")
        
        return self.results
    
    def save_results(self, output_path: Path):
        """Save analysis results to JSON"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump({
                'numpy_version': self.numpy_version,
                'results': self.results
            }, f, indent=2)
        
        print(f"\n💾 Results saved to: {output_path}")


def main():
    """Main analysis entry point"""
    profiler = NumPyMemoryProfiler()
    results = profiler.run_full_analysis()
    
    # Save results
    output_dir = Path(__file__).parent.parent / 'analysis'
    output_path = output_dir / f'memory_analysis_numpy_{profiler.numpy_version}.json'
    profiler.save_results(output_path)
    
    return results


if __name__ == '__main__':
    main()

