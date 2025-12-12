# NumPy GPU - Custom GPU-Accelerated NumPy Extension

## Overview

Custom NumPy extension with GPU acceleration optimized for:
- **AMD RX 5700 XT** (RDNA1 architecture)
- **Volkner training workloads** (Mamba SSM, Transformers)
- **Memory optimization** for large arrays

## Architecture

```
numpy_gpu/
├── src/              # C/C++ source files
│   ├── gpu_dispatch.c      # GPU dispatch mechanism
│   ├── gpu_memory.c         # GPU memory management
│   ├── rocblas_wrapper.c    # rocBLAS integration
│   └── opencl_wrapper.c     # OpenCL integration
├── include/          # Header files
│   ├── gpu_numpy.h          # Main API
│   └── gpu_dispatch.h       # Dispatch functions
├── kernels/          # OpenCL kernels
│   ├── elementwise.cl       # Element-wise operations
│   ├── reduction.cl         # Reduction operations
│   └── matrix.cl            # Matrix operations
├── api/              # Python API
│   ├── __init__.py          # Main module
│   ├── gpu_array.py         # GPU array class
│   └── gpu_ops.py           # GPU operations
├── tests/            # Test suite
└── benchmarks/       # Performance benchmarks
```

## Features

### Phase 1: Core Infrastructure
- ✅ GPU detection (OpenCL, ROCm)
- ✅ GPU dispatch mechanism
- ✅ Memory management (CPU ↔ GPU)

### Phase 2: Matrix Operations
- 🔄 rocBLAS integration
- 🔄 `matmul` GPU acceleration
- 🔄 `dot` product GPU acceleration

### Phase 3: Element-wise Operations
- 🔄 OpenCL kernels for arithmetic
- 🔄 OpenCL kernels for math functions
- 🔄 Automatic dispatch for large arrays

### Phase 4: Reductions
- 🔄 GPU parallel reduction
- 🔄 Optimized for RDNA1 wavefront

### Phase 5: Volkner Integration
- 🔄 Mamba SSM GPU acceleration
- 🔄 Transformer operations
- 🔄 Training data optimization

## AMD RX 5700 XT Optimizations

- **Wavefront size**: 64 (native)
- **Compute units**: 20
- **VRAM**: 8GB
- **Memory bandwidth**: Optimized for contiguous access
- **Kernel optimization**: RDNA1-specific tuning

## Usage

```python
import numpy_gpu as npg

# Create GPU array
arr = npg.array([1, 2, 3, 4, 5], device='gpu')

# Automatic GPU dispatch for large operations
result = npg.matmul(large_matrix_a, large_matrix_b)  # Uses GPU automatically

# Element-wise operations
result = npg.exp(large_array)  # GPU-accelerated if large enough

# Memory management
arr.to_cpu()  # Transfer to CPU
arr.to_gpu()  # Transfer to GPU
```

## Integration with Volkner

This extension is designed to work seamlessly with Volkner:
- Drop-in replacement for NumPy operations
- Automatic GPU dispatch
- Memory optimization for training workloads
- RDNA1-optimized kernels

## Building

```bash
cd numpy_gpu
python setup.py build_ext --inplace
```

## Dependencies

- NumPy (base)
- PyOpenCL (for OpenCL support)
- rocBLAS (for AMD GPU BLAS)
- ROCm 5.7+ (for AMD GPU support)

