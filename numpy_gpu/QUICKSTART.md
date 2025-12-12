# NumPy GPU - Quick Start Guide

## What We Built

A custom GPU-accelerated NumPy extension optimized for:
- **AMD RX 5700 XT** (RDNA1, wavefront 64, 20 CUs, 8GB VRAM)
- **Volkner training workloads** (Mamba SSM, Transformers)
- **Memory optimization** for large arrays

## Project Structure

```
numpy_gpu/
├── src/              # C source files
│   ├── gpu_dispatch.c      # GPU dispatch logic
│   ├── gpu_memory.c         # Memory management
│   ├── opencl_wrapper.c     # OpenCL integration
│   └── rocblas_wrapper.c    # rocBLAS integration
├── include/          # C headers
│   └── gpu_numpy.h          # Main API
├── kernels/          # OpenCL kernels
│   └── elementwise.cl        # GPU kernels
├── api/              # Python API
│   ├── __init__.py          # Main module
│   ├── gpu_array.py         # GPU array class
│   └── gpu_ops.py           # GPU operations
├── tests/            # Test suite
├── benchmarks/       # Performance tests
└── examples/         # Usage examples
```

## Features Implemented

### ✅ Core Infrastructure
- GPU detection (OpenCL, ROCm)
- GPU dispatch mechanism
- Memory management (CPU ↔ GPU)
- Python API structure

### 🔄 In Progress
- OpenCL kernel compilation
- Python C extension module
- GPU context initialization

### 📋 Planned
- rocBLAS integration for matrix ops
- Element-wise GPU kernels
- Reduction operations
- Volkner-specific optimizations

## Building

### Prerequisites
```bash
# Install dependencies
pip install numpy pyopencl

# For AMD GPU (ROCm)
# Ensure ROCm 5.7+ is installed
# rocBLAS should be at /opt/rocm/rocblas
```

### Build Steps
```bash
cd /mnt/webapps-nvme/numpy_optimization/numpy_gpu

# Build extension
python setup.py build_ext --inplace

# Or install
python setup.py install
```

## Usage

### Basic Usage
```python
import numpy_gpu as npg

# Create GPU array
arr = npg.array_gpu([1, 2, 3, 4, 5], device='gpu')

# Automatic GPU dispatch for large operations
result = npg.matmul(large_matrix_a, large_matrix_b)  # Uses GPU if large enough

# Element-wise operations
result = npg.gpu_exp(large_array)  # GPU-accelerated
```

### Volkner Integration
```python
import numpy_gpu as npg

# Training data on GPU
batch_size, seq_len, d_model = 64, 177, 256
input_data = npg.array_gpu(
    np.random.rand(batch_size, seq_len, d_model).astype(np.float32),
    device='gpu'
)

# Mamba SSM operations (automatic GPU dispatch)
result = npg.matmul(input_data, weight_matrix)
```

## Testing

```bash
# Run basic tests
python tests/test_basic.py

# Run benchmarks
python benchmarks/benchmark_matmul.py

# Try Volkner examples
python examples/volkner_integration_example.py
```

## Performance Expectations

### Matrix Operations (rocBLAS)
- **10-100x speedup** for matrices >1000x1000
- Reduced CPU memory usage
- Better GPU utilization

### Element-wise Operations (OpenCL)
- **50-500x speedup** for arrays >100K elements
- Parallel execution on 20 compute units
- Reduced CPU load

### Reductions
- **10-50x speedup** for arrays >1M elements
- Efficient GPU parallel reduction

## Next Steps

1. **Complete C extension compilation**
   - Fix any compilation errors
   - Link OpenCL and rocBLAS libraries
   - Test basic functionality

2. **Implement GPU operations**
   - Complete OpenCL kernel execution
   - Integrate rocBLAS for matrix ops
   - Test with real data

3. **Optimize for RDNA1**
   - Tune workgroup sizes (wavefront 64)
   - Optimize memory access patterns
   - Profile and optimize

4. **Volkner integration**
   - Test with actual Volkner training code
   - Measure performance improvements
   - Optimize for specific workloads

## Troubleshooting

### GPU Not Detected
- Check OpenCL installation: `clinfo`
- Verify ROCm installation: `/opt/rocm/bin/rocminfo`
- Check GPU drivers

### Compilation Errors
- Ensure NumPy development headers: `python -c "import numpy; print(numpy.get_include())"`
- Check OpenCL headers: `/usr/include/CL` or `/opt/rocm/opencl/include`
- Verify rocBLAS: `/opt/rocm/rocblas`

### Runtime Errors
- Check GPU memory availability
- Verify array sizes meet thresholds
- Check OpenCL/ROCm runtime

## Architecture Highlights

### GPU Dispatch
- Automatic CPU/GPU selection based on array size
- Configurable thresholds
- Fallback to CPU if GPU unavailable

### Memory Management
- Efficient CPU-GPU transfers
- Memory pooling (planned)
- Unified memory support (planned)

### RDNA1 Optimizations
- Wavefront size 64
- 20 compute units
- 8GB VRAM management
- Optimized kernel launch parameters

