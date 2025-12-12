# Installation Guide

This guide will help you install Onumpy and set up GPU acceleration on your AMD GPU.

## Prerequisites

### System Requirements
- **OS**: Linux (Ubuntu 20.04+ recommended)
- **GPU**: AMD GPU with ROCm support
  - Tested on: AMD RX 5700 XT (RDNA1)
  - Other RDNA/RDNA2/RDNA3 GPUs should work
- **Python**: 3.8 or higher
- **RAM**: 8GB+ recommended
- **VRAM**: 4GB+ recommended

### Install ROCm

#### Ubuntu/Debian

```bash
# Add ROCm repository
wget https://repo.radeon.com/rocm/rocm.gpg.key -O - | sudo apt-key add -
echo 'deb [arch=amd64] https://repo.radeon.com/rocm/apt/5.7/ jammy main' | sudo tee /etc/apt/sources.list.d/rocm.list

# Update package list
sudo apt update

# Install ROCm
sudo apt install rocm-dev rocm-libs rocblas

# Add user to render group (for GPU access)
sudo usermod -a -G render $USER
sudo usermod -a -G video $USER

# Log out and back in for group changes to take effect
```

#### Verify ROCm Installation

```bash
# Check ROCm installation
/opt/rocm/bin/rocminfo

# Check OpenCL
clinfo | grep "Device Name"

# Should show your AMD GPU
```

### Install Python Dependencies

```bash
# Install NumPy and PyOpenCL
pip install numpy>=2.0 pyopencl>=2023.1

# Or use requirements file (if available)
pip install -r requirements.txt
```

## Installation Steps

### Option 1: Development Installation (Recommended)

```bash
# Clone repository
# NOTE: Replace YOUR_GITHUB_USERNAME with your actual GitHub username
git clone https://github.com/YOUR_GITHUB_USERNAME/Onumpy.git
cd Onumpy

# Build the GPU extension
cd numpy_gpu
python setup.py build_ext --inplace

# Install in development mode
python setup.py install --user
```

### Option 2: System Installation

```bash
# Clone repository
# NOTE: Replace YOUR_GITHUB_USERNAME with your actual GitHub username
git clone https://github.com/YOUR_GITHUB_USERNAME/Onumpy.git
cd Onumpy

# Build and install
cd numpy_gpu
python setup.py build_ext
sudo python setup.py install
```

### Option 3: Pip Installation (When Available)

```bash
# Once published to PyPI
pip install onumpy
```

## Verify Installation

### Test GPU Detection

```python
# Test GPU availability
python -c "from numpy_bridge import np; print(f'GPU Available: {np.GPU_AVAILABLE}')"
```

Expected output:
```
GPU Available: True
```

### Run Basic Tests

```bash
cd numpy_gpu
python tests/test_basic.py
```

### Run Benchmarks

```bash
cd numpy_gpu/benchmarks
python benchmark_matmul.py
```

## Troubleshooting

### GPU Not Detected

**Problem**: `GPU_AVAILABLE` returns `False`

**Solutions**:
1. Verify ROCm installation:
   ```bash
   /opt/rocm/bin/rocminfo
   ```

2. Check OpenCL:
   ```bash
   clinfo
   ```

3. Verify user permissions:
   ```bash
   groups  # Should include 'render' and 'video'
   ```

4. Check GPU drivers:
   ```bash
   lspci | grep -i amd
   ```

5. Try reinitializing:
   ```python
   import pyopencl as cl
   platforms = cl.get_platforms()
   for platform in platforms:
       print(platform.name)
       devices = platform.get_devices()
       for device in devices:
           print(f"  {device.name}")
   ```

### Compilation Errors

**Problem**: `setup.py build_ext` fails

**Solutions**:
1. Install NumPy development headers:
   ```bash
   pip install numpy[dev]
   # Or
   sudo apt install python3-numpy-dev
   ```

2. Verify OpenCL headers:
   ```bash
   ls /opt/rocm/opencl/include/CL/cl.h
   # Or
   ls /usr/include/CL/cl.h
   ```

3. Check rocBLAS (optional but recommended):
   ```bash
   ls /opt/rocm/rocblas/include/rocblas.h
   ```

4. Install build dependencies:
   ```bash
   sudo apt install build-essential python3-dev
   ```

5. Check compiler:
   ```bash
   gcc --version
   ```

### Runtime Errors

**Problem**: Operations fail at runtime

**Solutions**:
1. Check GPU memory:
   ```python
   import pyopencl as cl
   ctx = cl.create_some_context()
   print(f"Max memory: {ctx.devices[0].max_mem_alloc_size / 1024**3:.2f} GB")
   ```

2. Verify array sizes meet thresholds:
   - Element-wise: >100K elements
   - Matrix ops: >1M elements
   - Reductions: >1M elements

3. Check OpenCL/ROCm runtime:
   ```bash
   /opt/rocm/bin/rocminfo
   ```

### Import Errors

**Problem**: `ImportError` when importing `numpy_bridge`

**Solutions**:
1. Verify installation:
   ```bash
   python -c "import sys; print(sys.path)"
   ```

2. Add to Python path:
   ```python
   import sys
   from pathlib import Path
   sys.path.insert(0, str(Path('/path/to/Onumpy')))
   ```

3. Reinstall:
   ```bash
   cd numpy_gpu
   python setup.py install --force
   ```

## Performance Tuning

### Optimize for Your GPU

Edit thresholds in `numpy_bridge.py`:

```python
# Adjust based on your GPU and workload
GPU_THRESHOLD_ELEMENTWISE = 100000  # 100K elements
GPU_THRESHOLD_REDUCTION = 1000000    # 1M elements
GPU_THRESHOLD_MATMUL = 1000 * 1000   # 1M elements
```

### Memory Management

For large workloads, monitor GPU memory:

```python
from numpy_bridge import np

# Check GPU memory usage
if np.GPU_AVAILABLE:
    # Monitor memory in your application
    # Consider batch processing for very large arrays
    pass
```

## Next Steps

1. **Run Benchmarks**: See [BENCHMARKS.md](BENCHMARKS.md) for performance data
2. **Read Examples**: Check `numpy_gpu/examples/` for usage patterns
3. **Read API Docs**: See `numpy_gpu/README.md` for complete API reference

## Getting Help

- **Issues**: Open an issue on GitHub
- **Documentation**: Check `docs/` directory
- **Examples**: See `numpy_gpu/examples/`

## Uninstallation

```bash
# Remove package
pip uninstall onumpy

# Or if installed with setup.py
sudo python setup.py install --record installed_files.txt
sudo xargs rm -rf < installed_files.txt
```

