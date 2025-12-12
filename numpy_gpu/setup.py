#!/usr/bin/env python3
"""
Setup script for NumPy GPU extension
"""

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import numpy
import pyopencl
import os
from pathlib import Path

# Get NumPy include directory
numpy_include = numpy.get_include()

# Get OpenCL include directory (try common locations)
opencl_includes = []

# Common OpenCL include paths
opencl_includes.extend([
    '/usr/include/CL',
    '/usr/local/include/CL',
    '/opt/rocm/opencl/include',
])

# ROCm/rocBLAS paths
rocm_path = os.environ.get('ROCM_PATH', '/opt/rocm')
rocblas_include = f'{rocm_path}/rocblas/include'
rocblas_lib = f'{rocm_path}/rocblas/lib'

# OpenCL library paths (found via ldconfig)
opencl_lib_dirs = [
    '/opt/rocm-5.7.0/lib',
    '/opt/rocm/lib',
    '/usr/lib/x86_64-linux-gnu',
]

# Source files
src_dir = Path(__file__).parent / 'src'
include_dir = Path(__file__).parent / 'include'

sources = [
    str(src_dir / 'gpu_dispatch.c'),
    str(src_dir / 'gpu_memory.c'),
    str(src_dir / 'opencl_wrapper.c'),
    str(src_dir / 'gpu_operations.c'),
    str(src_dir / 'python_bindings.c'),
]

# Check if rocBLAS is available
rocblas_available = os.path.exists(rocblas_include)
if rocblas_available:
    sources.append(str(src_dir / 'rocblas_wrapper.c'))

# Extension module
extensions = [
    Extension(
        'numpy_gpu._gpu_core',
        sources=sources,
        include_dirs=[
            str(include_dir),
            numpy_include,
        ] + opencl_includes + ([rocblas_include] if rocblas_available else []),
        library_dirs=opencl_lib_dirs + ([rocblas_lib] if rocblas_available else []),
        libraries=['OpenCL'] + (['rocblas'] if rocblas_available else []),
        extra_compile_args=['-O3', '-fopenmp'],
        extra_link_args=['-fopenmp'],
        define_macros=[
            ('NPY_NO_DEPRECATED_API', 'NPY_1_7_API_VERSION'),
        ],
    ),
]

setup(
    name='numpy-gpu',
    version='0.1.0',
    description='GPU-accelerated NumPy extension for AMD RX 5700 XT',
    author='EGO Revolution Team',
    ext_modules=extensions,
    packages=['numpy_gpu'],
    package_dir={'numpy_gpu': 'api'},
    package_data={'numpy_gpu': ['*.so', '*.pyd']},
    python_requires='>=3.8',
    install_requires=[
        'numpy>=2.0',
        'pyopencl>=2023.1',
    ],
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'Topic :: Scientific/Engineering',
        'Programming Language :: Python :: 3',
    ],
)

