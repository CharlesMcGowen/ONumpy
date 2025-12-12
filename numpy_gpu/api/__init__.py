"""
NumPy GPU - GPU-Accelerated NumPy Extension

A custom NumPy extension with GPU acceleration optimized for:
- AMD RX 5700 XT (RDNA1 architecture)
- Volkner training workloads
- Memory optimization
"""

__version__ = '0.1.0'
__author__ = 'EGO Revolution Team'

# Import core module
try:
    from . import _gpu_core
    GPU_AVAILABLE = _gpu_core.gpu_is_available() if _gpu_core else False
    # Initialize context if GPU is available
    if GPU_AVAILABLE:
        _gpu_core.init_context()
except (ImportError, AttributeError):
    GPU_AVAILABLE = False
    _gpu_core = None

# Import NumPy for compatibility
import numpy as np

# Import our GPU array and operations
from .gpu_array import GPUArray
from .gpu_ops import (
    gpu_matmul,
    gpu_dot,
    gpu_add,
    gpu_multiply,
    gpu_exp,
    gpu_log,
    gpu_sin,
    gpu_cos,
    gpu_sum,
    gpu_mean,
)

# Re-export NumPy functions for compatibility
array = np.array
zeros = np.zeros
ones = np.ones
empty = np.empty
arange = np.arange

# GPU-specific functions
def array_gpu(data, dtype=None, device='gpu'):
    """
    Create a GPU array
    
    Parameters
    ----------
    data : array_like
        Input data
    dtype : data-type, optional
        Data type of the array
    device : str, optional
        Device to use ('gpu' or 'cpu')
    
    Returns
    -------
    GPUArray
        GPU array object
    """
    if not GPU_AVAILABLE:
        return np.array(data, dtype=dtype)
    
    if device == 'gpu':
        return GPUArray(data, dtype=dtype)
    else:
        return np.array(data, dtype=dtype)

def matmul(a, b, out=None):
    """
    Matrix multiplication with automatic GPU dispatch
    
    Parameters
    ----------
    a, b : array_like
        Input arrays
    out : array_like, optional
        Output array
    
    Returns
    -------
    ndarray
        Matrix product
    """
    if not GPU_AVAILABLE:
        return np.matmul(a, b, out=out)
    
    return gpu_matmul(a, b, out=out)

def dot(a, b, out=None):
    """
    Dot product with automatic GPU dispatch
    
    Parameters
    ----------
    a, b : array_like
        Input arrays
    out : array_like, optional
        Output array
    
    Returns
    -------
    ndarray or scalar
        Dot product
    """
    if not GPU_AVAILABLE:
        return np.dot(a, b, out=out)
    
    return gpu_dot(a, b, out=out)

# Export main symbols
__all__ = [
    'GPU_AVAILABLE',
    'GPUArray',
    'array',
    'array_gpu',
    'zeros',
    'ones',
    'empty',
    'arange',
    'matmul',
    'dot',
    'gpu_add',
    'gpu_multiply',
    'gpu_exp',
    'gpu_log',
    'gpu_sin',
    'gpu_cos',
    'gpu_sum',
    'gpu_mean',
]

