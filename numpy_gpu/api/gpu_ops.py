"""
GPU Operations

GPU-accelerated versions of NumPy operations with automatic dispatch
"""

import numpy as np
from . import _gpu_core

# Thresholds for GPU dispatch (in elements)
MATMUL_THRESHOLD = 1000 * 1000      # 1M elements
ELEMENTWISE_THRESHOLD = 100000      # 100K elements
REDUCTION_THRESHOLD = 1000000       # 1M elements

def _should_use_gpu(arr, threshold):
    """Check if array should use GPU"""
    if not _gpu_core:
        return False
    if not hasattr(arr, '__array_interface__'):
        arr = np.asarray(arr)
    return _gpu_core.should_use_gpu(arr, threshold)

def gpu_matmul(a, b, out=None):
    """
    Matrix multiplication with GPU acceleration
    
    Automatically uses GPU if arrays are large enough
    """
    a = np.asarray(a)
    b = np.asarray(b)
    
    # Check if should use GPU
    if _should_use_gpu(a, MATMUL_THRESHOLD) and _gpu_core:
        ctx = _gpu_core.get_default_context()
        if ctx and ctx.available:
            # Use GPU matmul
            if out is None:
                # Calculate output shape
                if a.ndim == 1:
                    a = a.reshape(1, -1)
                if b.ndim == 1:
                    b = b.reshape(-1, 1)
                out = np.empty((a.shape[0], b.shape[1]), dtype=np.result_type(a, b))
            
            success = _gpu_core.gpu_matmul(a, b, out, ctx)
            if success:
                return out
    
    # Fallback to NumPy
    return np.matmul(a, b, out=out)

def gpu_dot(a, b, out=None):
    """
    Dot product with GPU acceleration
    """
    a = np.asarray(a)
    b = np.asarray(b)
    
    # Check if should use GPU
    if _should_use_gpu(a, MATMUL_THRESHOLD) and _gpu_core:
        ctx = _gpu_core.get_default_context()
        if ctx and ctx.available:
            if out is None:
                out = np.empty(np.dot(a, b).shape, dtype=np.result_type(a, b))
            
            success = _gpu_core.gpu_dot(a, b, out, ctx)
            if success:
                return out
    
    # Fallback to NumPy
    return np.dot(a, b, out=out)

def gpu_add(a, b, out=None):
    """Element-wise addition with GPU acceleration"""
    a = np.asarray(a)
    b = np.asarray(b)
    
    if _should_use_gpu(a, ELEMENTWISE_THRESHOLD) and _gpu_core:
        ctx = _gpu_core.get_default_context()
        if ctx and ctx.available:
            if out is None:
                out = np.empty_like(a)
            success = _gpu_core.gpu_add(a, b, out, ctx)
            if success:
                return out
    
    return np.add(a, b, out=out)

def gpu_multiply(a, b, out=None):
    """Element-wise multiplication with GPU acceleration"""
    a = np.asarray(a)
    b = np.asarray(b)
    
    if _should_use_gpu(a, ELEMENTWISE_THRESHOLD) and _gpu_core:
        ctx = _gpu_core.get_default_context()
        if ctx and ctx.available:
            if out is None:
                out = np.empty_like(a)
            success = _gpu_core.gpu_multiply(a, b, out, ctx)
            if success:
                return out
    
    return np.multiply(a, b, out=out)

def gpu_exp(x, out=None):
    """Exponential with GPU acceleration"""
    x = np.asarray(x)
    
    if _should_use_gpu(x, ELEMENTWISE_THRESHOLD) and _gpu_core:
        ctx = _gpu_core.get_default_context()
        if ctx and ctx.available:
            if out is None:
                out = np.empty_like(x)
            success = _gpu_core.gpu_exp(x, out, ctx)
            if success:
                return out
    
    return np.exp(x, out=out)

def gpu_log(x, out=None):
    """Natural logarithm with GPU acceleration"""
    x = np.asarray(x)
    
    if _should_use_gpu(x, ELEMENTWISE_THRESHOLD) and _gpu_core:
        ctx = _gpu_core.get_default_context()
        if ctx and ctx.available:
            if out is None:
                out = np.empty_like(x)
            success = _gpu_core.gpu_log(x, out, ctx)
            if success:
                return out
    
    return np.log(x, out=out)

def gpu_sin(x, out=None):
    """Sine with GPU acceleration"""
    x = np.asarray(x)
    
    if _should_use_gpu(x, ELEMENTWISE_THRESHOLD) and _gpu_core:
        ctx = _gpu_core.get_default_context()
        if ctx and ctx.available:
            if out is None:
                out = np.empty_like(x)
            success = _gpu_core.gpu_sin(x, out, ctx)
            if success:
                return out
    
    return np.sin(x, out=out)

def gpu_cos(x, out=None):
    """Cosine with GPU acceleration"""
    x = np.asarray(x)
    
    if _should_use_gpu(x, ELEMENTWISE_THRESHOLD) and _gpu_core:
        ctx = _gpu_core.get_default_context()
        if ctx and ctx.available:
            if out is None:
                out = np.empty_like(x)
            success = _gpu_core.gpu_cos(x, out, ctx)
            if success:
                return out
    
    return np.cos(x, out=out)

def gpu_sum(a, axis=None, out=None):
    """Sum with GPU acceleration"""
    a = np.asarray(a)
    
    if _should_use_gpu(a, REDUCTION_THRESHOLD) and _gpu_core:
        ctx = _gpu_core.get_default_context()
        if ctx and ctx.available:
            success = _gpu_core.gpu_sum(a, out, axis, ctx)
            if success:
                return out if out is not None else _gpu_core.get_result()
    
    return np.sum(a, axis=axis, out=out)

def gpu_mean(a, axis=None, out=None):
    """Mean with GPU acceleration"""
    a = np.asarray(a)
    
    if _should_use_gpu(a, REDUCTION_THRESHOLD) and _gpu_core:
        ctx = _gpu_core.get_default_context()
        if ctx and ctx.available:
            success = _gpu_core.gpu_mean(a, out, axis, ctx)
            if success:
                return out if out is not None else _gpu_core.get_result()
    
    return np.mean(a, axis=axis, out=out)

