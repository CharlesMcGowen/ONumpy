#!/usr/bin/env python3
"""
Unified NumPy Bridge
====================

Auto-selects custom GPU NumPy for compute-intensive operations,
falls back to standard NumPy for compatibility.

This bridge consolidates all NumPy usage and provides:
- Automatic GPU acceleration for large arrays
- Seamless fallback to standard NumPy
- Unified import point for the entire codebase

Usage:
    from numpy_bridge import np
    
    # Works exactly like standard NumPy
    arr = np.array([1, 2, 3])
    
    # Automatically uses GPU for large operations
    result = np.exp(large_array)  # Uses GPU if available and array is large
    
    # Explicit GPU methods available
    result = np.gpu_exp(large_array)  # Force GPU usage

Author: EGO Revolution Team
Version: 1.0.0
"""

import sys
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Try to load custom NumPy GPU
CUSTOM_NUMPY_AVAILABLE = False
GPU_AVAILABLE = False
_gpu_core = None
_gpu_ops = None

try:
    # Add numpy_gpu to path
    numpy_gpu_path = Path(__file__).parent / 'numpy_gpu'
    if str(numpy_gpu_path) not in sys.path:
        sys.path.insert(0, str(numpy_gpu_path))
    
    # Try importing custom NumPy GPU
    try:
        from numpy_gpu.api import _gpu_core
        from numpy_gpu.api import gpu_ops
        
        CUSTOM_NUMPY_AVAILABLE = True
        GPU_AVAILABLE = _gpu_core.gpu_is_available() if _gpu_core else False
        
        if GPU_AVAILABLE:
            # Initialize GPU context
            if hasattr(_gpu_core, 'init_context'):
                _gpu_core.init_context()
            logger.info("✅ NumPy Bridge: Custom GPU NumPy loaded and initialized")
        else:
            logger.info("✅ NumPy Bridge: Custom NumPy loaded (GPU not available, using CPU fallback)")
            
    except ImportError:
        # Try direct import from api directory
        api_path = numpy_gpu_path / 'api'
        if str(api_path) not in sys.path:
            sys.path.insert(0, str(api_path))
        
        try:
            import _gpu_core
            import gpu_ops as _gpu_ops_module
            _gpu_ops = _gpu_ops_module
            
            CUSTOM_NUMPY_AVAILABLE = True
            GPU_AVAILABLE = _gpu_core.gpu_is_available() if hasattr(_gpu_core, 'gpu_is_available') else False
            
            if GPU_AVAILABLE and hasattr(_gpu_core, 'init_context'):
                _gpu_core.init_context()
            logger.info(f"✅ NumPy Bridge: Custom NumPy loaded (direct import) - GPU: {GPU_AVAILABLE}")
        except ImportError as e:
            logger.debug(f"NumPy Bridge: Custom NumPy not available: {e}")
            CUSTOM_NUMPY_AVAILABLE = False
            
except Exception as e:
    logger.debug(f"NumPy Bridge: Failed to load custom NumPy: {e}")
    CUSTOM_NUMPY_AVAILABLE = False

# Import standard NumPy (always available)
import numpy as np_standard

# Thresholds for automatic GPU usage
GPU_THRESHOLD_ELEMENTWISE = 100000  # 100K elements
GPU_THRESHOLD_REDUCTION = 1000000   # 1M elements
GPU_THRESHOLD_MATMUL = 1000 * 1000  # 1M elements

def _should_use_gpu(arr, threshold: int = GPU_THRESHOLD_ELEMENTWISE) -> bool:
    """Check if array should use GPU based on size"""
    if not CUSTOM_NUMPY_AVAILABLE or not GPU_AVAILABLE:
        return False
    
    if hasattr(arr, 'size'):
        return arr.size >= threshold
    elif hasattr(arr, '__len__'):
        try:
            size = len(arr)
            # For nested structures, estimate
            if size > 0 and hasattr(arr[0], '__len__'):
                size *= len(arr[0])
            return size >= threshold
        except:
            return False
    return False

def _get_gpu_function(name: str):
    """Get GPU function by name"""
    if not _gpu_ops:
        return None
    
    gpu_func_map = {
        'add': getattr(_gpu_ops, 'gpu_add', None),
        'multiply': getattr(_gpu_ops, 'gpu_multiply', None),
        'exp': getattr(_gpu_ops, 'gpu_exp', None),
        'log': getattr(_gpu_ops, 'gpu_log', None),
        'sin': getattr(_gpu_ops, 'gpu_sin', None),
        'cos': getattr(_gpu_ops, 'gpu_cos', None),
        'sum': getattr(_gpu_ops, 'gpu_sum', None),
        'mean': getattr(_gpu_ops, 'gpu_mean', None),
        'matmul': getattr(_gpu_ops, 'gpu_matmul', None),
        'dot': getattr(_gpu_ops, 'gpu_dot', None),
    }
    return gpu_func_map.get(name)

class NumPyBridge:
    """
    Unified NumPy bridge that auto-selects GPU or CPU operations.
    
    This class wraps standard NumPy and adds GPU acceleration for
    compute-intensive operations when appropriate.
    """
    
    def __init__(self):
        self._np_std = np_standard
        self._use_custom = CUSTOM_NUMPY_AVAILABLE and GPU_AVAILABLE
        
        # Expose standard NumPy attributes
        for attr in dir(np_standard):
            if not attr.startswith('_'):
                try:
                    setattr(self, attr, getattr(np_standard, attr))
                except:
                    pass
    
    def __getattr__(self, name):
        """Delegate to standard NumPy, with GPU acceleration for compute ops"""
        attr = getattr(self._np_std, name)
        
        # For compute-intensive operations, create smart wrapper
        compute_ops = ['add', 'multiply', 'exp', 'log', 'sin', 'cos', 'sum', 'mean', 'matmul', 'dot']
        
        if self._use_custom and name in compute_ops:
            gpu_func = _get_gpu_function(name)
            
            if gpu_func:
                def smart_wrapper(*args, **kwargs):
                    """Smart wrapper that uses GPU for large arrays"""
                    # Check if first argument is large enough for GPU
                    if args:
                        threshold = GPU_THRESHOLD_MATMUL if name in ['matmul', 'dot'] else (
                            GPU_THRESHOLD_REDUCTION if name in ['sum', 'mean'] else GPU_THRESHOLD_ELEMENTWISE
                        )
                        
                        if _should_use_gpu(args[0], threshold):
                            try:
                                return gpu_func(*args, **kwargs)
                            except Exception as e:
                                logger.debug(f"GPU {name} failed, using CPU: {e}")
                                return attr(*args, **kwargs)
                    
                    # Fallback to standard NumPy
                    return attr(*args, **kwargs)
                
                return smart_wrapper
        
        return attr
    
    # Explicit GPU methods (always try GPU if available)
    @property
    def gpu_add(self):
        """GPU-accelerated addition"""
        if self._use_custom:
            return _get_gpu_function('add') or self._np_std.add
        return self._np_std.add
    
    @property
    def gpu_multiply(self):
        """GPU-accelerated multiplication"""
        if self._use_custom:
            return _get_gpu_function('multiply') or self._np_std.multiply
        return self._np_std.multiply
    
    @property
    def gpu_exp(self):
        """GPU-accelerated exponential"""
        if self._use_custom:
            return _get_gpu_function('exp') or self._np_std.exp
        return self._np_std.exp
    
    @property
    def gpu_log(self):
        """GPU-accelerated logarithm"""
        if self._use_custom:
            return _get_gpu_function('log') or self._np_std.log
        return self._np_std.log
    
    @property
    def gpu_sin(self):
        """GPU-accelerated sine"""
        if self._use_custom:
            return _get_gpu_function('sin') or self._np_std.sin
        return self._np_std.sin
    
    @property
    def gpu_cos(self):
        """GPU-accelerated cosine"""
        if self._use_custom:
            return _get_gpu_function('cos') or self._np_std.cos
        return self._np_std.cos
    
    @property
    def gpu_sum(self):
        """GPU-accelerated sum"""
        if self._use_custom:
            return _get_gpu_function('sum') or self._np_std.sum
        return self._np_std.sum
    
    @property
    def gpu_mean(self):
        """GPU-accelerated mean"""
        if self._use_custom:
            return _get_gpu_function('mean') or self._np_std.mean
        return self._np_std.mean
    
    @property
    def gpu_matmul(self):
        """GPU-accelerated matrix multiplication"""
        if self._use_custom:
            return _get_gpu_function('matmul') or self._np_std.matmul
        return self._np_std.matmul
    
    @property
    def gpu_dot(self):
        """GPU-accelerated dot product"""
        if self._use_custom:
            return _get_gpu_function('dot') or self._np_std.dot
        return self._np_std.dot
    
    # Status properties
    @property
    def GPU_AVAILABLE(self) -> bool:
        """Check if GPU acceleration is available"""
        return GPU_AVAILABLE
    
    @property
    def CUSTOM_NUMPY_AVAILABLE(self) -> bool:
        """Check if custom NumPy is available"""
        return CUSTOM_NUMPY_AVAILABLE

# Create singleton instance
np = NumPyBridge()

# Export
__all__ = ['np', 'GPU_AVAILABLE', 'CUSTOM_NUMPY_AVAILABLE', 'NumPyBridge']




