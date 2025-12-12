"""
GPU Array Class

A NumPy-compatible array class that can store data on GPU
"""

import numpy as np
from . import _gpu_core

class GPUArray(np.ndarray):
    """
    GPU-accelerated NumPy array
    
    This class extends numpy.ndarray to support GPU storage and operations.
    Data can be stored on GPU or CPU, with automatic synchronization.
    """
    
    def __new__(cls, input_array, dtype=None, device='gpu'):
        """
        Create a new GPUArray
        
        Parameters
        ----------
        input_array : array_like
            Input data
        dtype : data-type, optional
            Data type of the array
        device : str, optional
            Initial device ('gpu' or 'cpu')
        """
        # Create base NumPy array
        obj = np.asarray(input_array, dtype=dtype).view(cls)
        
        # Initialize GPU context if available
        if _gpu_core and device == 'gpu':
            obj._gpu_ctx = _gpu_core.init_context()
            obj._gpu_data = None
            obj._on_gpu = False
            
            # Transfer to GPU if requested
            if obj._gpu_ctx and obj._gpu_ctx.available:
                obj.to_gpu()
        else:
            obj._gpu_ctx = None
            obj._gpu_data = None
            obj._on_gpu = False
        
        return obj
    
    def to_gpu(self):
        """Transfer array data to GPU"""
        if not self._gpu_ctx or not self._gpu_ctx.available:
            return False
        
        if self._on_gpu:
            return True  # Already on GPU
        
        # Allocate GPU memory
        size = self.nbytes
        gpu_ptr = _gpu_core.allocate(self._gpu_ctx, size)
        if gpu_ptr is None:
            return False
        
        # Copy data to GPU
        success = _gpu_core.copy_to_device(
            self._gpu_ctx,
            self.__array_interface__['data'][0],
            gpu_ptr,
            size
        )
        
        if success:
            self._gpu_data = gpu_ptr
            self._on_gpu = True
            return True
        
        return False
    
    def to_cpu(self):
        """Transfer array data to CPU (synchronize)"""
        if not self._on_gpu or not self._gpu_ctx:
            return True  # Already on CPU
        
        # Copy data from GPU
        success = _gpu_core.copy_to_host(
            self._gpu_ctx,
            self._gpu_data,
            self.__array_interface__['data'][0],
            self.nbytes
        )
        
        return success
    
    @property
    def is_on_gpu(self):
        """Check if array is currently on GPU"""
        return self._on_gpu
    
    def __array_finalize__(self, obj):
        """Called when array is created"""
        if obj is None:
            return
        self._gpu_ctx = getattr(obj, '_gpu_ctx', None)
        self._gpu_data = getattr(obj, '_gpu_data', None)
        self._on_gpu = getattr(obj, '_on_gpu', False)
    
    def __del__(self):
        """Cleanup GPU memory when array is deleted"""
        if self._gpu_data and self._gpu_ctx:
            _gpu_core.free(self._gpu_ctx, self._gpu_data)
            self._gpu_data = None

