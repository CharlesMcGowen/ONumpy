/*
 * GPU Dispatch Mechanism
 * 
 * Determines when to use GPU vs CPU for NumPy operations
 */

#include "gpu_numpy.h"
#include <stdlib.h>
#include <string.h>

/**
 * Check if array should use GPU based on size threshold
 */
int should_use_gpu(PyArrayObject *arr, size_t threshold) {
    if (arr == NULL) {
        return 0;
    }
    
    // Calculate total number of elements
    npy_intp total_elements = 1;
    int ndim = PyArray_NDIM(arr);
    npy_intp *dims = PyArray_DIMS(arr);
    
    for (int i = 0; i < ndim; i++) {
        total_elements *= dims[i];
    }
    
    // Use GPU if array is large enough
    return ((size_t)total_elements >= threshold);
}

/**
 * Get array size in bytes
 */
static size_t get_array_size_bytes(PyArrayObject *arr) {
    npy_intp total_elements = PyArray_SIZE(arr);
    npy_intp itemsize = PyArray_ITEMSIZE(arr);
    return (size_t)(total_elements * itemsize);
}

/**
 * Check if array is contiguous (required for efficient GPU transfer)
 */
int is_array_contiguous(PyArrayObject *arr) {
    return PyArray_ISCONTIGUOUS(arr);
}

/**
 * Get GPU device type from environment or auto-detect
 */
gpu_device_type_t detect_gpu_device() {
    // Check for OpenCL first (most compatible, works with AMD ROCm)
    if (gpu_is_available(GPU_DEVICE_OPENCL)) {
        fprintf(stderr, "detect_gpu_device: OpenCL available, using OPENCL\n");
        return GPU_DEVICE_OPENCL;
    }
    
    // Check for ROCm (AMD) - but prefer OpenCL since it works with ROCm
    if (gpu_is_available(GPU_DEVICE_ROCM)) {
        fprintf(stderr, "detect_gpu_device: ROCm available, but OpenCL not, using ROCM\n");
        return GPU_DEVICE_ROCM;
    }
    
    // Check for CUDA (NVIDIA)
    if (gpu_is_available(GPU_DEVICE_CUDA)) {
        fprintf(stderr, "detect_gpu_device: CUDA available\n");
        return GPU_DEVICE_CUDA;
    }
    
    // Fallback to CPU
    fprintf(stderr, "detect_gpu_device: No GPU available, using CPU\n");
    return GPU_DEVICE_CPU;
}

/**
 * Calculate optimal workgroup size for RDNA1
 */
size_t get_optimal_workgroup_size(size_t total_work_items) {
    // RDNA1 wavefront size is 64
    // Use multiples of 64 for optimal performance
    size_t wavefront_size = RDNA1_WAVEFRONT_SIZE;
    
    if (total_work_items < wavefront_size) {
        return total_work_items;
    }
    
    // Round up to nearest multiple of wavefront size
    return ((total_work_items + wavefront_size - 1) / wavefront_size) * wavefront_size;
}

/**
 * Estimate GPU memory required for operation
 */
size_t estimate_gpu_memory(PyArrayObject *a, PyArrayObject *b, PyArrayObject *out) {
    size_t total = 0;
    
    if (a != NULL) {
        total += get_array_size_bytes(a);
    }
    if (b != NULL) {
        total += get_array_size_bytes(b);
    }
    if (out != NULL) {
        total += get_array_size_bytes(out);
    }
    
    // Add 20% overhead for temporary buffers
    return (size_t)(total * 1.2);
}

/**
 * Check if operation should use GPU based on multiple factors
 */
int should_dispatch_to_gpu(
    PyArrayObject *a,
    PyArrayObject *b,
    PyArrayObject *out,
    size_t threshold,
    gpu_context_t *ctx
) {
    // Check if GPU is available
    if (ctx == NULL || !ctx->available) {
        return 0;
    }
    
    // Check if arrays are large enough
    if (a != NULL && !should_use_gpu(a, threshold)) {
        return 0;
    }
    if (b != NULL && !should_use_gpu(b, threshold)) {
        return 0;
    }
    
    // Check if arrays are contiguous (required for efficient transfer)
    if (a != NULL && !is_array_contiguous(a)) {
        return 0;  // Could make contiguous, but adds overhead
    }
    if (b != NULL && !is_array_contiguous(b)) {
        return 0;
    }
    
    // Check if enough GPU memory available
    size_t required_memory = estimate_gpu_memory(a, b, out);
    size_t available_memory = ctx->max_memory - ctx->used_memory;
    
    if (required_memory > available_memory) {
        return 0;  // Not enough GPU memory
    }
    
    return 1;  // All checks passed, use GPU
}

