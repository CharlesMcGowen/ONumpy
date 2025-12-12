/*
 * GPU Operations Implementation
 * 
 * Implements GPU operations using OpenCL kernels
 */

#include "gpu_numpy.h"
#include <string.h>

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

/* Forward declarations from opencl_wrapper.c */
extern int opencl_add_f32(gpu_context_t *ctx, cl_mem a, cl_mem b, cl_mem out, size_t n);

/**
 * GPU element-wise addition
 */
int gpu_add(PyArrayObject *a, PyArrayObject *b, PyArrayObject *out, gpu_context_t *ctx) {
    fprintf(stderr, "gpu_add: Starting\n");
    if (a == NULL || b == NULL || out == NULL || ctx == NULL) {
        fprintf(stderr, "gpu_add: NULL check failed\n");
        return -1;
    }
    if (!ctx->available) {
        fprintf(stderr, "gpu_add: Context not available\n");
        return -1;
    }
    fprintf(stderr, "gpu_add: Context check passed\n");
    
    // Arrays are already validated in Python binding - access safely
    fprintf(stderr, "gpu_add: Getting array dimensions...\n");
    int ndim_a = PyArray_NDIM(a);
    int ndim_b = PyArray_NDIM(b);
    int ndim_out = PyArray_NDIM(out);
    fprintf(stderr, "gpu_add: NDIM - a:%d, b:%d, out:%d\n", ndim_a, ndim_b, ndim_out);
    
    // Calculate size from dimensions
    npy_intp size_a = 1;
    npy_intp size_b = 1;
    npy_intp size_out = 1;
    
    npy_intp *dims_a = PyArray_DIMS(a);
    npy_intp *dims_b = PyArray_DIMS(b);
    npy_intp *dims_out = PyArray_DIMS(out);
    
    for (int i = 0; i < ndim_a; i++) size_a *= dims_a[i];
    for (int i = 0; i < ndim_b; i++) size_b *= dims_b[i];
    for (int i = 0; i < ndim_out; i++) size_out *= dims_out[i];
    
    fprintf(stderr, "gpu_add: Sizes - a:%ld, b:%ld, out:%ld\n", (long)size_a, (long)size_b, (long)size_out);
    
    if (size_a != size_b || size_a != size_out) {
        fprintf(stderr, "gpu_add: Size mismatch\n");
        return -1;
    }
    
    fprintf(stderr, "gpu_add: Checking array types...\n");
    int type_a = PyArray_TYPE(a);
    int type_b = PyArray_TYPE(b);
    int type_out = PyArray_TYPE(out);
    fprintf(stderr, "gpu_add: Types - a:%d, b:%d, out:%d (NPY_FLOAT32=%d)\n", type_a, type_b, type_out, NPY_FLOAT32);
    
    if (type_a != NPY_FLOAT32 || type_b != NPY_FLOAT32 || type_out != NPY_FLOAT32) {
        fprintf(stderr, "gpu_add: Type mismatch (only float32 supported)\n");
        return -1;  // Only support float32 for now
    }
    
    // Check arrays are contiguous
    fprintf(stderr, "gpu_add: Checking contiguity...\n");
    int contig_a = PyArray_ISCONTIGUOUS(a);
    int contig_b = PyArray_ISCONTIGUOUS(b);
    int contig_out = PyArray_ISCONTIGUOUS(out);
    fprintf(stderr, "gpu_add: Contiguous - a:%d, b:%d, out:%d\n", contig_a, contig_b, contig_out);
    
    if (!contig_a || !contig_b || !contig_out) {
        fprintf(stderr, "gpu_add: Arrays not contiguous\n");
        return -1;
    }
    
    size_t n = (size_t)size_a;  // Use calculated size
    size_t size_bytes = n * sizeof(float);
    
    fprintf(stderr, "gpu_add: n=%zu, size_bytes=%zu\n", n, size_bytes);
    
    // Allocate GPU buffers
    fprintf(stderr, "gpu_add: Allocating GPU buffers...\n");
    void *buf_a_ptr, *buf_b_ptr, *buf_out_ptr;
    cl_mem buf_a, buf_b, buf_out;
    if (gpu_allocate(ctx, size_bytes, &buf_a_ptr) != 0) {
        fprintf(stderr, "gpu_add: Failed to allocate buf_a\n");
        return -1;
    }
    buf_a = (cl_mem)buf_a_ptr;
    fprintf(stderr, "gpu_add: buf_a allocated\n");
    if (gpu_allocate(ctx, size_bytes, &buf_b_ptr) != 0) {
        gpu_free(ctx, buf_a);
        return -1;
    }
    buf_b = (cl_mem)buf_b_ptr;
    if (gpu_allocate(ctx, size_bytes, &buf_out_ptr) != 0) {
        gpu_free(ctx, buf_a);
        gpu_free(ctx, buf_b);
        return -1;
    }
    buf_out = (cl_mem)buf_out_ptr;
    
    // Copy data to GPU
    fprintf(stderr, "gpu_add: Getting array data pointers...\n");
    void *data_a = PyArray_DATA(a);
    void *data_b = PyArray_DATA(b);
    void *data_out = PyArray_DATA(out);
    fprintf(stderr, "gpu_add: Data pointers - a:%p, b:%p, out:%p\n", data_a, data_b, data_out);
    
    fprintf(stderr, "gpu_add: Copying to GPU...\n");
    if (gpu_copy_to_device(ctx, data_a, buf_a, size_bytes) != 0) {
        gpu_free(ctx, buf_a);
        gpu_free(ctx, buf_b);
        gpu_free(ctx, buf_out);
        return -1;
    }
    if (gpu_copy_to_device(ctx, data_b, buf_b, size_bytes) != 0) {
        gpu_free(ctx, buf_a);
        gpu_free(ctx, buf_b);
        gpu_free(ctx, buf_out);
        return -1;
    }
    
    // Execute kernel
    int result = opencl_add_f32(ctx, buf_a, buf_b, buf_out, n);
    
    // Copy result back
    if (result == 0) {
        result = gpu_copy_to_host(ctx, buf_out, data_out, size_bytes);
    }
    
    // Free GPU buffers
    gpu_free(ctx, buf_a);
    gpu_free(ctx, buf_b);
    gpu_free(ctx, buf_out);
    
    return result;
}

/**
 * GPU element-wise exponential
 */
int gpu_exp(PyArrayObject *in, PyArrayObject *out, gpu_context_t *ctx) {
    if (in == NULL || out == NULL || ctx == NULL || !ctx->available) {
        return -1;
    }
    
    if (PyArray_SIZE(in) != PyArray_SIZE(out)) {
        return -1;
    }
    
    if (PyArray_TYPE(in) != NPY_FLOAT32 || PyArray_TYPE(out) != NPY_FLOAT32) {
        return -1;
    }
    
    if (!PyArray_ISCONTIGUOUS(in) || !PyArray_ISCONTIGUOUS(out)) {
        return -1;
    }
    
    size_t n = (size_t)PyArray_SIZE(in);
    size_t size_bytes = n * sizeof(float);
    
    // Allocate GPU buffers
    void *buf_in_ptr, *buf_out_ptr;
    cl_mem buf_in, buf_out;
    if (gpu_allocate(ctx, size_bytes, &buf_in_ptr) != 0) return -1;
    buf_in = (cl_mem)buf_in_ptr;
    if (gpu_allocate(ctx, size_bytes, &buf_out_ptr) != 0) {
        gpu_free(ctx, buf_in);
        return -1;
    }
    buf_out = (cl_mem)buf_out_ptr;
    
    // Copy input to GPU
    if (gpu_copy_to_device(ctx, PyArray_DATA(in), buf_in, size_bytes) != 0) {
        gpu_free(ctx, buf_in);
        gpu_free(ctx, buf_out);
        return -1;
    }
    
    // Execute kernel (similar to add, but single input)
    // For now, return -1 (not implemented yet)
    // TODO: Implement opencl_exp_f32
    
    // Copy result back
    int result = gpu_copy_to_host(ctx, buf_out, PyArray_DATA(out), size_bytes);
    
    // Free GPU buffers
    gpu_free(ctx, buf_in);
    gpu_free(ctx, buf_out);
    
    return result;
}

