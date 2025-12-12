/*
 * OpenCL Wrapper
 * 
 * Wraps OpenCL operations for GPU acceleration
 */

#include "gpu_numpy.h"
#include "kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Forward declaration - defined in gpu_dispatch.c */
extern size_t get_optimal_workgroup_size(size_t total_work_items);

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

/* OpenCL kernel sources - include from kernels.h */
#include "kernels.h"

/* OpenCL program and kernels */
static cl_program program = NULL;
static cl_kernel kernel_add = NULL;
static cl_kernel kernel_multiply = NULL;
static cl_kernel kernel_exp = NULL;
static cl_kernel kernel_log = NULL;
static cl_kernel kernel_sin = NULL;
static cl_kernel kernel_cos = NULL;

/**
 * Initialize OpenCL context
 */
int opencl_init_context(gpu_context_t *ctx) {
    fprintf(stderr, "opencl_init_context: Starting, ctx=%p\n", (void*)ctx);
    if (ctx == NULL) {
        fprintf(stderr, "opencl_init_context: ctx is NULL\n");
        return -1;
    }
    
    cl_int err;
    cl_uint num_platforms;
    
    // Get number of platforms
    err = clGetPlatformIDs(0, NULL, &num_platforms);
    if (err != CL_SUCCESS || num_platforms == 0) {
        ctx->available = 0;
        return -1;
    }
    
    // Get platforms
    cl_platform_id *platforms = (cl_platform_id*)malloc(sizeof(cl_platform_id) * num_platforms);
    err = clGetPlatformIDs(num_platforms, platforms, NULL);
    if (err != CL_SUCCESS) {
        free(platforms);
        ctx->available = 0;
        return -1;
    }
    
    // Find AMD platform (preferred for RX 5700 XT)
    cl_platform_id platform = NULL;
    for (cl_uint i = 0; i < num_platforms; i++) {
        char vendor[1024];
        err = clGetPlatformInfo(platforms[i], CL_PLATFORM_VENDOR, sizeof(vendor), vendor, NULL);
        if (err == CL_SUCCESS) {
            if (strstr(vendor, "Advanced Micro Devices") != NULL ||
                strstr(vendor, "AMD") != NULL) {
                platform = platforms[i];
                break;
            }
        }
    }
    
    // Fallback to first platform if AMD not found
    if (platform == NULL) {
        platform = platforms[0];
    }
    
    // Get GPU devices
    cl_uint num_devices;
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, NULL, &num_devices);
    if (err != CL_SUCCESS || num_devices == 0) {
        free(platforms);
        ctx->available = 0;
        return -1;
    }
    
    cl_device_id *devices = (cl_device_id*)malloc(sizeof(cl_device_id) * num_devices);
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, num_devices, devices, NULL);
    if (err != CL_SUCCESS) {
        free(devices);
        free(platforms);
        ctx->available = 0;
        return -1;
    }
    
    // Select device (use device_id if specified, else first device)
    cl_device_id device = devices[ctx->device_id < num_devices ? ctx->device_id : 0];
    
    // Create context
    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    if (err != CL_SUCCESS) {
        free(devices);
        free(platforms);
        ctx->available = 0;
        return -1;
    }
    
    // Create command queue
    cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);
    if (err != CL_SUCCESS) {
        clReleaseContext(context);
        free(devices);
        free(platforms);
        ctx->available = 0;
        return -1;
    }
    
    // Store in context
    ctx->context = (void*)context;
    ctx->queue = (void*)queue;
    ctx->available = 1;
    
    // Get device memory info
    cl_ulong mem_size;
    err = clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(cl_ulong), &mem_size, NULL);
    if (err == CL_SUCCESS) {
        ctx->max_memory = (size_t)mem_size;
    } else {
        ctx->max_memory = (size_t)RDNA1_VRAM_GB * 1024ULL * 1024ULL * 1024ULL;  // Default to 8GB
    }
    
    // Build OpenCL program
    const char *sources[] = { elementwise_kernel_source };
    size_t source_lengths[] = { strlen(elementwise_kernel_source) };
    
    program = clCreateProgramWithSource(context, 1, sources, source_lengths, &err);
    if (err != CL_SUCCESS) {
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        free(devices);
        free(platforms);
        ctx->available = 0;
        return -1;
    }
    
    // Build program with aggressive optimizations for RDNA1
    // Flags:
    //   -cl-fast-relaxed-math: Fast math optimizations
    //   -cl-mad-enable: Enable fused multiply-add (FMA)
    //   -cl-no-signed-zeros: Faster math (ignore signed zeros)
    //   -cl-unsafe-math-optimizations: Aggressive math optimizations
    //   -O3: Maximum optimization level
    const char *build_options = "-cl-fast-relaxed-math -cl-mad-enable -cl-no-signed-zeros -cl-unsafe-math-optimizations -O3";
    err = clBuildProgram(program, 1, &device, build_options, NULL, NULL);
    if (err != CL_SUCCESS) {
        // Get build log
        size_t log_size;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        char *log = (char*)malloc(log_size);
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
        fprintf(stderr, "OpenCL build error: %s\n", log);
        free(log);
        
        clReleaseProgram(program);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        free(devices);
        free(platforms);
        ctx->available = 0;
        return -1;
    }
    
    // Create kernels - check for errors!
    kernel_add = clCreateKernel(program, "add_f32", &err);
    if (err != CL_SUCCESS || kernel_add == NULL) {
        fprintf(stderr, "Failed to create kernel 'add_f32', error: %d\n", err);
        clReleaseProgram(program);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        free(devices);
        free(platforms);
        ctx->available = 0;
        return -1;
    }
    
    kernel_multiply = clCreateKernel(program, "multiply_f32", &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "Warning: Failed to create kernel 'multiply_f32', error: %d\n", err);
    }
    
    kernel_exp = clCreateKernel(program, "exp_f32", &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "Warning: Failed to create kernel 'exp_f32', error: %d\n", err);
    }
    
    kernel_log = clCreateKernel(program, "log_f32", &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "Warning: Failed to create kernel 'log_f32', error: %d\n", err);
    }
    
    kernel_sin = clCreateKernel(program, "sin_f32", &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "Warning: Failed to create kernel 'sin_f32', error: %d\n", err);
    }
    
    kernel_cos = clCreateKernel(program, "cos_f32", &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "Warning: Failed to create kernel 'cos_f32', error: %d\n", err);
    }
    
    free(devices);
    free(platforms);
    
    fprintf(stderr, "OpenCL context initialized successfully\n");
    fprintf(stderr, "  Context: %p\n", (void*)context);
    fprintf(stderr, "  Queue: %p\n", (void*)queue);
    fprintf(stderr, "  Max memory: %zu bytes\n", ctx->max_memory);
    return 0;
}

/**
 * Execute element-wise addition on GPU
 */
int opencl_add_f32(gpu_context_t *ctx, cl_mem a, cl_mem b, cl_mem out, size_t n) {
    fprintf(stderr, "opencl_add_f32: Starting, n=%zu\n", n);
    if (ctx == NULL || !ctx->available) {
        fprintf(stderr, "opencl_add_f32: Context check failed\n");
        return -1;
    }
    if (kernel_add == NULL) {
        fprintf(stderr, "opencl_add_f32: kernel_add is NULL\n");
        return -1;
    }
    
    cl_int err;
    // Vectorized kernel processes 4 elements per thread
    // Adjust global size for vectorization
    size_t adjusted_n = (n + 3) / 4;  // Round up to handle vectorization
    size_t global_size = get_optimal_workgroup_size(adjusted_n);
    size_t local_size = RDNA1_WAVEFRONT_SIZE;  // 64 for RDNA1
    size_t *local_size_ptr = NULL;
    
    // Local size must be <= global_size
    if (local_size > global_size) {
        local_size = global_size;
    }
    // For small arrays, let OpenCL choose optimal local size
    if (global_size < RDNA1_WAVEFRONT_SIZE) {
        local_size_ptr = NULL;  // Let OpenCL choose
        fprintf(stderr, "opencl_add_f32: global_size=%zu < wavefront, using NULL local_size\n", global_size);
    } else {
        local_size_ptr = &local_size;
        fprintf(stderr, "opencl_add_f32: n=%zu, adjusted_n=%zu, global_size=%zu, local_size=%zu\n", n, adjusted_n, global_size, local_size);
    }
    
    // Set kernel arguments
    fprintf(stderr, "opencl_add_f32: Setting kernel arguments...\n");
    err = clSetKernelArg(kernel_add, 0, sizeof(cl_mem), &a);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "opencl_add_f32: clSetKernelArg(0) failed: %d\n", err);
        return -1;
    }
    err = clSetKernelArg(kernel_add, 1, sizeof(cl_mem), &b);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "opencl_add_f32: clSetKernelArg(1) failed: %d\n", err);
        return -1;
    }
    err = clSetKernelArg(kernel_add, 2, sizeof(cl_mem), &out);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "opencl_add_f32: clSetKernelArg(2) failed: %d\n", err);
        return -1;
    }
    // Kernel expects int, but n is size_t - cast it
    int n_int = (int)n;
    if (n_int != (int)n) {
        fprintf(stderr, "opencl_add_f32: Warning: n=%zu truncated to int=%d\n", n, n_int);
    }
    err = clSetKernelArg(kernel_add, 3, sizeof(int), &n_int);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "opencl_add_f32: clSetKernelArg(3) failed: %d\n", err);
        return -1;
    }
    fprintf(stderr, "opencl_add_f32: Set n_int=%d\n", n_int);
    
    fprintf(stderr, "opencl_add_f32: Kernel arguments set, executing...\n");
    
    // Execute kernel
    cl_command_queue queue = (cl_command_queue)ctx->queue;
    err = clEnqueueNDRangeKernel(
        queue,
        kernel_add,
        1,              // Work dimensions
        NULL,           // Global offset
        &global_size,    // Global work size
        local_size_ptr,  // Local work size (NULL lets OpenCL choose)
        0,              // Wait list
        NULL,           // Events
        NULL            // Event
    );
    
    if (err != CL_SUCCESS) {
        fprintf(stderr, "opencl_add_f32: clEnqueueNDRangeKernel failed: %d\n", err);
        return -1;
    }
    
    fprintf(stderr, "opencl_add_f32: Kernel enqueued, waiting for completion...\n");
    
    // Wait for completion
    err = clFinish(queue);
    
    if (err != CL_SUCCESS) {
        fprintf(stderr, "opencl_add_f32: clFinish failed: %d\n", err);
        return -1;
    }
    
    fprintf(stderr, "opencl_add_f32: Kernel execution completed successfully\n");
    return 0;
}

// Similar functions for other operations...
// (multiply, exp, log, sin, cos would follow same pattern)

