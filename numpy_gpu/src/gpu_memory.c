/*
 * GPU Memory Management
 * 
 * Handles allocation, deallocation, and CPU-GPU transfers
 */

#include "gpu_numpy.h"
#include <stdlib.h>
#include <string.h>

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

/**
 * Initialize GPU context
 */
gpu_context_t* gpu_init_context(gpu_device_type_t device_type, int device_id) {
    gpu_context_t *ctx = (gpu_context_t*)malloc(sizeof(gpu_context_t));
    if (ctx == NULL) {
        return NULL;
    }
    
    ctx->device_type = device_type;
    ctx->device_id = device_id;
    ctx->context = NULL;
    ctx->queue = NULL;
    ctx->available = 0;
    ctx->max_memory = 0;
    ctx->used_memory = 0;
    
    // Initialize based on device type
    if (device_type == GPU_DEVICE_OPENCL) {
        // OpenCL initialization will be done in opencl_wrapper.c
        ctx->available = 1;  // Will be set properly by OpenCL init
        ctx->max_memory = (size_t)RDNA1_VRAM_GB * 1024ULL * 1024ULL * 1024ULL;  // 8GB for RX 5700 XT
    } else if (device_type == GPU_DEVICE_ROCM) {
        // ROCm initialization
        ctx->available = 1;  // Will be set properly by ROCm init
        ctx->max_memory = (size_t)RDNA1_VRAM_GB * 1024ULL * 1024ULL * 1024ULL;
    } else {
        ctx->available = 0;
    }
    
    return ctx;
}

/**
 * Free GPU context
 */
void gpu_free_context(gpu_context_t *ctx) {
    if (ctx == NULL) {
        return;
    }
    
    // Free context-specific resources
    if (ctx->context != NULL) {
        // Context cleanup will be done by device-specific code
        ctx->context = NULL;
    }
    
    if (ctx->queue != NULL) {
        ctx->queue = NULL;
    }
    
    free(ctx);
}

/**
 * Check if GPU device is available
 */
int gpu_is_available(gpu_device_type_t device_type) {
    if (device_type == GPU_DEVICE_OPENCL) {
        cl_uint num_platforms;
        cl_int err = clGetPlatformIDs(0, NULL, &num_platforms);
        if (err != CL_SUCCESS || num_platforms == 0) {
            return 0;
        }
        
        cl_platform_id *platforms = (cl_platform_id*)malloc(sizeof(cl_platform_id) * num_platforms);
        err = clGetPlatformIDs(num_platforms, platforms, NULL);
        if (err != CL_SUCCESS) {
            free(platforms);
            return 0;
        }
        
        // Check for GPU devices
        for (cl_uint i = 0; i < num_platforms; i++) {
            cl_uint num_devices;
            err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 0, NULL, &num_devices);
            if (err == CL_SUCCESS && num_devices > 0) {
                free(platforms);
                return 1;
            }
        }
        
        free(platforms);
        return 0;
    } else if (device_type == GPU_DEVICE_ROCM) {
        // Check for ROCm (would need ROCm-specific API)
        // For now, assume available if OpenCL is available
        return gpu_is_available(GPU_DEVICE_OPENCL);
    }
    
    return 0;
}

/**
 * Allocate memory on GPU
 */
int gpu_allocate(gpu_context_t *ctx, size_t size, void **gpu_ptr) {
    fprintf(stderr, "gpu_allocate: size=%zu, ctx=%p\n", size, (void*)ctx);
    if (ctx == NULL || gpu_ptr == NULL) {
        fprintf(stderr, "gpu_allocate: NULL check failed\n");
        return -1;
    }
    if (!ctx->available) {
        fprintf(stderr, "gpu_allocate: Context not available\n");
        return -1;
    }
    if (ctx->context == NULL) {
        fprintf(stderr, "gpu_allocate: Context->context is NULL\n");
        return -1;
    }
    
    if (ctx->used_memory + size > ctx->max_memory) {
        fprintf(stderr, "gpu_allocate: Out of memory (used: %zu, max: %zu, need: %zu)\n", 
                ctx->used_memory, ctx->max_memory, size);
        return -1;  // Out of memory
    }
    
    if (ctx->device_type == GPU_DEVICE_OPENCL) {
        cl_int err;
        cl_context cl_ctx = (cl_context)ctx->context;
        fprintf(stderr, "gpu_allocate: Creating OpenCL buffer...\n");
        cl_mem buffer = clCreateBuffer(
            cl_ctx,
            CL_MEM_READ_WRITE,
            size,
            NULL,
            &err
        );
        
        if (err != CL_SUCCESS) {
            fprintf(stderr, "gpu_allocate: clCreateBuffer failed with error %d\n", err);
            return -1;
        }
        
        fprintf(stderr, "gpu_allocate: Buffer created successfully\n");
        *gpu_ptr = (void*)buffer;
        ctx->used_memory += size;
        return 0;
    }
    
    fprintf(stderr, "gpu_allocate: Unsupported device type %d\n", ctx->device_type);
    return -1;
}

/**
 * Free GPU memory
 */
int gpu_free(gpu_context_t *ctx, void *gpu_ptr) {
    if (ctx == NULL || gpu_ptr == NULL) {
        return -1;
    }
    
    if (ctx->device_type == GPU_DEVICE_OPENCL) {
        cl_mem buffer = (cl_mem)gpu_ptr;
        cl_int err = clReleaseMemObject(buffer);
        
        if (err == CL_SUCCESS) {
            // Estimate size (we'd need to track this better in production)
            // For now, just mark as freed
            return 0;
        }
        
        return -1;
    }
    
    return -1;
}

/**
 * Copy data from CPU to GPU
 */
int gpu_copy_to_device(gpu_context_t *ctx, void *cpu_src, void *gpu_dst, size_t size) {
    fprintf(stderr, "gpu_copy_to_device: size=%zu, ctx=%p\n", size, (void*)ctx);
    if (ctx == NULL || !ctx->available || cpu_src == NULL || gpu_dst == NULL) {
        fprintf(stderr, "gpu_copy_to_device: NULL check failed\n");
        return -1;
    }
    if (ctx->queue == NULL) {
        fprintf(stderr, "gpu_copy_to_device: Queue is NULL\n");
        return -1;
    }
    
    if (ctx->device_type == GPU_DEVICE_OPENCL || ctx->device_type == GPU_DEVICE_ROCM) {
        cl_command_queue queue = (cl_command_queue)ctx->queue;
        cl_mem buffer = (cl_mem)gpu_dst;
        fprintf(stderr, "gpu_copy_to_device: Enqueueing write buffer...\n");
        cl_int err = clEnqueueWriteBuffer(
            queue,
            buffer,
            CL_TRUE,  // Blocking write
            0,        // Offset
            size,     // Size
            cpu_src,  // Source
            0,        // Wait list
            NULL,     // Events
            NULL      // Event
        );
        
        if (err != CL_SUCCESS) {
            fprintf(stderr, "gpu_copy_to_device: clEnqueueWriteBuffer failed with error %d\n", err);
            return -1;
        }
        fprintf(stderr, "gpu_copy_to_device: Copy successful\n");
        return 0;
    }
    
    fprintf(stderr, "gpu_copy_to_device: Unsupported device type\n");
    return -1;
}

/**
 * Copy data from GPU to CPU
 */
int gpu_copy_to_host(gpu_context_t *ctx, void *gpu_src, void *cpu_dst, size_t size) {
    fprintf(stderr, "gpu_copy_to_host: size=%zu\n", size);
    if (ctx == NULL || !ctx->available || gpu_src == NULL || cpu_dst == NULL) {
        fprintf(stderr, "gpu_copy_to_host: NULL check failed\n");
        return -1;
    }
    if (ctx->queue == NULL) {
        fprintf(stderr, "gpu_copy_to_host: Queue is NULL\n");
        return -1;
    }
    
    if (ctx->device_type == GPU_DEVICE_OPENCL || ctx->device_type == GPU_DEVICE_ROCM) {
        cl_command_queue queue = (cl_command_queue)ctx->queue;
        cl_mem buffer = (cl_mem)gpu_src;
        fprintf(stderr, "gpu_copy_to_host: Enqueueing read buffer...\n");
        cl_int err = clEnqueueReadBuffer(
            queue,
            buffer,
            CL_TRUE,  // Blocking read
            0,        // Offset
            size,     // Size
            cpu_dst,  // Destination
            0,        // Wait list
            NULL,     // Events
            NULL      // Event
        );
        
        if (err != CL_SUCCESS) {
            fprintf(stderr, "gpu_copy_to_host: clEnqueueReadBuffer failed with error %d\n", err);
            return -1;
        }
        fprintf(stderr, "gpu_copy_to_host: Copy successful\n");
        return 0;
    }
    
    fprintf(stderr, "gpu_copy_to_host: Unsupported device type\n");
    return -1;
}

