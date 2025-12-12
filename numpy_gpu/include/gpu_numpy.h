#ifndef GPU_NUMPY_H
#define GPU_NUMPY_H

#include <Python.h>
#include <numpy/arrayobject.h>
#include <numpy/ndarraytypes.h>

/* GPU Device Types */
typedef enum {
    GPU_DEVICE_CPU = 0,
    GPU_DEVICE_OPENCL = 1,
    GPU_DEVICE_ROCM = 2,
    GPU_DEVICE_CUDA = 3
} gpu_device_type_t;

/* GPU Context */
typedef struct {
    gpu_device_type_t device_type;
    void *context;           // OpenCL context, ROCm context, etc.
    void *queue;             // Command queue
    int device_id;
    int available;
    size_t max_memory;       // Maximum GPU memory in bytes
    size_t used_memory;      // Currently used memory
} gpu_context_t;

/* GPU Array Structure */
typedef struct {
    PyArrayObject base;      // NumPy array base
    gpu_context_t *gpu_ctx;  // GPU context
    void *gpu_data;          // GPU memory pointer
    int on_gpu;              // 1 if data is on GPU, 0 if on CPU
    int auto_sync;           // Auto-sync CPU/GPU data
} gpu_array_t;

/* Function Declarations */

/* GPU Context Management */
gpu_context_t* gpu_init_context(gpu_device_type_t device_type, int device_id);
void gpu_free_context(gpu_context_t *ctx);
int gpu_is_available(gpu_device_type_t device_type);
gpu_device_type_t detect_gpu_device(void);
int opencl_init_context(gpu_context_t *ctx);

/* GPU Memory Management */
int gpu_allocate(gpu_context_t *ctx, size_t size, void **gpu_ptr);
int gpu_free(gpu_context_t *ctx, void *gpu_ptr);
int gpu_copy_to_device(gpu_context_t *ctx, void *cpu_src, void *gpu_dst, size_t size);
int gpu_copy_to_host(gpu_context_t *ctx, void *gpu_src, void *cpu_dst, size_t size);

/* GPU Dispatch */
int should_use_gpu(PyArrayObject *arr, size_t threshold);
size_t get_optimal_workgroup_size(size_t total_work_items);
int gpu_matmul(PyArrayObject *a, PyArrayObject *b, PyArrayObject *out, gpu_context_t *ctx);
int gpu_dot(PyArrayObject *a, PyArrayObject *b, PyArrayObject *out, gpu_context_t *ctx);

/* Element-wise Operations */
int gpu_add(PyArrayObject *a, PyArrayObject *b, PyArrayObject *out, gpu_context_t *ctx);
int gpu_multiply(PyArrayObject *a, PyArrayObject *b, PyArrayObject *out, gpu_context_t *ctx);
int gpu_exp(PyArrayObject *in, PyArrayObject *out, gpu_context_t *ctx);
int gpu_log(PyArrayObject *in, PyArrayObject *out, gpu_context_t *ctx);
int gpu_sin(PyArrayObject *in, PyArrayObject *out, gpu_context_t *ctx);
int gpu_cos(PyArrayObject *in, PyArrayObject *out, gpu_context_t *ctx);

/* Reductions */
int gpu_sum(PyArrayObject *in, PyArrayObject *out, int axis, gpu_context_t *ctx);
int gpu_mean(PyArrayObject *in, PyArrayObject *out, int axis, gpu_context_t *ctx);
int gpu_max(PyArrayObject *in, PyArrayObject *out, int axis, gpu_context_t *ctx);
int gpu_min(PyArrayObject *in, PyArrayObject *out, int axis, gpu_context_t *ctx);

/* Thresholds for GPU dispatch (in elements) */
#define GPU_MATMUL_THRESHOLD (1000 * 1000)      // 1M elements
#define GPU_ELEMENTWISE_THRESHOLD (100000)      // 100K elements
#define GPU_REDUCTION_THRESHOLD (1000000)       // 1M elements

/* RDNA1 Optimizations */
#define RDNA1_WAVEFRONT_SIZE 64
#define RDNA1_COMPUTE_UNITS 20
#define RDNA1_VRAM_GB 8

#endif /* GPU_NUMPY_H */

