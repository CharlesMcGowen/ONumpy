/*
 * rocBLAS Wrapper
 * 
 * Wraps rocBLAS functions for AMD GPU matrix operations
 */

#include "gpu_numpy.h"
#include <stdlib.h>

#ifdef HAVE_ROCBLAS
#include <rocblas/rocblas.h>

/* rocBLAS handle (global, initialized once) */
static rocblas_handle rocblas_handle = NULL;
static int rocblas_initialized = 0;

/**
 * Initialize rocBLAS
 */
int rocblas_init() {
    if (rocblas_initialized) {
        return 0;
    }
    
    rocblas_status status = rocblas_create_handle(&rocblas_handle);
    if (status != rocblas_status_success) {
        return -1;
    }
    
    rocblas_initialized = 1;
    return 0;
}

/**
 * Shutdown rocBLAS
 */
void rocblas_shutdown() {
    if (rocblas_handle != NULL) {
        rocblas_destroy_handle(rocblas_handle);
        rocblas_handle = NULL;
    }
    rocblas_initialized = 0;
}

/**
 * GPU matrix multiplication using rocBLAS
 * C = alpha * A * B + beta * C
 */
int rocblas_matmul_f32(
    gpu_context_t *ctx,
    void *A, void *B, void *C,
    int M, int N, int K,
    int lda, int ldb, int ldc,
    float alpha, float beta
) {
    if (!rocblas_initialized) {
        if (rocblas_init() != 0) {
            return -1;
        }
    }
    
    // rocBLAS uses column-major, NumPy uses row-major
    // So we need to transpose: C^T = (A*B)^T = B^T * A^T
    rocblas_status status = rocblas_sgemm(
        rocblas_handle,
        rocblas_operation_transpose,  // A^T (because row-major)
        rocblas_operation_transpose,  // B^T
        M, N, K,
        &alpha,
        (const float*)B, ldb,  // B^T in rocBLAS = B in NumPy
        (const float*)A, lda,  // A^T in rocBLAS = A in NumPy
        &beta,
        (float*)C, ldc
    );
    
    return (status == rocblas_status_success) ? 0 : -1;
}

/**
 * GPU dot product using rocBLAS
 */
int rocblas_dot_f32(
    gpu_context_t *ctx,
    void *x, void *y,
    int n,
    void *result
) {
    if (!rocblas_initialized) {
        if (rocblas_init() != 0) {
            return -1;
        }
    }
    
    rocblas_status status = rocblas_sdot(
        rocblas_handle,
        n,
        (const float*)x, 1,
        (const float*)y, 1,
        (float*)result
    );
    
    return (status == rocblas_status_success) ? 0 : -1;
}

#else
/* Stub implementations when rocBLAS not available */

int rocblas_init() {
    return -1;
}

void rocblas_shutdown() {
}

int rocblas_matmul_f32(
    gpu_context_t *ctx,
    void *A, void *B, void *C,
    int M, int N, int K,
    int lda, int ldb, int ldc,
    float alpha, float beta
) {
    return -1;
}

int rocblas_dot_f32(
    gpu_context_t *ctx,
    void *x, void *y,
    int n,
    void *result
) {
    return -1;
}

#endif /* HAVE_ROCBLAS */

