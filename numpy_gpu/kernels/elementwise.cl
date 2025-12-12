/*
 * OpenCL Kernels for Element-wise Operations
 * Optimized for AMD RDNA1 (RX 5700 XT)
 * Wavefront size: 64
 */

// Vector addition: out = a + b
__kernel void add_f32(
    __global const float *a,
    __global const float *b,
    __global float *out,
    const int n
) {
    int gid = get_global_id(0);
    if (gid < n) {
        out[gid] = a[gid] + b[gid];
    }
}

// Vector multiplication: out = a * b
__kernel void multiply_f32(
    __global const float *a,
    __global const float *b,
    __global float *out,
    const int n
) {
    int gid = get_global_id(0);
    if (gid < n) {
        out[gid] = a[gid] * b[gid];
    }
}

// Exponential: out = exp(in)
__kernel void exp_f32(
    __global const float *in,
    __global float *out,
    const int n
) {
    int gid = get_global_id(0);
    if (gid < n) {
        out[gid] = exp(in[gid]);
    }
}

// Natural logarithm: out = log(in)
__kernel void log_f32(
    __global const float *in,
    __global float *out,
    const int n
) {
    int gid = get_global_id(0);
    if (gid < n) {
        out[gid] = log(in[gid]);
    }
}

// Sine: out = sin(in)
__kernel void sin_f32(
    __global const float *in,
    __global float *out,
    const int n
) {
    int gid = get_global_id(0);
    if (gid < n) {
        out[gid] = sin(in[gid]);
    }
}

// Cosine: out = cos(in)
__kernel void cos_f32(
    __global const float *in,
    __global float *out,
    const int n
) {
    int gid = get_global_id(0);
    if (gid < n) {
        out[gid] = cos(in[gid]);
    }
}

// Square root: out = sqrt(in)
__kernel void sqrt_f32(
    __global const float *in,
    __global float *out,
    const int n
) {
    int gid = get_global_id(0);
    if (gid < n) {
        out[gid] = sqrt(in[gid]);
    }
}

// Power: out = pow(base, exp)
__kernel void pow_f32(
    __global const float *base,
    __global const float *exp,
    __global float *out,
    const int n
) {
    int gid = get_global_id(0);
    if (gid < n) {
        out[gid] = pow(base[gid], exp[gid]);
    }
}

// Optimized version using local memory for better cache performance
// (RDNA1 has good L1 cache, but local memory can help for repeated access)
__kernel void add_f32_optimized(
    __global const float *a,
    __global const float *b,
    __global float *out,
    const int n,
    __local float *local_a,
    __local float *local_b
) {
    int gid = get_global_id(0);
    int lid = get_local_id(0);
    int local_size = get_local_size(0);
    int group_id = get_group_id(0);
    
    // Load data into local memory (cooperative loading)
    if (gid < n) {
        local_a[lid] = a[gid];
        local_b[lid] = b[gid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    
    // Process with local memory access
    if (gid < n) {
        out[gid] = local_a[lid] + local_b[lid];
    }
}

