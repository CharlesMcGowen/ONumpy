#!/usr/bin/env python3
"""
Volkner Integration Example

Shows how to use NumPy GPU with Volkner training workloads
"""

import sys
from pathlib import Path

# Add workspace root
workspace_root = Path(__file__).parent.parent.parent.parent
if str(workspace_root) not in sys.path:
    sys.path.insert(0, str(workspace_root))

try:
    import numpy_gpu as npg
    GPU_AVAILABLE = npg.GPU_AVAILABLE
except ImportError:
    import numpy as npg
    GPU_AVAILABLE = False
    print("⚠️  numpy_gpu not available, using regular NumPy")

import numpy as np

def example_training_data_creation():
    """Example: Create training data arrays on GPU"""
    print("=" * 60)
    print("Example: Training Data Creation")
    print("=" * 60)
    
    batch_size = 64
    seq_len = 177
    d_model = 256
    
    print(f"Creating training batch: {batch_size}x{seq_len}x{d_model}")
    
    if GPU_AVAILABLE:
        # Create on GPU
        input_data = npg.array_gpu(
            np.random.rand(batch_size, seq_len, d_model).astype(np.float32),
            device='gpu'
        )
        print(f"✅ Created GPU array: {input_data.shape}")
        print(f"   On GPU: {input_data.is_on_gpu if hasattr(input_data, 'is_on_gpu') else 'N/A'}")
    else:
        # Fallback to CPU
        input_data = np.random.rand(batch_size, seq_len, d_model).astype(np.float32)
        print(f"✅ Created CPU array: {input_data.shape}")
    
    return input_data

def example_mamba_ssm_operation():
    """Example: Mamba SSM matrix operations"""
    print("\n" + "=" * 60)
    print("Example: Mamba SSM Matrix Operations")
    print("=" * 60)
    
    # Simulate Mamba SSM state matrices
    d_state = 16
    d_inner = 512
    batch_size = 64
    
    A = np.random.rand(d_state, d_inner).astype(np.float32)
    B = np.random.rand(d_inner, d_state).astype(np.float32)
    x = np.random.rand(batch_size, d_inner).astype(np.float32)
    
    print(f"State matrix A: {A.shape}")
    print(f"Input matrix B: {B.shape}")
    print(f"Input x: {x.shape}")
    
    # Matrix operations (would use GPU if available and large enough)
    if GPU_AVAILABLE:
        # Use GPU matmul
        result = npg.matmul(x, B)  # [batch_size, d_state]
        print(f"✅ GPU matmul result: {result.shape}")
    else:
        # Fallback to NumPy
        result = np.matmul(x, B)
        print(f"✅ NumPy matmul result: {result.shape}")
    
    return result

def example_transformer_attention():
    """Example: Transformer attention operations"""
    print("\n" + "=" * 60)
    print("Example: Transformer Attention")
    print("=" * 60)
    
    batch_size = 32
    seq_len = 177
    d_model = 256
    num_heads = 4
    head_dim = d_model // num_heads
    
    # Attention matrices
    Q = np.random.rand(batch_size, num_heads, seq_len, head_dim).astype(np.float32)
    K = np.random.rand(batch_size, num_heads, seq_len, head_dim).astype(np.float32)
    V = np.random.rand(batch_size, num_heads, seq_len, head_dim).astype(np.float32)
    
    print(f"Query Q: {Q.shape}")
    print(f"Key K: {K.shape}")
    print(f"Value V: {V.shape}")
    
    # Attention computation: Q @ K^T
    if GPU_AVAILABLE:
        # Reshape for matmul
        Q_flat = Q.reshape(batch_size * num_heads, seq_len, head_dim)
        K_flat = K.reshape(batch_size * num_heads, seq_len, head_dim)
        
        # Compute attention scores (would use GPU)
        scores = npg.matmul(Q_flat, np.transpose(K_flat, (0, 2, 1)))
        print(f"✅ GPU attention scores: {scores.shape}")
    else:
        scores = np.matmul(Q, np.transpose(K, (0, 1, 3, 2)))
        print(f"✅ NumPy attention scores: {scores.shape}")
    
    return scores

def example_elementwise_operations():
    """Example: Element-wise operations on large arrays"""
    print("\n" + "=" * 60)
    print("Example: Element-wise Operations")
    print("=" * 60)
    
    # Large array (would benefit from GPU)
    size = 1000000
    arr = np.random.rand(size).astype(np.float32)
    
    print(f"Array size: {size:,} elements")
    
    if GPU_AVAILABLE:
        # GPU-accelerated operations
        result_exp = npg.gpu_exp(arr)
        result_log = npg.gpu_log(arr + 1)
        result_sin = npg.gpu_sin(arr)
        
        print(f"✅ GPU exp: {result_exp.shape}")
        print(f"✅ GPU log: {result_log.shape}")
        print(f"✅ GPU sin: {result_sin.shape}")
    else:
        # CPU operations
        result_exp = np.exp(arr)
        result_log = np.log(arr + 1)
        result_sin = np.sin(arr)
        
        print(f"✅ NumPy exp: {result_exp.shape}")
        print(f"✅ NumPy log: {result_log.shape}")
        print(f"✅ NumPy sin: {result_sin.shape}")
    
    return result_exp, result_log, result_sin

def main():
    """Run all examples"""
    print("\n🎯 NumPy GPU - Volkner Integration Examples\n")
    print(f"GPU Available: {GPU_AVAILABLE}\n")
    
    try:
        example_training_data_creation()
        example_mamba_ssm_operation()
        example_transformer_attention()
        example_elementwise_operations()
        
        print("\n" + "=" * 60)
        print("✅ All examples completed!")
        print("=" * 60)
        
        if not GPU_AVAILABLE:
            print("\n💡 To enable GPU acceleration:")
            print("   1. Build the extension: python setup.py build_ext --inplace")
            print("   2. Ensure OpenCL/ROCm is installed")
            print("   3. Verify GPU is detected")
        
        return 0
    except Exception as e:
        print(f"\n❌ Error running examples: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == '__main__':
    sys.exit(main())

