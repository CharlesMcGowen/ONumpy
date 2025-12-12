#!/usr/bin/env python3
"""
Machine Learning Training Example
Demonstrates Onumpy usage in ML training scenarios
"""
import sys
from pathlib import Path

# Add numpy_bridge to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from numpy_bridge import np

def example_training_batch():
    """Example: Processing training batches"""
    print("=" * 60)
    print("ML Training Example: Processing Batches")
    print("=" * 60)
    
    if not np.GPU_AVAILABLE:
        print("⚠️  GPU not available, using CPU")
    
    # Simulate training batch
    batch_size = 64
    sequence_length = 177
    d_model = 256
    
    # Create input data
    input_data = np.random.rand(batch_size, sequence_length, d_model).astype(np.float32)
    print(f"Input shape: {input_data.shape}")
    print(f"Total elements: {input_data.size:,}")
    
    # Simulate attention weights
    attention_weights = np.random.rand(batch_size, sequence_length, sequence_length).astype(np.float32)
    
    # Matrix operations (automatically use GPU for large matrices)
    # Attention: Q @ K^T
    q = input_data
    k = input_data
    attention_scores = np.matmul(q, k.transpose(0, 2, 1))
    print(f"Attention scores shape: {attention_scores.shape}")
    
    # Apply softmax (using exp)
    attention_scores_exp = np.exp(attention_scores - attention_scores.max(axis=-1, keepdims=True))
    attention_probs = attention_scores_exp / attention_scores_exp.sum(axis=-1, keepdims=True)
    print(f"Attention probabilities shape: {attention_probs.shape}")
    
    # Apply to values
    v = input_data
    output = np.matmul(attention_probs, v)
    print(f"Output shape: {output.shape}")
    
    print("✅ Training batch processed successfully")
    print()

def example_activation_functions():
    """Example: Common activation functions"""
    print("=" * 60)
    print("ML Training Example: Activation Functions")
    print("=" * 60)
    
    if not np.GPU_AVAILABLE:
        print("⚠️  GPU not available, using CPU")
    
    # Create layer output
    size = 1000000
    layer_output = np.random.randn(size).astype(np.float32)
    print(f"Layer output size: {size:,}")
    
    # ReLU (using maximum)
    relu_output = np.maximum(layer_output, 0)
    print(f"ReLU output: {relu_output.max():.4f} (max), {relu_output.mean():.4f} (mean)")
    
    # Sigmoid (using exp)
    sigmoid_output = 1 / (1 + np.exp(-layer_output))
    print(f"Sigmoid output: {sigmoid_output.min():.4f} (min), {sigmoid_output.max():.4f} (max)")
    
    # Tanh (using exp)
    tanh_output = np.tanh(layer_output)
    print(f"Tanh output: {tanh_output.min():.4f} (min), {tanh_output.max():.4f} (max)")
    
    print("✅ Activation functions computed")
    print()

def example_loss_computation():
    """Example: Loss computation"""
    print("=" * 60)
    print("ML Training Example: Loss Computation")
    print("=" * 60)
    
    if not np.GPU_AVAILABLE:
        print("⚠️  GPU not available, using CPU")
    
    # Simulate predictions and targets
    batch_size = 128
    num_classes = 1000
    
    predictions = np.random.rand(batch_size, num_classes).astype(np.float32)
    predictions = np.exp(predictions - predictions.max(axis=1, keepdims=True))
    predictions = predictions / predictions.sum(axis=1, keepdims=True)  # Softmax
    
    targets = np.random.randint(0, num_classes, size=batch_size)
    target_one_hot = np.zeros((batch_size, num_classes), dtype=np.float32)
    target_one_hot[np.arange(batch_size), targets] = 1.0
    
    print(f"Predictions shape: {predictions.shape}")
    print(f"Targets shape: {target_one_hot.shape}")
    
    # Cross-entropy loss
    epsilon = 1e-8
    loss = -np.sum(target_one_hot * np.log(predictions + epsilon), axis=1)
    mean_loss = np.mean(loss)
    
    print(f"Mean cross-entropy loss: {mean_loss:.4f}")
    
    # Gradient computation (simplified)
    gradient = predictions - target_one_hot
    gradient_norm = np.sqrt(np.sum(gradient ** 2, axis=1))
    mean_gradient_norm = np.mean(gradient_norm)
    
    print(f"Mean gradient norm: {mean_gradient_norm:.4f}")
    
    print("✅ Loss computed successfully")
    print()

def example_gradient_accumulation():
    """Example: Gradient accumulation"""
    print("=" * 60)
    print("ML Training Example: Gradient Accumulation")
    print("=" * 60)
    
    if not np.GPU_AVAILABLE:
        print("⚠️  GPU not available, using CPU")
    
    # Simulate gradients from multiple batches
    num_batches = 4
    gradient_shape = (256, 512)
    
    accumulated_gradient = np.zeros(gradient_shape, dtype=np.float32)
    
    for i in range(num_batches):
        # Simulate gradient from batch
        batch_gradient = np.random.randn(*gradient_shape).astype(np.float32)
        accumulated_gradient += batch_gradient
        print(f"Batch {i+1}: Accumulated gradient norm: {np.sqrt(np.sum(accumulated_gradient**2)):.4f}")
    
    # Average
    accumulated_gradient /= num_batches
    final_norm = np.sqrt(np.sum(accumulated_gradient**2))
    print(f"Final averaged gradient norm: {final_norm:.4f}")
    
    print("✅ Gradient accumulation completed")
    print()

def main():
    """Run all ML examples"""
    print("\n" + "=" * 60)
    print("Onumpy - Machine Learning Training Examples")
    print("=" * 60 + "\n")
    
    example_training_batch()
    example_activation_functions()
    example_loss_computation()
    example_gradient_accumulation()
    
    print("=" * 60)
    print("ML examples completed!")
    print("=" * 60)

if __name__ == '__main__':
    main()

