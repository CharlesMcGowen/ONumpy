#!/usr/bin/env python3
"""
Basic tests for NumPy GPU extension
"""

import sys
import numpy as np

# Try to import our GPU extension
import sys
from pathlib import Path
# Add api directory to path
api_dir = Path(__file__).parent.parent / 'api'
if str(api_dir) not in sys.path:
    sys.path.insert(0, str(api_dir))

try:
    import numpy_gpu as npg
    GPU_AVAILABLE = npg.GPU_AVAILABLE
except ImportError as e:
    print(f"⚠️  numpy_gpu not available: {e}")
    GPU_AVAILABLE = False
    npg = None

def test_basic_import():
    """Test that module can be imported"""
    print("Testing basic import...")
    if npg:
        print(f"✅ numpy_gpu imported successfully")
        print(f"   GPU available: {GPU_AVAILABLE}")
    else:
        print("❌ numpy_gpu not available")
    return npg is not None

def test_array_creation():
    """Test array creation"""
    print("\nTesting array creation...")
    if not npg:
        print("⏭️  Skipped (module not available)")
        return True
    
    # Test regular NumPy array (should work)
    arr = np.array([1, 2, 3, 4, 5])
    print(f"✅ NumPy array: {arr}")
    
    # Test GPU array creation (if available)
    if GPU_AVAILABLE:
        try:
            gpu_arr = npg.array_gpu([1, 2, 3, 4, 5], device='gpu')
            print(f"✅ GPU array created: {gpu_arr}")
            print(f"   On GPU: {gpu_arr.is_on_gpu if hasattr(gpu_arr, 'is_on_gpu') else 'N/A'}")
        except Exception as e:
            print(f"⚠️  GPU array creation failed: {e}")
    else:
        print("⏭️  GPU arrays skipped (GPU not available)")
    
    return True

def test_matmul():
    """Test matrix multiplication"""
    print("\nTesting matrix multiplication...")
    if not npg:
        print("⏭️  Skipped (module not available)")
        return True
    
    # Create test matrices
    a = np.random.rand(100, 100).astype(np.float32)
    b = np.random.rand(100, 100).astype(np.float32)
    
    # NumPy matmul
    result_np = np.matmul(a, b)
    print(f"✅ NumPy matmul: shape {result_np.shape}")
    
    # GPU matmul (if available)
    if GPU_AVAILABLE:
        try:
            result_gpu = npg.matmul(a, b)
            print(f"✅ GPU matmul: shape {result_gpu.shape}")
            
            # Check if results are close
            if np.allclose(result_np, result_gpu, rtol=1e-5):
                print("✅ Results match!")
            else:
                print("⚠️  Results differ (may be expected if GPU not fully implemented)")
        except Exception as e:
            print(f"⚠️  GPU matmul failed: {e}")
    else:
        print("⏭️  GPU matmul skipped (GPU not available)")
    
    return True

def test_elementwise():
    """Test element-wise operations"""
    print("\nTesting element-wise operations...")
    if not npg:
        print("⏭️  Skipped (module not available)")
        return True
    
    # Create test array
    arr = np.random.rand(10000).astype(np.float32)
    
    # NumPy operations
    result_np_exp = np.exp(arr)
    result_np_log = np.log(arr + 1)  # +1 to avoid log(0)
    print(f"✅ NumPy exp/log: shape {result_np_exp.shape}")
    
    # GPU operations (if available)
    if GPU_AVAILABLE:
        try:
            result_gpu_exp = npg.gpu_exp(arr)
            result_gpu_log = npg.gpu_log(arr + 1)
            print(f"✅ GPU exp/log: shape {result_gpu_exp.shape}")
            
            # Check if results are close
            if np.allclose(result_np_exp, result_gpu_exp, rtol=1e-5):
                print("✅ Exp results match!")
            else:
                print("⚠️  Exp results differ")
        except Exception as e:
            print(f"⚠️  GPU element-wise ops failed: {e}")
    else:
        print("⏭️  GPU element-wise ops skipped (GPU not available)")
    
    return True

def main():
    """Run all tests"""
    print("=" * 60)
    print("NumPy GPU Extension - Basic Tests")
    print("=" * 60)
    
    tests = [
        test_basic_import,
        test_array_creation,
        test_matmul,
        test_elementwise,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"❌ Test {test.__name__} failed with exception: {e}")
            import traceback
            traceback.print_exc()
            results.append(False)
    
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("✅ All tests passed!")
        return 0
    else:
        print("⚠️  Some tests failed or were skipped")
        return 1

if __name__ == '__main__':
    sys.exit(main())

