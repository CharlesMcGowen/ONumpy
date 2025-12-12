# Contributing to Onumpy

Thank you for your interest in contributing to Onumpy! This document provides guidelines and instructions for contributing.

## Code of Conduct

- Be respectful and inclusive
- Welcome newcomers and help them learn
- Focus on constructive feedback
- Respect different viewpoints and experiences

## How to Contribute

### Reporting Bugs

1. **Check existing issues**: Make sure the bug hasn't been reported already
2. **Create a new issue**: Use the bug report template
3. **Provide details**:
   - Python version
   - NumPy version
   - GPU model and ROCm version
   - Steps to reproduce
   - Expected vs actual behavior
   - Error messages/tracebacks

### Suggesting Features

1. **Check existing issues**: See if the feature has been suggested
2. **Create a feature request**: Use the feature request template
3. **Describe the use case**: Explain why this feature would be valuable
4. **Propose implementation**: If you have ideas, share them

### Contributing Code

#### Setting Up Development Environment

```bash
# Clone repository
# NOTE: Replace YOUR_GITHUB_USERNAME with your actual GitHub username
git clone https://github.com/YOUR_GITHUB_USERNAME/Onumpy.git
cd Onumpy

# Install development dependencies
pip install -e ".[dev]"

# Build GPU extension
cd numpy_gpu
python setup.py build_ext --inplace
```

#### Development Workflow

1. **Fork the repository**
2. **Create a branch**: `git checkout -b feature/your-feature-name`
3. **Make changes**: Follow coding standards (see below)
4. **Test your changes**: Run tests and benchmarks
5. **Commit changes**: Write clear commit messages
6. **Push to your fork**: `git push origin feature/your-feature-name`
7. **Create pull request**: Provide clear description

#### Coding Standards

- **Python**: Follow PEP 8
- **C/C++**: Follow existing code style
- **Documentation**: Add docstrings for new functions/classes
- **Tests**: Add tests for new features
- **Type hints**: Use type hints where appropriate

#### Code Style

```python
# Good
def gpu_operation(array: np.ndarray, threshold: int = 100000) -> np.ndarray:
    """
    Perform GPU-accelerated operation.
    
    Parameters
    ----------
    array : np.ndarray
        Input array
    threshold : int, optional
        Minimum size for GPU usage, by default 100000
    
    Returns
    -------
    np.ndarray
        Result array
    """
    if array.size < threshold:
        return cpu_operation(array)
    return gpu_operation_impl(array)
```

#### Testing

```bash
# Run basic tests
cd numpy_gpu
python tests/test_basic.py

# Run benchmarks
python benchmarks/benchmark_matmul.py

# Run comprehensive benchmarks
cd ../benchmarks
python run_all_benchmarks.py
```

#### Commit Messages

Use clear, descriptive commit messages:

```
Good: "Add GPU-accelerated tanh operation"
Good: "Fix memory leak in GPU array cleanup"
Good: "Update documentation for installation"

Bad: "fix"
Bad: "update"
Bad: "changes"
```

### Documentation

- Update relevant documentation when adding features
- Add examples for new functionality
- Update README if needed
- Keep docstrings up to date

### Pull Request Process

1. **Update documentation**: If you changed functionality
2. **Add tests**: New features should have tests
3. **Update CHANGELOG**: Document your changes
4. **Ensure tests pass**: All tests should pass
5. **Request review**: Tag relevant maintainers

### Areas for Contribution

#### High Priority
- Additional GPU operations (tanh, sigmoid, etc.)
- Performance optimizations
- Better error handling
- Memory management improvements

#### Medium Priority
- More comprehensive tests
- Additional examples
- Documentation improvements
- CI/CD setup

#### Low Priority
- Support for more GPU architectures
- Additional benchmarks
- Code cleanup and refactoring

## Questions?

- Open an issue for questions
- Check existing documentation
- Review existing code for examples

## License

By contributing, you agree that your contributions will be licensed under the same license as the project.

Thank you for contributing to Onumpy! 🚀

