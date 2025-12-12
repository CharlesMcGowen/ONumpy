#!/usr/bin/env python3
"""
Setup script for Onumpy
Main package setup for pip installation

NOTE: Update 'YOUR_GITHUB_USERNAME' below with your actual GitHub username
      before publishing to PyPI or sharing the repository.
"""
from setuptools import setup, find_packages
from pathlib import Path

# TODO: Replace with your actual GitHub username
GITHUB_USERNAME = "YOUR_GITHUB_USERNAME"

# Read README
readme = Path(__file__).parent / "README.md"
long_description = readme.read_text() if readme.exists() else ""

setup(
    name="onumpy",
    version="0.1.0",
    author="EGO Revolution Team",
    description="GPU-accelerated NumPy for AMD GPUs",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url=f"https://github.com/{GITHUB_USERNAME}/Onumpy",
    packages=find_packages(exclude=["numpy-*", "tests", "benchmarks", "docs", "patches", "analysis"]),
    package_dir={"": "."},
    py_modules=["numpy_bridge"],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=2.0",
        "pyopencl>=2023.1",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-benchmark>=4.0",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "License :: OSI Approved :: MIT License",
        "Operating System :: POSIX :: Linux",
    ],
    keywords="numpy gpu opencl amd rocm acceleration scientific computing",
    project_urls={
        "Bug Reports": f"https://github.com/{GITHUB_USERNAME}/Onumpy/issues",
        "Source": f"https://github.com/{GITHUB_USERNAME}/Onumpy",
        "Documentation": f"https://github.com/{GITHUB_USERNAME}/Onumpy/tree/main/docs",
    },
)

