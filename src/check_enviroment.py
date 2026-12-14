import platform
import sys
from importlib.metadata import version

import torch
from catboost.utils import get_gpu_device_count

PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "catboost",
    "lightgbm",
    "xgboost",
    "torch",
    "matplotlib",
    "seaborn",
    "pytest",
    "ruff",
]


def main():
    print("=" * 50)
    print("SYSTEM INFORMATION")
    print("=" * 50)

    print(f"Python: {platform.python_version()}")
    print(f"OS: {platform.platform()}")
    print(f"Interpreter: {sys.executable}")

    print("\n" + "=" * 50)
    print("PACKAGE VERSIONS")
    print("=" * 50)

    for package in PACKAGES:
        print(f"{package:20} {version(package)}")

    print("\n" + "=" * 50)
    print("GPU INFORMATION")
    print("=" * 50)

    print(f"PyTorch CUDA available: {torch.cuda.is_available()}")
    print(f"PyTorch CUDA version: {torch.version.cuda}")
    print(f"CatBoost GPU count: {get_gpu_device_count()}")

    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)

        print(f"GPU: {properties.name}")
        print(f"VRAM: {properties.total_memory / 1024**3:.2f} GiB")

        tensor = torch.rand(100, 100, device="cuda")
        result = tensor @ tensor

        print(f"CUDA computation: OK ({result.device})")

    else:
        tensor = torch.rand(100, 100)
        result = tensor @ tensor

        print(f"CPU computation: OK ({result.device})")


if __name__ == "__main__":
    main()
