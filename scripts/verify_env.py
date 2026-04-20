"""
Environment verification script.
Checks that all dependencies are correctly installed.

Usage:
    uv run python scripts/verify_env.py
"""
import sys


def check_import(name: str, package: str = None):
    """Try to import a module and report status."""
    package = package or name
    try:
        mod = __import__(name)
        version = getattr(mod, "__version__", "unknown")
        print(f"  ✓ {package:<20} {version}")
        return True
    except ImportError as e:
        print(f"  ✗ {package:<20} FAILED: {e}")
        return False


def main():
    print("=" * 50)
    print("Environment Verification")
    print("=" * 50)

    all_ok = True

    # Core ML
    print("\n[Core ML]")
    all_ok &= check_import("torch")
    all_ok &= check_import("torchvision")

    # Check CUDA
    try:
        import torch
        print(f"  {'CUDA available':<22} {torch.cuda.is_available()}")
        print(f"  {'GPU count':<22} {torch.cuda.device_count()}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                name = torch.cuda.get_device_name(i)
                mem = torch.cuda.get_device_properties(i).total_mem / 1e9
                print(f"  {'GPU ' + str(i):<22} {name}, {mem:.1f} GB")
            print(f"  {'cuDNN version':<22} {torch.backends.cudnn.version()}")
            print(f"  {'CUDA version':<22} {torch.version.cuda}")
    except Exception as e:
        print(f"  CUDA check failed: {e}")
        all_ok = False

    # HuggingFace
    print("\n[HuggingFace]")
    all_ok &= check_import("transformers")
    all_ok &= check_import("datasets")
    all_ok &= check_import("accelerate")
    all_ok &= check_import("peft")

    # Training
    print("\n[Training]")
    all_ok &= check_import("deepspeed")
    all_ok &= check_import("wandb")

    # Utils
    print("\n[Utilities]")
    all_ok &= check_import("sympy")
    all_ok &= check_import("numpy")
    all_ok &= check_import("scipy")
    all_ok &= check_import("matplotlib")
    all_ok &= check_import("tqdm")
    all_ok &= check_import("yaml", "pyyaml")

    # Project modules
    print("\n[Project Modules]")
    sys.path.insert(0, ".")
    all_ok &= check_import("utils.math_utils", "utils.math_utils")
    all_ok &= check_import("utils.prompt_utils", "utils.prompt_utils")
    all_ok &= check_import("reward.reward_functions", "reward.reward_functions")

    print("\n" + "=" * 50)
    if all_ok:
        print("All checks passed! ✓")
    else:
        print("Some checks failed. ✗")
        print("Run 'uv sync' to install missing dependencies.")
    print("=" * 50)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
