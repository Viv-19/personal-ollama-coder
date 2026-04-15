"""Check GPU/CUDA status for RTX 4060."""
import torch

print("=" * 50)
print("GPU / CUDA STATUS CHECK")
print("=" * 50)

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Device count: {torch.cuda.device_count()}")
    print(f"Device name: {torch.cuda.get_device_name(0)}")
    props = torch.cuda.get_device_properties(0)
    print(f"VRAM total: {props.total_memory / 1024**3:.1f} GB")
    print(f"Compute capability: {props.major}.{props.minor}")
    
    # Test actual GPU computation
    x = torch.randn(1000, 1000, device="cuda")
    y = torch.matmul(x, x)
    print(f"GPU compute test: PASSED (matrix multiply on CUDA)")
    del x, y
    torch.cuda.empty_cache()
else:
    print("ERROR: No CUDA GPU detected!")
    print("Check that you have NVIDIA drivers and CUDA toolkit installed.")
    print("Also ensure PyTorch was installed with CUDA support:")
    print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
