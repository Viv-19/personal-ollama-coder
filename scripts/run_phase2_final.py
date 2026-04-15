"""
Phase 2 FINAL - Merge LoRA + GGUF + Quantize + Ollama
=====================================================
All-in-one script. Runs Steps 1-3 (merge, convert, quantize).
Steps 4-5 (Ollama create + test) are done separately via CLI.

Fixes applied from previous failed attempts:
  - Uses dtype= instead of torch_dtype= (deprecated warning fix)
  - Does NOT install llama.cpp requirements.txt (broke torch/numpy)
  - Installs only 'gguf' package for conversion
  - Builds llama-quantize with -DGGML_CUDA=OFF (avoids CUDA toolset error)
  - Everything saved to C: drive (51GB free)
"""

import os, sys, gc, subprocess, traceback

os.environ["PYTHONUTF8"] = "1"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "vivesh_ml_output")
ADAPTER_DIR = os.path.join(OUTPUT_DIR, "code_llama3b_adapters")
MERGED_DIR = os.path.join(OUTPUT_DIR, "merged_model")
LLAMA_CPP_DIR = os.path.join(OUTPUT_DIR, "llama.cpp")
FP16_GGUF = os.path.join(OUTPUT_DIR, "code-llama-3b-fp16.gguf")
Q4_GGUF = os.path.join(OUTPUT_DIR, "code-llama-3b-Q4_K_M.gguf")
MODEL_ID = "meta-llama/Llama-3.2-3B"
HF_TOKEN = "YOUR_HF_TOKEN"

def print_bar(msg):
    print(f"\n{'='*60}\n{msg}\n{'='*60}")

def check_disk_space():
    import shutil
    free = shutil.disk_usage(OUTPUT_DIR).free / 1024**3
    print(f"[DISK] C: drive free space: {free:.1f} GB")
    if free < 20:
        print("[ERROR] Need at least 20GB free on C: drive!")
        sys.exit(1)
    return free

# ============================================================
# PREFLIGHT CHECKS
# ============================================================
print_bar("Phase 2 - PREFLIGHT CHECKS")

import torch
if not torch.cuda.is_available():
    print("[ERROR] No CUDA GPU!"); sys.exit(1)

gpu = torch.cuda.get_device_name(0)
vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
vram_free = (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()) / 1024**3
print(f"[GPU] {gpu} | Total: {vram:.1f}GB | Free: {vram_free:.1f}GB")

if not os.path.exists(os.path.join(ADAPTER_DIR, "adapter_model.safetensors")):
    print(f"[ERROR] LoRA adapters not found at {ADAPTER_DIR}"); sys.exit(1)
print(f"[OK] LoRA adapters found at {ADAPTER_DIR}")

free = check_disk_space()
print(f"[OK] All preflight checks passed\n")

# ============================================================
# STEP 1: MERGE LORA INTO BASE MODEL (on GPU)
# ============================================================
print_bar("STEP 1/3: Merge LoRA into Base Model")

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from huggingface_hub import login

login(token=HF_TOKEN)
print("[OK] HuggingFace login successful")

print("[LOADING] Base model in FP16 on GPU...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float16,       # NOT torch_dtype (deprecated)
    device_map="auto",
    token=HF_TOKEN,
    low_cpu_mem_usage=True,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
print(f"[OK] Base model loaded | VRAM: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

print("[MERGING] Attaching LoRA and merging weights...")
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
merged = model.merge_and_unload()
print("[OK] LoRA merged into base weights")

print(f"[SAVING] Writing merged model to {MERGED_DIR}...")
os.makedirs(MERGED_DIR, exist_ok=True)
merged.save_pretrained(MERGED_DIR, safe_serialization=True)
tokenizer.save_pretrained(MERGED_DIR)
merged_size = sum(f.stat().st_size for f in __import__('pathlib').Path(MERGED_DIR).rglob('*') if f.is_file()) / 1024**3
print(f"[OK] Merged model saved: {merged_size:.2f} GB")

# Free ALL VRAM
del model, base_model, merged
gc.collect()
torch.cuda.empty_cache()
print(f"[OK] VRAM freed | Now using: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

# ============================================================
# STEP 2: CONVERT TO GGUF (Python only, no C++ needed)
# ============================================================
print_bar("STEP 2/3: Convert to GGUF Format")

# Clone llama.cpp (shallow) - only for the Python conversion script
if not os.path.exists(LLAMA_CPP_DIR):
    print("[CLONING] llama.cpp (shallow, for conversion script only)...")
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp", LLAMA_CPP_DIR],
        check=True,
    )
    print("[OK] llama.cpp cloned")

# Install ONLY the gguf package — NOT the full requirements.txt
print("[INSTALL] Installing 'gguf' package (NOT llama.cpp requirements.txt)...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gguf"], check=True)
print("[OK] gguf package installed")

# Find conversion script
convert_script = os.path.join(LLAMA_CPP_DIR, "convert_hf_to_gguf.py")
if not os.path.exists(convert_script):
    convert_script = os.path.join(LLAMA_CPP_DIR, "convert-hf-to-gguf.py")
if not os.path.exists(convert_script):
    print("[ERROR] convert_hf_to_gguf.py not found!")
    sys.exit(1)

print(f"[CONVERTING] {MERGED_DIR} -> {FP16_GGUF}")
result = subprocess.run(
    [sys.executable, convert_script, MERGED_DIR, "--outfile", FP16_GGUF, "--outtype", "f16"],
    capture_output=True, text=True, encoding="utf-8", errors="replace",
)
if result.returncode != 0:
    print(f"[ERROR] GGUF conversion failed!\nSTDOUT:\n{result.stdout[-500:]}\nSTDERR:\n{result.stderr[-500:]}")
    sys.exit(1)

fp16_size = os.path.getsize(FP16_GGUF) / 1024**3
print(f"[OK] FP16 GGUF created: {fp16_size:.2f} GB")

# ============================================================
# STEP 3: QUANTIZE TO Q4_K_M
# ============================================================
print_bar("STEP 3/3: Quantize to Q4_K_M")

build_dir = os.path.join(LLAMA_CPP_DIR, "build")
os.makedirs(build_dir, exist_ok=True)

# Build with CUDA OFF (avoids "No CUDA toolset found" error on Windows)
print("[BUILDING] llama-quantize (cmake, NO CUDA to avoid toolset error)...")
r1 = subprocess.run(["cmake", "..", "-DGGML_CUDA=OFF"], cwd=build_dir, capture_output=True, text=True)
if r1.returncode != 0:
    print(f"[WARN] cmake configure output: {r1.stderr[-300:]}")

r2 = subprocess.run(
    ["cmake", "--build", ".", "--config", "Release", "--target", "llama-quantize", "-j"],
    cwd=build_dir, capture_output=True, text=True,
)
if r2.returncode != 0:
    print(f"[ERROR] Build failed:\n{r2.stderr[-500:]}")
    sys.exit(1)

# Find the binary
quantize_bin = None
for p in [
    os.path.join(build_dir, "bin", "Release", "llama-quantize.exe"),
    os.path.join(build_dir, "bin", "llama-quantize.exe"),
    os.path.join(build_dir, "Release", "llama-quantize.exe"),
]:
    if os.path.exists(p):
        quantize_bin = p
        break

if not quantize_bin:
    print("[ERROR] llama-quantize.exe not found after build!")
    sys.exit(1)

print(f"[QUANTIZING] {FP16_GGUF} -> Q4_K_M...")
result = subprocess.run(
    [quantize_bin, FP16_GGUF, Q4_GGUF, "Q4_K_M"],
    capture_output=True, text=True, encoding="utf-8", errors="replace",
)
if result.returncode != 0:
    print(f"[ERROR] Quantization failed:\n{result.stderr[-500:]}")
    sys.exit(1)

q4_size = os.path.getsize(Q4_GGUF) / 1024**3
print(f"[OK] Q4_K_M GGUF created: {q4_size:.2f} GB")

# ============================================================
# DONE - SUMMARY
# ============================================================
print_bar("ALL 3 STEPS COMPLETE!")
print(f"  Merged model:  {MERGED_DIR} ({merged_size:.2f} GB) — DELETE LATER")
print(f"  FP16 GGUF:     {FP16_GGUF} ({fp16_size:.2f} GB) — DELETE LATER")
print(f"  Q4_K_M GGUF:   {Q4_GGUF} ({q4_size:.2f} GB) — KEEP THIS!")
print()
print("Next: Run these commands manually:")
print(f'  ollama create vivesh-coder -f Modelfile')
print(f'  ollama run vivesh-coder')
check_disk_space()
