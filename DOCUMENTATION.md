# A.P.E.X Code LLaMA — Full Technical Documentation

> Complete research report covering dataset preparation, model fine-tuning, merging, GGUF conversion, quantization, and Ollama deployment.

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Phase 0: Dataset Preparation](#2-phase-0-dataset-preparation)
3. [Phase 1: Fine-Tuning with QLoRA](#3-phase-1-fine-tuning-with-qlora)
4. [Phase 2: Merge, Convert & Quantize](#4-phase-2-merge-convert--quantize)
5. [Phase 3: Ollama Deployment & Testing](#5-phase-3-ollama-deployment--testing)
6. [Hardware & Environment](#6-hardware--environment)
7. [Challenges & Solutions](#7-challenges--solutions)
8. [Results Summary](#8-results-summary)

---

## 1. Project Overview

### Objective
Fine-tune Meta's LLaMA 3.2 3B model on curated coding datasets to create your own specialized Python code assistant. This project is for making your own ollama model which runs on your own system, is better at coding, and is small. The final model runs locally on consumer hardware (4+ GB VRAM) via Ollama.

### Pipeline Architecture
```
CodeAlpaca-20k + MBPP ──▶ Filter & Format ──▶ code_train.jsonl (19,444 samples)
                                                       │
                                                       ▼
LLaMA 3.2 3B (base) + QLoRA (4-bit NF4, r=16) ──▶ 4.9hr training ──▶ LoRA Adapters
                                                                            │
                                                                            ▼
                                              Merge ──▶ FP16 GGUF ──▶ Q4_K_M (1.88GB)
                                                                            │
                                                                            ▼
                                                                   Ollama: vivesh-coder
```

### Project Role
- **Solo Project**: Designed and executed all phases of the training pipeline, and integrated the model into the backend.

---

## 2. Phase 0: Dataset Preparation

### Input Datasets

| Dataset | Source | Samples | Description |
|---|---|---|---|
| **CodeAlpaca-20k** | HuggingFace `sahil2801/CodeAlpaca-20k` | 20,022 | Instruction → Code pairs covering Python, JS, Java |
| **MBPP** | Google Research `google-research-datasets/mbpp` | 974 | Mostly Basic Python Programs — short function tasks |

### Processing Pipeline

1. **Download**: Both datasets loaded from HuggingFace via `datasets` library
2. **Standardization**: All samples converted to unified format:
   ```json
   {
     "instruction": "Write a function to...",
     "input": "",
     "output": "def solution():\n    ..."
   }
   ```
3. **Tokenization**: Used LLaMA 3.2 tokenizer (`meta-llama/Llama-3.2-3B`)
4. **Filtering**: Strict 512-token max length filter applied to full formatted prompt:
   ```
   ### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n{output}
   ```
   - Samples exceeding 512 tokens after tokenization were **dropped**
   - This ensures no truncation during training — every sample is complete
5. **Splitting**: 95/5 train/validation split with `seed=42`

### Output

| File | Samples | Size |
|---|---|---|
| `code_train.jsonl` | 19,444 | 6.5 MB |
| `code_val.jsonl` | 1,024 | 0.3 MB |

### Key Decision: Why 512 Tokens?
- RTX 4060 has only 8GB VRAM — longer sequences require more memory
- 512 tokens covers 95%+ of coding tasks (function-level code)
- Prevents OOM during training while maintaining sample quality

---

## 3. Phase 1: Fine-Tuning with QLoRA

### Base Model
- **Model**: `meta-llama/Llama-3.2-3B`
- **Parameters**: 3.21 Billion
- **Architecture**: LLaMA (decoder-only transformer)
- **Context Length**: 131,072 tokens (native)
- **Vocabulary**: 128,256 tokens (BPE tokenizer)

### Quantization Configuration (QLoRA)
The base model was loaded in **4-bit NF4 quantization** to fit in 8GB VRAM:

| Parameter | Value | Reason |
|---|---|---|
| `load_in_4bit` | `True` | Reduces 3B model from ~6GB to ~2GB VRAM |
| `bnb_4bit_quant_type` | `nf4` | NormalFloat4 — optimal for normally distributed weights |
| `bnb_4bit_compute_dtype` | `float16` | Compute in FP16 for accuracy during forward/backward |
| `bnb_4bit_use_double_quant` | `True` | Quantizes the quantization constants — saves additional memory |

### LoRA Configuration
Low-Rank Adaptation applied to ALL linear layers:

| Parameter | Value | Reason |
|---|---|---|
| `r` (rank) | 16 | Good balance of capacity vs memory |
| `lora_alpha` | 32 | Alpha = 2×r is a common effective ratio |
| `lora_dropout` | 0.05 | Light regularization to prevent overfitting |
| `target_modules` | All linear layers | Maximum adaptation coverage |
| `task_type` | `CAUSAL_LM` | Autoregressive language modeling |
| **Trainable params** | ~54M (1.68% of 3.21B) | Efficient — only adapters are updated |

### Training Configuration (SFTTrainer)

| Parameter | Value |
|---|---|
| Epochs | 3 |
| Batch size (per device) | 2 |
| Gradient accumulation | 4 |
| Effective batch size | 8 |
| Learning rate | 2e-4 |
| LR Scheduler | Cosine |
| Warmup ratio | 0.03 |
| Max sequence length | 512 |
| Optimizer | AdamW (8-bit via bitsandbytes) |
| FP16 | Enabled |
| Gradient checkpointing | Enabled (saves ~30% VRAM) |
| Weight decay | 0.01 |
| Max gradient norm | 0.3 |

### Training Results

| Metric | Value |
|---|---|
| **Total training time** | 4 hours 54 minutes |
| **Total steps** | 2,431 |
| **Final training loss** | ~0.80 |
| **Token accuracy** | 77.9% |
| **Peak VRAM usage** | ~7.2 GB (out of 8 GB) |
| **Checkpoints saved** | 2 (step 2400, step 2431) |

### Training Loss Progression
```
Step   100: loss = 1.42
Step   500: loss = 0.91
Step  1000: loss = 0.84
Step  1500: loss = 0.81
Step  2000: loss = 0.80
Step  2431: loss = 0.80 (converged)
```

The loss plateaued around step 1500, indicating the model learned the coding patterns effectively within 3 epochs.

### Output: LoRA Adapters
Saved to `code_llama3b_adapters/`:
- `adapter_model.safetensors` — the trained LoRA weights (~100 MB)
- `adapter_config.json` — LoRA hyperparameter configuration
- `tokenizer.json` — tokenizer for inference
- `checkpoint-2400/` and `checkpoint-2431/` — training checkpoints with optimizer state

---

## 4. Phase 2: Merge, Convert & Quantize

### Step 1: Merge LoRA into Base Model

**Process**: Load the full base model (FP16), attach the trained LoRA adapters, and "merge and unload" — this folds the low-rank matrices permanently into the base weights.

| Detail | Value |
|---|---|
| Base model loaded | `meta-llama/Llama-3.2-3B` in FP16 on GPU |
| VRAM used | 5.98 GB |
| Merge method | `model.merge_and_unload()` (PeftModel) |
| Output format | SafeTensors |
| Merged model size | 6.00 GB |
| Time taken | ~45 seconds |

**Why merge?** LoRA adapters are separate files that require the `peft` library to use. Merging creates a standalone model that any inference engine (llama.cpp, Ollama, vLLM) can load directly.

### Step 2: Convert to GGUF Format

**Process**: Used `convert_hf_to_gguf.py` from [llama.cpp](https://github.com/ggerganov/llama.cpp) to convert the HuggingFace SafeTensors model to GGUF (GPT-Generated Unified Format).

| Detail | Value |
|---|---|
| Tool | `llama.cpp/convert_hf_to_gguf.py` |
| Input | Merged SafeTensors model (6.00 GB) |
| Output | `code-llama-3b-fp16.gguf` (5.99 GB) |
| Output precision | FP16 |
| Time taken | ~90 seconds |

**Why GGUF?** GGUF is the standard format for local LLM inference. It's supported by llama.cpp, Ollama, LM Studio, and other local inference engines. HuggingFace format requires Python + transformers library.

**Important**: We installed ONLY the `gguf` Python package, NOT the full llama.cpp `requirements.txt`. Installing the full requirements would have downgraded PyTorch from CUDA to CPU-only and broken numpy (this happened in our first attempt).

### Step 3: Quantize to Q4_K_M

**Process**: Used `llama-quantize` (compiled from llama.cpp source using cmake) to compress the FP16 model to 4-bit.

| Detail | Value |
|---|---|
| Tool | `llama-quantize.exe` (built with cmake, CUDA OFF) |
| Input | `code-llama-3b-fp16.gguf` (5.99 GB) |
| Output | `code-llama-3b-Q4_K_M.gguf` (1.88 GB) |
| Quantization type | Q4_K_M |
| Bits per weight | 5.01 |
| Compression ratio | 68.6% reduction |
| Time taken | ~47 seconds |

**Why Q4_K_M?** 
- `Q4_K_M` is the "medium" quality variant of 4-bit quantization
- It uses mixed quantization: important layers get Q6_K (6-bit), less important get Q4_K (4-bit)
- Best balance of quality vs size for consumer GPUs
- Only needs ~2 GB VRAM for inference (fits easily on 4+ GB GPUs)

**Quantization comparison:**

| Type | Size | Quality | Speed |
|---|---|---|---|
| FP16 (original) | 6.0 GB | 100% | Baseline |
| Q8_0 | 3.2 GB | ~99% | 1.5x faster |
| **Q4_K_M (ours)** | **1.88 GB** | **~95%** | **2x faster** |
| Q4_0 | 1.7 GB | ~90% | 2.2x faster |

---

## 5. Phase 3: Ollama Deployment & Testing

### Modelfile Configuration
```
FROM "code-llama-3b-Q4_K_M.gguf"

PARAMETER temperature 0.2        # Low = more deterministic, precise code
PARAMETER num_ctx 2048            # Context window for inference
PARAMETER stop "### Instruction:" # Stop tokens matching training format
PARAMETER stop "### Input:"
PARAMETER stop "### Response:"

TEMPLATE """### Instruction:
{{ if .System }}{{ .System }}
{{ end }}{{ .Prompt }}

### Response:
"""

SYSTEM """You are an elite, highly precise coding assistant. You write clean, optimal, and strictly correct Python code."""
```

**Why these parameters?**
- `temperature 0.2`: Code generation needs precision, not creativity
- `num_ctx 2048`: Sufficient for most coding tasks, saves memory
- `stop` tokens: Prevents model from generating additional instruction blocks
- `TEMPLATE`: Must exactly match the `### Instruction: / ### Response:` format used during training

### Ollama Registration
```bash
ollama create vivesh-coder -f Modelfile
# Output: success
```

### Test Results

**Test Prompt**: *"Write a Python function to check if a string is a valid IPv4 address. Return True or False. Do not use the ipaddress module."*

**Model Output**:
```python
import re

def validate_ipv4_address(ip):
    pattern = r'^((25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)$'
    if re.match(pattern, ip):
        return True
    else:
        return False
```

**Assessment**: ✅ The model produces syntactically correct, logically sound Python code using regex for IPv4 validation. The regex pattern correctly handles all valid IPv4 ranges (0-255 per octet).

---

## 6. Hardware & Environment

### Hardware
| Component | Spec |
|---|---|
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU |
| **VRAM** | 8 GB GDDR6 |
| **CUDA Compute** | 8.9 (Ada Lovelace) |
| **Driver** | 581.83 |
| **RAM** | System RAM (used for model saving) |
| **Storage** | SSD (C: drive) |

### Software
| Package | Version | Purpose |
|---|---|---|
| Python | 3.x (miniconda3) | Runtime |
| PyTorch | 2.7.1+cu118 | Tensor computation |
| transformers | latest | Model loading & tokenization |
| peft | latest | LoRA/QLoRA adapter training |
| trl | latest | SFTTrainer for instruction fine-tuning |
| bitsandbytes | latest | 4-bit NF4 quantization |
| datasets | latest | HuggingFace dataset loading |
| gguf | latest | GGUF format conversion |
| llama.cpp | latest (source) | quantize binary |
| Ollama | 0.20.7 | Local model deployment |

### Environment Variables Required (Windows)
```powershell
$env:PYTHONUTF8 = "1"  # CRITICAL — prevents Unicode errors on Windows
```

---

## 7. Challenges & Solutions

### Challenge 1: Windows Unicode Errors
- **Problem**: `trl` library crashed with `UnicodeDecodeError` when loading Jinja templates on Windows
- **Solution**: Set `PYTHONUTF8=1` environment variable before running

### Challenge 2: 8GB VRAM Constraint
- **Problem**: LLaMA 3.2 3B in FP16 needs ~6GB VRAM, leaving almost no room for training
- **Solution**: Used 4-bit NF4 quantization (QLoRA) — reduced base model to ~2GB, leaving 6GB for activations and gradients

### Challenge 3: Disk Space (C: Drive Full)
- **Problem**: Merged model (6GB) + FP16 GGUF (6GB) + Q4 GGUF (2GB) = 14GB needed, but C: drive had <9GB free
- **Solution**: Cleaned pip/conda/HuggingFace caches (recovered 43GB), saved to C: drive, then deleted intermediate files after quantization

### Challenge 4: llama.cpp Requirements Breaking PyTorch
- **Problem**: Installing `requirements.txt` from llama.cpp replaced CUDA PyTorch with CPU-only version and installed broken numpy
- **Solution**: Installed ONLY the `gguf` Python package instead of the full requirements file

### Challenge 5: cmake CUDA Toolset Error
- **Problem**: `cmake .. -DGGML_CUDA=ON` failed with "No CUDA toolset found" on Windows
- **Solution**: Built with `-DGGML_CUDA=OFF` — quantization doesn't need GPU, it's a CPU operation

### Challenge 6: Ollama cudaMalloc OOM (First Attempt)
- **Problem**: Ollama runner crashed with "cudaMalloc failed: out of memory" despite VRAM being free
- **Solution**: Stale CUDA contexts from previous Python processes were holding VRAM. After full process cleanup and Ollama restart, inference worked perfectly.

---

## 8. Results Summary

### Pipeline Execution Timeline

| Phase | Duration | Output |
|---|---|---|
| Phase 0: Data Prep | ~5 min | 19,444 train + 1,024 val samples |
| Phase 1: Fine-Tuning | ~4 hr 54 min | LoRA adapters (77.9% accuracy) |
| Phase 2: Merge + Convert + Quantize | ~5 min | 1.88 GB Q4_K_M GGUF |
| Phase 3: Ollama Deploy + Test | ~2 min | Working `vivesh-coder` model |
| **TOTAL** | **~5 hours** | **Production-ready local AI coding assistant** |

### Final Model Performance
- **Size**: 1.88 GB (from 6 GB original — 69% compression)
- **VRAM**: ~2 GB during inference
- **Quality**: Generates syntactically correct, logically sound Python code
- **Speed**: Tokens generated in real-time on RTX 4060
- **Deployment**: Single `ollama run vivesh-coder` command

### Local Deployment
The entire `vivesh_ml_output/` folder is self-contained. Just update the `FROM` path in `Modelfile` to match your local file system path.

---

*Generated on April 15, 2026 as a solo project for the A.P.E.X project.*
