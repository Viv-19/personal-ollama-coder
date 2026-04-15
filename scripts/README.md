# 📜 Scripts

Python scripts for the complete fine-tuning pipeline. Run in order.

| Script | Phase | Description |
|---|---|---|
| `check_gpu.py` | Pre-check | Verifies CUDA GPU availability and VRAM |
| `run_phase0_data_prep.py` | Phase 0 | Downloads CodeAlpaca-20k + MBPP, filters to ≤512 tokens, outputs JSONL |
| `run_phase1_finetune.py` | Phase 1 | QLoRA fine-tuning of LLaMA 3.2 3B (4-bit NF4, LoRA r=16) |
| `run_phase2_final.py` | Phase 2 | Merges LoRA → base, converts to GGUF, quantizes to Q4_K_M |

## Usage

```bash
# Set required env var (Windows)
set PYTHONUTF8=1

# Step 0: Verify GPU
python scripts/check_gpu.py

# Step 1: Prepare dataset
python scripts/run_phase0_data_prep.py

# Step 2: Fine-tune (takes ~5 hours on RTX 4060)
python scripts/run_phase1_finetune.py

# Step 3: Merge + Convert + Quantize
python scripts/run_phase2_final.py
```

> **Note**: You need a HuggingFace token with LLaMA access. Update the token in the scripts before running.
