"""
Phase 1 - LLaMA 3.2 3B Fine-Tuning with LoRA on RTX 4060
==========================================================
- Loads LLaMA 3.2 3B in 8-bit quantization
- Applies LoRA adapters (r=16, all linear layers)
- Fine-tunes on Phase 0 data using SFTTrainer
- Saves LoRA adapters to output folder

Requires: Phase 0 output (code_train.jsonl, code_val.jsonl)
Output:   vivesh_ml_output/code_llama3b_adapters/
GPU:      NVIDIA RTX 4060 (8GB VRAM) - verified
"""

import torch
import gc
import os
import sys

# ============================================================
# 0. GPU VERIFICATION (MUST run on RTX 4060)
# ============================================================
print("=" * 60)
print("Phase 1 - LLaMA 3.2 3B Fine-Tuning (LoRA)")
print("=" * 60)

if not torch.cuda.is_available():
    print("[ERROR] No CUDA GPU detected! This script requires a GPU.")
    print("Install PyTorch with CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu121")
    sys.exit(1)

gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"[GPU] {gpu_name}")
print(f"[VRAM] {vram_gb:.1f} GB")
print(f"[CUDA] {torch.version.cuda}")
print(f"[PyTorch] {torch.__version__}")

# Verify it's actually running on GPU
test = torch.randn(100, 100, device="cuda")
_ = torch.matmul(test, test)
del test
torch.cuda.empty_cache()
print("[OK] GPU compute verified - running on CUDA")
print()

# ============================================================
# 1. IMPORTS
# ============================================================
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from huggingface_hub import login

# ============================================================
# 2. CONFIGURATION
# ============================================================
HF_TOKEN = "YOUR_HF_TOKEN"
MODEL_ID = "meta-llama/Llama-3.2-3B"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "vivesh_ml_output", "code_llama3b_adapters")
DATA_DIR = os.path.join(SCRIPT_DIR, "vivesh_ml_output")
TRAIN_FILE = os.path.join(DATA_DIR, "code_train.jsonl")
VAL_FILE = os.path.join(DATA_DIR, "code_val.jsonl")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Check Phase 0 output exists
if not os.path.exists(TRAIN_FILE):
    print(f"[ERROR] Training data not found: {TRAIN_FILE}")
    print("Run run_phase0_data_prep.py first!")
    sys.exit(1)

print(f"[CONFIG] Model: {MODEL_ID}")
print(f"[CONFIG] Output: {OUTPUT_DIR}")
print(f"[CONFIG] Train data: {TRAIN_FILE}")
print(f"[CONFIG] Val data: {VAL_FILE}")
print()

# ============================================================
# 3. HUGGING FACE LOGIN
# ============================================================
print("[LOGIN] Logging in to HuggingFace...")
login(token=HF_TOKEN)
print("[OK] HuggingFace login successful")

# ============================================================
# 4. TOKENIZER PREPARATION
# ============================================================
print("[LOAD] Loading Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
print("[OK] Tokenizer loaded")

# ============================================================
# 5. DATASET LOADING & FORMATTING
# ============================================================
print("[LOAD] Loading Processed Datasets...")
train_dataset = load_dataset("json", data_files=TRAIN_FILE, split="train")
val_dataset = load_dataset("json", data_files=VAL_FILE, split="train")
print(f"  Train: {len(train_dataset)} samples")
print(f"  Val:   {len(val_dataset)} samples")

def formatting_prompts_func(example):
    """Format raw JSON into the exact string the model will see during training."""
    if example.get("input", ""):
        text = f"### Instruction:\n{example['instruction']}\n\n### Input:\n{example['input']}\n\n### Response:\n{example['output']}{tokenizer.eos_token}"
    else:
        text = f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['output']}{tokenizer.eos_token}"
    return {"text": text}

train_dataset = train_dataset.map(formatting_prompts_func, remove_columns=train_dataset.column_names)
val_dataset = val_dataset.map(formatting_prompts_func, remove_columns=val_dataset.column_names)
print("[OK] Datasets formatted")

# ============================================================
# 6. BASE MODEL LOADING (8-bit quantization for 8GB VRAM)
# ============================================================
print("[LOAD] Loading Base Model in 4-bit quantization (NF4)...")
print("  (This will take 2-5 minutes to download ~6GB model)")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.float16,
        token=HF_TOKEN,
    )
except Exception as e:
    print(f"[ERROR] Model loading failed: {e}")
    print("Trying without quantization (float16 only)...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        dtype=torch.float16,
        token=HF_TOKEN,
    )
model.config.use_cache = False
print(f"[OK] Model loaded on {next(model.parameters()).device}")

# Print VRAM usage after model load
allocated = torch.cuda.memory_allocated() / 1024**3
print(f"[VRAM] After model load: {allocated:.2f} GB used")

# ============================================================
# 7. LORA ADAPTER CONFIGURATION
# ============================================================
print("[LORA] Attaching LoRA Adapters...")
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# ============================================================
# 8. TRAINING CONFIGURATION (Optimized for RTX 4060 8GB)
# ============================================================
print("[TRAIN] Setting up training configuration...")
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,       # Small batch for 8GB VRAM
    gradient_accumulation_steps=8,        # Effective batch = 8
    optim="paged_adamw_8bit",             # Memory-efficient optimizer
    logging_steps=50,
    learning_rate=2e-5,
    lr_scheduler_type="cosine",
    save_strategy="steps",
    save_steps=200,
    save_total_limit=2,
    eval_strategy="steps",
    eval_steps=200,
    num_train_epochs=1,
    fp16=False,                           # 8-bit handles precision
    gradient_checkpointing=True,          # Critical for VRAM savings
    max_grad_norm=0.3,
    warmup_ratio=0.03,
    report_to="none",                     # No wandb/tensorboard needed
)

# ============================================================
# 9. EXECUTE TRAINING
# ============================================================
print("[TRAIN] Initializing SFTTrainer...")
trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
    args=training_args,
)

print("[TRAIN] Starting Training... (this will take 1-3 hours on RTX 4060)")
print(f"  Epochs: {training_args.num_train_epochs}")
print(f"  Batch size: {training_args.per_device_train_batch_size} x {training_args.gradient_accumulation_steps} accum = effective {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
print(f"  Learning rate: {training_args.learning_rate}")
print()

trainer.train()

# ============================================================
# 10. SAVE FINAL ADAPTERS
# ============================================================
print(f"\n[SAVE] Saving final LoRA Adapters to {OUTPUT_DIR}...")
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# ============================================================
# 11. CLEANUP
# ============================================================
del model
del trainer
gc.collect()
torch.cuda.empty_cache()

print("\n[DONE] Phase 1 Complete!")
print(f"  LoRA adapters saved to: {OUTPUT_DIR}")
print(f"  Files in output: {os.listdir(OUTPUT_DIR)}")
print("  Share the vivesh_ml_output/ folder with Member 2 (Vivesh).")
