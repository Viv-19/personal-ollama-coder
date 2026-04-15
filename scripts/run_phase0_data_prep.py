"""
Phase 0 - Dataset Preparation for LLaMA 3.2 3B Fine-Tuning
===========================================================
- Downloads CodeAlpaca-20k + MBPP datasets from HuggingFace
- Standardizes into instruction/input/output format
- Filters by token length (<=512 tokens using LLaMA tokenizer)
- Outputs code_train.jsonl and code_val.jsonl

Output: vivesh_ml_output/code_train.jsonl, vivesh_ml_output/code_val.jsonl
"""

import json
import os
import random
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer
from huggingface_hub import login

# ============================================================
# 0. CONFIGURATION
# ============================================================
MODEL_ID = "meta-llama/Llama-3.2-3B"
MAX_TOKENS = 512
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vivesh_ml_output")
OUTPUT_TRAIN = os.path.join(OUTPUT_DIR, "code_train.jsonl")
OUTPUT_VAL = os.path.join(OUTPUT_DIR, "code_val.jsonl")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 1. HUGGING FACE LOGIN
# ============================================================
HF_TOKEN = "YOUR_HF_TOKEN"
print("[LOGIN] Logging in to HuggingFace...")
login(token=HF_TOKEN)
print("[OK] HuggingFace login successful")

# ============================================================
# 2. LOAD TOKENIZER
# ============================================================
print("[LOAD] Loading LLaMA Tokenizer for strict length filtering...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
print(f"[OK] Tokenizer loaded: {MODEL_ID}")

# Prompt template (Must match Phase 1 exactly)
def format_prompt(instruction, input_text, response):
    if input_text:
        return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{response}"
    return f"### Instruction:\n{instruction}\n\n### Response:\n{response}"

# ============================================================
# 3. LOAD DATASETS
# ============================================================
print("[LOAD] Loading datasets...")
# Code Alpaca: Great for general "how-to" and varied languages
alpaca_ds = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
print(f"  CodeAlpaca: {len(alpaca_ds)} samples")

# MBPP (Mostly Basic Python Problems): Great for strict logic and python functions
mbpp_ds = load_dataset("mbpp", split="train+validation")
print(f"  MBPP: {len(mbpp_ds)} samples")

# ============================================================
# 4. STANDARDIZE SCHEMAS
# ============================================================
print("[PROCESS] Standardizing schemas...")
standardized_data = []

# Process Code Alpaca
for row in alpaca_ds:
    standardized_data.append({
        "instruction": row["instruction"].strip(),
        "input": row["input"].strip() if row["input"] else "",
        "output": row["output"].strip(),
        "source": "code_alpaca"
    })

# Process MBPP
for row in mbpp_ds:
    standardized_data.append({
        "instruction": f"Write a Python function to solve the following problem: {row['text']}",
        "input": "",
        "output": row["code"].strip(),
        "source": "mbpp"
    })

df = pd.DataFrame(standardized_data)
print(f"  Total raw samples: {len(df)}")

# ============================================================
# 5. DEDUPLICATION
# ============================================================
df = df.drop_duplicates(subset=['instruction', 'input'])
print(f"  Samples after deduplication: {len(df)}")

# ============================================================
# 6. STRICT TOKEN FILTERING
# ============================================================
print(f"[FILTER] Applying strict {MAX_TOKENS}-token filter...")
valid_samples = []

for idx, (_, row) in enumerate(df.iterrows()):
    full_prompt = format_prompt(row['instruction'], row['input'], row['output'])
    tokens = tokenizer(full_prompt, return_tensors="pt")["input_ids"]
    token_count = tokens.shape[1]

    if token_count <= MAX_TOKENS:
        valid_samples.append({
            "instruction": row["instruction"],
            "input": row["input"],
            "output": row["output"]
        })
    
    if (idx + 1) % 2000 == 0:
        print(f"  Processed {idx+1}/{len(df)} samples, {len(valid_samples)} valid so far...")

print(f"  Samples fitting under {MAX_TOKENS} tokens: {len(valid_samples)}")

# ============================================================
# 7. TRAIN / VALIDATION SPLIT (95% / 5%)
# ============================================================
random.seed(42)
random.shuffle(valid_samples)

split_idx = int(len(valid_samples) * 0.95)
train_data = valid_samples[:split_idx]
val_data = valid_samples[split_idx:]

# ============================================================
# 8. EXPORT TO JSONL
# ============================================================
def save_jsonl(data, filename):
    with open(filename, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

save_jsonl(train_data, OUTPUT_TRAIN)
save_jsonl(val_data, OUTPUT_VAL)

print(f"\n[DONE] Phase 0 Complete!")
print(f"  Training set:   {len(train_data)} samples -> {OUTPUT_TRAIN}")
print(f"  Validation set: {len(val_data)} samples -> {OUTPUT_VAL}")
print(f"  Output folder:  {OUTPUT_DIR}")
