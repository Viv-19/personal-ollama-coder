<p align="center">
  <h1 align="center">🧠 vivesh-coder</h1>
  <p align="center">
    <strong>Fine-tuned LLaMA 3.2 3B for Python Code Generation</strong>
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/Base_Model-LLaMA_3.2_3B-blue?style=for-the-badge&logo=meta" alt="LLaMA"/>
    <img src="https://img.shields.io/badge/Method-QLoRA_(4--bit_NF4)-green?style=for-the-badge" alt="QLoRA"/>
    <img src="https://img.shields.io/badge/Format-GGUF_Q4__K__M-orange?style=for-the-badge" alt="GGUF"/>
    <img src="https://img.shields.io/badge/Size-1.88_GB-red?style=for-the-badge" alt="Size"/>
    <img src="https://img.shields.io/badge/Deploy-Ollama-purple?style=for-the-badge&logo=ollama" alt="Ollama"/>
  </p>
  <p align="center">
    A locally deployable, quantized coding assistant trained on 19,444 instruction-response pairs.<br/>
    This project is for making your own ollama model which runs on your own system, is better at coding, and is small.<br/>
    Runs on any NVIDIA GPU with 4+ GB VRAM via <a href="https://ollama.com">Ollama</a>.
  </p>
</p>

---

## ✨ Highlights

- 🔥 **3.21B parameters** fine-tuned with QLoRA (only 1.68% trainable)
- 📦 **1.88 GB** quantized model (69% compression from 6 GB FP16)
- ⚡ **Real-time inference** on consumer GPUs (RTX 4060 tested)
- 🎯 **77.9% token accuracy** on code generation tasks
- 🛠️ **One-command deployment** via Ollama
- 📂 **Fully reproducible** — all scripts, data, and notebooks included

---

## 🚀 Quick Start

### Prerequisites

| Requirement | Minimum |
|---|---|
| [Ollama](https://ollama.com/download) | v0.20+ |
| GPU VRAM | 4 GB (NVIDIA recommended) |
| Disk Space | 3 GB |

### Deploy in 3 Steps

```bash
# 1. Clone this repo
git clone <repo-url> && cd vivesh_ml_output

# 2. Edit config/Modelfile — update the FROM path to your local GGUF location
#    e.g., FROM "/home/user/vivesh_ml_output/model/code-llama-3b-Q4_K_M.gguf"

# 3. Create and run
ollama create vivesh-coder -f config/Modelfile
ollama run vivesh-coder
```

You'll see a `>>>` prompt. Start coding:
```
>>> Write a Python function to merge two sorted linked lists
```

Type `/bye` to exit.

---

## 📊 Model Card

<table>
<tr><td><strong>Property</strong></td><td><strong>Value</strong></td></tr>
<tr><td>Base Model</td><td><code>meta-llama/Llama-3.2-3B</code></td></tr>
<tr><td>Parameters</td><td>3.21 Billion</td></tr>
<tr><td>Architecture</td><td>LLaMA (Decoder-only Transformer)</td></tr>
<tr><td>Fine-Tuning</td><td>QLoRA — 4-bit NF4 + LoRA (r=16, α=32)</td></tr>
<tr><td>Trainable Parameters</td><td>~54M (1.68% of total)</td></tr>
<tr><td>Training Data</td><td>CodeAlpaca-20k + MBPP (19,444 filtered samples)</td></tr>
<tr><td>Training Duration</td><td>4h 54m on NVIDIA RTX 4060 (8 GB)</td></tr>
<tr><td>Final Loss</td><td>0.80</td></tr>
<tr><td>Token Accuracy</td><td>77.9%</td></tr>
<tr><td>Quantization</td><td>Q4_K_M (5.01 bits-per-weight)</td></tr>
<tr><td>Final Model Size</td><td>1.88 GB</td></tr>
<tr><td>Context Window</td><td>2,048 tokens (configurable up to 131K)</td></tr>
</table>

---

## 🗂️ Project Structure

```
vivesh_ml_output/
│
├── 📖 README.md                       # This file
├── 📄 DOCUMENTATION.md                # Full technical report (15+ pages)
├── 📋 requirements.txt                # Python dependencies
├── 🚫 .gitignore                      # Git exclusions
│
├── 📜 scripts/                        # Pipeline source code
│   ├── README.md                      # Script documentation
│   ├── check_gpu.py                   # GPU/CUDA verification
│   ├── run_phase0_data_prep.py        # Dataset download & filtering
│   ├── run_phase1_finetune.py         # QLoRA fine-tuning
│   └── run_phase2_final.py            # Merge → GGUF → Quantize
│
├── 📓 notebooks/                      # Original Jupyter notebooks
│   ├── README.md
│   ├── phase0_dataset_prep.ipynb      # Data prep (Colab reference)
│   └── phase1_finetuning.ipynb        # Training (Colab reference)
│
├── 📊 data/                           # Training & validation data
│   ├── README.md
│   ├── code_train.jsonl               # 19,444 training samples
│   └── code_val.jsonl                 # 1,024 validation samples
│
├── 🧠 model/                          # Production model
│   ├── README.md
│   └── code-llama-3b-Q4_K_M.gguf     # Quantized GGUF (1.88 GB)
│
├── 🔌 adapters/                       # Trained LoRA weights
│   ├── README.md
│   ├── adapter_config.json            # LoRA config (r=16, α=32)
│   ├── adapter_model.safetensors      # LoRA weights
│   ├── tokenizer.json                 # LLaMA tokenizer
│   ├── tokenizer_config.json
│   ├── checkpoint-2400/               # Training checkpoint
│   └── checkpoint-2431/               # Final checkpoint
│
└── ⚙️ config/                         # Deployment configuration
    └── Modelfile                      # Ollama model definition
```

---

## 🧪 Example Output

**Prompt:**
> Write a Python function to check if a string is a valid IPv4 address. Return True or False. Do not use the ipaddress module.

**Model Response:**
```python
import re

def validate_ipv4_address(ip):
    pattern = r'^((25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)$'
    if re.match(pattern, ip):
        return True
    else:
        return False
```

---

## 🔧 Reproducing the Pipeline

### Environment Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: .\venv\Scripts\Activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Windows only — required for Unicode handling
set PYTHONUTF8=1
```

### Run the Pipeline

```bash
# Phase 0: Prepare training data
python scripts/run_phase0_data_prep.py

# Phase 1: Fine-tune (requires HuggingFace token with LLaMA access)
python scripts/run_phase1_finetune.py

# Phase 2: Merge adapters → GGUF → Quantize
python scripts/run_phase2_final.py

# Phase 3: Deploy to Ollama
ollama create vivesh-coder -f config/Modelfile
ollama run vivesh-coder
```

> **⏱️ Total pipeline time:** ~5 hours on a single NVIDIA RTX 4060 (8GB)

---

## 🔧 Training Pipeline

```mermaid
flowchart LR
    A["📊 CodeAlpaca-20k\n+ MBPP"] -->|Filter ≤512 tokens| B["19,444\nsamples"]
    B -->|"QLoRA 4-bit NF4\nLoRA r=16"| C["Fine-tune\nLLaMA 3.2 3B"]
    C -->|"4h 54m\nRTX 4060"| D["LoRA\nAdapters"]
    D -->|merge_and_unload| E["FP16 Model\n6.0 GB"]
    E -->|convert_hf_to_gguf| F["FP16 GGUF\n5.99 GB"]
    F -->|"llama-quantize\nQ4_K_M"| G["✅ Q4_K_M\n1.88 GB"]
    G -->|ollama create| H["🚀 vivesh-coder"]
```

### Phase Summary

| Phase | Script | Duration | Input → Output |
|---|---|---|---|
| **0** Data Prep | `run_phase0_data_prep.py` | ~5 min | Raw datasets → 19,444 filtered JSONL |
| **1** Fine-Tuning | `run_phase1_finetune.py` | ~4h 54m | Base LLaMA + Data → LoRA Adapters |
| **2** Post-Processing | `run_phase2_final.py` | ~5 min | Adapters → 1.88 GB GGUF |
| **3** Deployment | `config/Modelfile` | ~2 min | GGUF → Ollama `vivesh-coder` |

---

## ⚙️ API Usage

Once deployed, query via Ollama's REST API:

```bash
curl http://localhost:11434/api/generate -d '{
  "model": "vivesh-coder",
  "prompt": "Write a Python function to find the longest common subsequence",
  "stream": false
}'
```

**Python client:**
```python
import requests

response = requests.post("http://localhost:11434/api/generate", json={
    "model": "vivesh-coder",
    "prompt": "Write a Python class for a thread-safe queue",
    "stream": False
})
print(response.json()["response"])
```

---

## 📋 Prompt Template

The model was trained on this exact format. **Use this structure for best results** when calling via API:

```
### Instruction:
{your question here}

### Response:
{model generates here}
```

> The `config/Modelfile` already configures this template for Ollama automatically.

---

## 🖥️ Hardware Requirements

| Component | Training | Inference Only |
|---|---|---|
| **GPU VRAM** | 8 GB minimum | 4 GB minimum |
| **GPU Tested** | RTX 4060 Laptop (8 GB) | RTX 4060 Laptop |
| **RAM** | 16 GB recommended | 8 GB |
| **Disk** | 20 GB (pipeline) | 3 GB (model only) |

---

## ⚠️ Known Limitations

- Trained primarily on **Python** — output quality for other languages is lower
- **512-token** training context — very long multi-file tasks may be truncated
- Small 3B model — complex algorithmic reasoning is weaker than larger models
- No RLHF alignment — purely supervised fine-tuning

---

## 📄 License

This model is based on Meta's LLaMA 3.2 and is subject to the [Meta LLaMA Community License Agreement](https://ai.meta.com/llama/license/).

---

## 👥 Author

**Solo Project**: Designed and executed all phases of the training pipeline, and integrated the model into the backend on a local system.

<p align="center">
  <br/>
  <strong>Part of the A.P.E.X Project</strong><br/>
  <em>Autonomous Predictive Express-route Exchange</em><br/><br/>
  <img src="https://img.shields.io/badge/Google_Solution_Challenge-2026-4285F4?style=flat-square&logo=google" alt="Solution Challenge"/>
</p>
