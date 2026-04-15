# 🧠 Model

Contains the production-ready quantized GGUF model file.

| File | Size | Format | Quantization |
|---|---|---|---|
| `code-llama-3b-Q4_K_M.gguf` | 1.88 GB | GGUF | Q4_K_M (5.01 bpw) |

## Deployment

```bash
# Using Ollama
ollama create vivesh-coder -f config/Modelfile
ollama run vivesh-coder
```

> **Note**: The `.gguf` file is excluded from git via `.gitignore` due to its size. Use [Git LFS](https://git-lfs.github.com/) or share it separately.
