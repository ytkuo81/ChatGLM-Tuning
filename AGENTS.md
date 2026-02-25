# AGENTS.md

## Cursor Cloud specific instructions

### Project overview

ChatGLM-Tuning is a Python ML pipeline for fine-tuning [ChatGLM-6B](https://github.com/THUDM/ChatGLM-6B) using LoRA. It has three main scripts:

- `cover_alpaca2jsonl.py` — converts Alpaca JSON dataset to JSONL format
- `tokenize_dataset_rows.py` — tokenizes JSONL data using the ChatGLM-6B tokenizer (downloads model from HuggingFace Hub)
- `finetune.py` — fine-tunes ChatGLM-6B with LoRA (requires NVIDIA GPU with ≥16GB VRAM)

See `README.md` for full usage instructions.

### Environment notes

- **Virtual environment**: The project uses a Python venv at `/workspace/venv`. Always activate it before running scripts: `source /workspace/venv/bin/activate`.
- **No GPU**: The Cloud VM has no NVIDIA GPU. The `bitsandbytes` warning about "compiled without GPU support" is expected and harmless. Scripts that require GPU (`finetune.py`, `tokenize_dataset_rows.py` with model loading, `infer.ipynb`) cannot fully execute in this environment.
- **CPU-testable scripts**: `cover_alpaca2jsonl.py` runs fully on CPU. Import verification of all modules works on CPU.
- **Dependency version constraints**:
  - `transformers==4.27.1` requires `tokenizers<0.14`, but only `tokenizers>=0.15` has prebuilt wheels for Python 3.12. The tokenizers version check in the installed transformers package has been patched (removed from `dependency_versions_check.py`). If you reinstall transformers, you must re-apply this patch.
  - `protobuf` must be `<4` (3.20.x) for `icetk` compatibility.
  - `numpy` must be `<2` for `pyarrow 14.x` compatibility.
  - `pyarrow` must be `<15` for `datasets 2.10.1` compatibility.
  - `torch` and `torchvision` are installed from the CPU-only index (`https://download.pytorch.org/whl/cpu`).
  - `setuptools` must be `<71` to provide `pkg_resources` for `accelerate 0.17.1`.

### Running scripts

```bash
source /workspace/venv/bin/activate

# Data preprocessing (CPU, no model needed)
python cover_alpaca2jsonl.py --data_path data/alpaca_data.json --save_path data/alpaca_data.jsonl

# Tokenization (requires downloading ChatGLM-6B model ~12GB)
python tokenize_dataset_rows.py --jsonl_path data/alpaca_data.jsonl --save_path data/alpaca --max_seq_length 200 --skip_overlength

# Fine-tuning (requires NVIDIA GPU)
python finetune.py --dataset_path data/alpaca --lora_rank 8 --per_device_train_batch_size 6 --output_dir output
```

### No lint/test framework

This project has no linter configuration, test framework, or CI/CD pipeline. Validation is done by running the scripts directly.
