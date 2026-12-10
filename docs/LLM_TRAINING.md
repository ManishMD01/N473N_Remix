# LLM Training & Fine-Tuning Guide

This document describes how to set up the environment, train/fine-tune the
producer LLM (Qwen2.5-7B-Instruct, 4-bit via Unsloth), and import it into Ollama.

## 1. Prerequisites

- NVIDIA GPU with 8-16 GB VRAM (recommended; CPU works but is very slow)
- Python 3.10+
- Ollama installed and running (`ollama serve`) for inference import
- llama.cpp (optional, for GGUF conversion) at one of:
  `/opt/llama.cpp`, `/usr/local/llama.cpp`, `~/llama.cpp`, `./llama.cpp`

## 2. Environment Setup

```bash
bash setup_env.sh          # CPU/GPU auto-detect
# or force CUDA build:
bash setup_env.sh --gpu
```

Activate the venv afterward:

```bash
source .venv/bin/activate
```

## 3. Generate the Synthetic Dataset (optional)

The training script auto-generates the dataset if missing, but you can regenerate it:

```bash
python src/train_llm.py --dataset-only
# writes data/producer_dataset.json (20 examples: 10 styles x 2)
```

Each record maps `instruction/input/output` where input is
`BPM, Key, Lyrics, Style` and output is a comma-separated MusicGen prompt.

## 4. Fine-Tune the Model

```bash
python src/train_llm.py --train
```

What it does:
- Loads `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` in 4-bit
- Applies LoRA adapters (r=16, alpha=16, dropout 0.05) on attention + MLP projections
- Trains with SFTTrainer for 60 steps (batch 2 x grad accum 4, lr 2e-4, linear schedule)
- Saves LoRA adapters to `models/vocal-producer-lora/`
- Merges adapters into 16-bit weights and converts to GGUF `q4_k_m`
  at `models/vocal-producer-q4_k_m.gguf`

Custom paths:

```bash
python src/train_llm.py --train \
  --dataset data/producer_dataset.json \
  --output models/vocal-producer-lora \
  --gguf models/vocal-producer-q4_k_m.gguf
```

## 5. Import into Ollama

Ensure Ollama is running, then from the repo root:

```bash
ollama create vocal-producer -f config/Modelfile
```

The Modelfile points at `../models/vocal-producer-q4_k_m.gguf` and sets
system prompt, template, temperature 0.7, top_p 0.9, num_predict 120.

Verify:

```bash
ollama run vocal-producer "BPM: 128, Key: A minor, Lyrics: neon lights, Style: Dark Cyberpunk Synthwave"
```

## 6. Use in the Pipeline

```bash
python src/main.py --ui
```

The pipeline's producer LLM (`src/producer_llm.py`) calls the Ollama model
`vocal-producer` to convert vocal analysis into MusicGen prompts.

## 7. Fine-Tuning Tips / Customization

- To change the base model, edit `MODEL_NAME` in `src/train_llm.py`.
- To add styles or training examples, extend `STYLES`, `BPM_KEYS`, and
  `instrument_map` in `generate_synthetic_dataset`.
- Increase `MAX_SEQ_LENGTH` (default 512) if prompts grow longer.
- Adjust `LORA_R` / `LORA_ALPHA` and `max_steps` / `learning_rate` for
  quality vs. speed tradeoffs.
- Re-run `--train` after any data or hyperparameter change; adapters are
  overwritten in the output directory.

## 8. Troubleshooting

- CUDA not detected: run `nvidia-smi`; use `--gpu` flag or install CUDA torch.
- `unsloth` import fails: `pip install --no-deps unsloth`.
- GGUF conversion skipped: install llama.cpp and run the printed convert command
  manually on the merged directory.
- Ollama import fails: confirm `models/vocal-producer-q4_k_m.gguf` exists and
  Ollama is running.
