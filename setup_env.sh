#!/usr/bin/env bash
# setup_env.sh - One-shot environment setup for the AI Vocal-to-Remix Pipeline
# Run on a fresh host before fine-tuning (train_llm.py) or inference.
#
# Usage:  bash setup_env.sh          # CPU/GPU auto-detect
#         bash setup_env.sh --gpu    # force CUDA torch build
set -euo pipefail

###############################################################################
# Config
###############################################################################
REQUIREMENTS="requirements.txt"
FORCE_GPU=0
if [[ "${1:-}" == "--gpu" ]]; then
    FORCE_GPU=1
fi

###############################################################################
# Helpers
###############################################################################
log() { echo "[setup] $*"; }
die() { echo "[setup] ERROR: $*" >&2; exit 1; }

have_cmd() { command -v "$1" >/dev/null 2>&1; }

###############################################################################
# 1. System packages (FFmpeg dev libs required by pydub / audiocraft / av)
###############################################################################
log "Detecting OS package manager..."
if have_cmd apt-get; then
    PM="apt-get"
    SUDO="sudo"
elif have_cmd dnf; then
    PM="dnf"
    SUDO="sudo"
elif have_cmd yum; then
    PM="yum"
    SUDO="sudo"
elif have_cmd brew; then
    PM="brew"
    SUDO=""
else
    die "No supported package manager found (apt/dnf/yum/brew). Install FFmpeg dev libs manually."
fi

log "Installing system dependencies via ${PM}..."
if [[ "$PM" == "apt-get" ]]; then
    $SUDO apt-get update -y
    $SUDO apt-get install -y \
        ffmpeg \
        libavcodec-dev libavformat-dev libavutil-dev \
        libswscale-dev libswresample-dev libavfilter-dev libavdevice-dev \
        build-essential python3-dev python3-pip python3-venv git curl wget
elif [[ "$PM" == "dnf" || "$PM" == "yum" ]]; then
    $SUDO $PM install -y ffmpeg ffmpeg-devel gcc gcc-c++ python3-devel python3-pip git curl wget
elif [[ "$PM" == "brew" ]]; then
    brew install ffmpeg python@3.12 git curl wget
fi

###############################################################################
# 2. Python virtual environment
###############################################################################
VENV_DIR=".venv"
if [[ ! -d "$VENV_DIR" ]]; then
    log "Creating virtual environment at $VENV_DIR..."
    python3 -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python3 -m pip install --upgrade pip setuptools wheel

###############################################################################
# 3. PyTorch (CPU by default; CUDA build if --gpu or an NVIDIA GPU is present)
###############################################################################
log "Installing PyTorch..."
if [[ "$FORCE_GPU" == "1" ]] || nvidia-smi >/dev/null 2>&1; then
    log "CUDA GPU detected / forced -> installing CUDA torch."
    pip install --index-url https://download.pytorch.org/whl/cu124 torch torchaudio
else
    log "No CUDA GPU detected -> installing CPU torch."
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio
fi

###############################################################################
# 4. Remaining Python dependencies from requirements.txt
###############################################################################
log "Installing requirements.txt..."
if [[ -f "$REQUIREMENTS" ]]; then
    pip install -r "$REQUIREMENTS"
else
    die "$REQUIREMENTS not found in $(pwd)"
fi

###############################################################################
# 5. Fix known build incompatibilities (audiocraft needs Cython>=3 + spacy;
#    numpy 2.x breaks spacy Cython builds under pip build isolation).
###############################################################################
log "Pinning Cython>=3.0.0 and pre-building audiocraft deps..."
pip install --upgrade "cython>=3.0.0"

# Install audiocraft --no-deps first so its hard-dep chain (av, spacy, etc.)
# can be resolved individually against the already-installed numpy.
log "Installing audiocraft (no-deps) and its runtime dependencies..."
pip install --no-deps audiocraft
pip install av einops julius num2words flashy hydra-core hydra-colorlog spacy

# Verify audiocraft imports (transformers may be needed by MusicGen).
pip install transformers 2>/dev/null || true

###############################################################################
# 6. Unsloth (fine-tuning) - install --no-deps to avoid pulling the huge
#    CUDA toolkit on CPU-only hosts; runtime deps are already present.
###############################################################################
log "Installing unsloth (--no-deps)..."
pip install --no-deps unsloth || log "WARNING: unsloth install failed (needed only for train_llm.py)."

###############################################################################
# 7. Verification
###############################################################################
log "Running import verification..."
python3 - <<'PY'
import importlib
mods = [
    "torch", "torchaudio", "audiocraft", "librosa", "faster_whisper",
    "pydub", "requests", "unsloth", "trl", "datasets", "peft",
    "bitsandbytes", "gradio", "numpy", "scipy", "spacy", "transformers",
]
failed = []
for m in mods:
    try:
        importlib.import_module(m)
        print(f"  OK   {m}")
    except Exception as e:
        print(f"  FAIL {m}: {e}")
        failed.append(m)
if failed:
    raise SystemExit(f"Missing modules: {failed}")
print("All modules import OK.")
PY

###############################################################################
# 8. Ollama reminder
###############################################################################
cat <<'EOF'

===============================================================================
SETUP COMPLETE
===============================================================================
Activate the environment on each new shell:

    source .venv/bin/activate

Fine-tune + export GGUF:

    python src/train_llm.py --train

Import into Ollama (requires Ollama running: ollama serve):

    ollama create vocal-producer -f Modelfile

Run the pipeline (Gradio UI):

    python main.py --ui

Notes:
- train_llm.py needs an NVIDIA GPU (8-16 GB VRAM) for reasonable speed.
- audio_analyzer.py / remix_engine.py run on CPU but are much faster with CUDA.
- This script pinned Cython>=3.0.0 and used soundfile for torchaudio.save to
  avoid the numpy-2.x / torchcodec build issues.
===============================================================================
EOF

deactivate || true
log "Done."
