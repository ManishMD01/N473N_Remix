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
SCRIPT_ARGS=("$@")
if [[ "${1:-}" == "--gpu" ]]; then
    FORCE_GPU=1
fi
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

###############################################################################
# Helpers
###############################################################################
log() { echo "[setup] $*"; }
die() { echo "[setup] ERROR: $*" >&2; exit 1; }

have_cmd() { command -v "$1" >/dev/null 2>&1; }

###############################################################################
# 1. User-local environment or system packages
###############################################################################
VENV_DIR="$(pwd)/.venv"
MICROMAMBA=""
if have_cmd micromamba; then
    MICROMAMBA="$(command -v micromamba)"
elif [[ -x "$HOME/.local/bin/micromamba" ]]; then
    MICROMAMBA="$HOME/.local/bin/micromamba"
fi

if [[ "${REMIX_MICROMAMBA_ENV:-0}" != "1" && -n "$MICROMAMBA" ]]; then
    if [[ ! -f "$VENV_DIR/conda-meta/history" ]]; then
        if [[ -e "$VENV_DIR" ]]; then
            die "$VENV_DIR exists but is not a micromamba environment; move it aside and rerun."
        fi
        log "Creating user-local environment at $VENV_DIR..."
        "$MICROMAMBA" create -y -p "$VENV_DIR" -c conda-forge \
            python=3.11 pip ffmpeg pkg-config cmake ninja c-compiler cxx-compiler
    fi
    log "Continuing setup inside the micromamba environment..."
    export MICROMAMBA
    exec "$MICROMAMBA" run -p "$VENV_DIR" env REMIX_MICROMAMBA_ENV=1 \
        bash "$SCRIPT_PATH" "${SCRIPT_ARGS[@]}"
elif [[ "${REMIX_MICROMAMBA_ENV:-0}" == "1" ]]; then
    log "Using user-local micromamba environment."
else
    log "Detecting OS package manager..."
    if have_cmd apt-get; then
        PM="apt-get"
    elif have_cmd dnf; then
        PM="dnf"
    elif have_cmd yum; then
        PM="yum"
    elif have_cmd brew; then
        PM="brew"
    else
        die "No supported package manager found and micromamba is unavailable. Install FFmpeg dev libs manually."
    fi

    SUDO=()
    if [[ "$PM" != "brew" && "$EUID" -ne 0 ]]; then
        if have_cmd sudo; then
            SUDO=(sudo)
        else
            log "WARNING: Cannot install system packages without root or sudo; skipping this step."
            log "Install FFmpeg, its development libraries, and build tools through your OS administrator if needed."
            PM="skip"
        fi
    fi

    if [[ "$PM" != "skip" ]]; then
        log "Installing system dependencies via ${PM}..."
    fi
    if [[ "$PM" == "apt-get" ]]; then
        "${SUDO[@]}" apt-get update -y
        "${SUDO[@]}" apt-get install -y \
            ffmpeg \
            libavcodec-dev libavformat-dev libavutil-dev \
            libswscale-dev libswresample-dev libavfilter-dev libavdevice-dev \
            build-essential python3-dev python3-pip python3-venv git curl wget
    elif [[ "$PM" == "dnf" || "$PM" == "yum" ]]; then
        "${SUDO[@]}" "$PM" install -y ffmpeg ffmpeg-devel gcc gcc-c++ python3-devel python3-pip git curl wget
    elif [[ "$PM" == "brew" ]]; then
        brew install ffmpeg python@3.12 git curl wget
    fi
fi

###############################################################################
# 2. Python virtual environment
###############################################################################
if [[ "${REMIX_MICROMAMBA_ENV:-0}" != "1" ]]; then
    PYTHON_BIN=""
    if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
        if "$VIRTUAL_ENV/bin/python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
            PYTHON_BIN="$VIRTUAL_ENV/bin/python"
            VENV_DIR="$VIRTUAL_ENV"
            log "Using active Python $("$PYTHON_BIN" --version 2>&1) at $VENV_DIR."
        else
            log "Active environment uses Python $("$VIRTUAL_ENV/bin/python" --version 2>&1); Python 3.10+ is required."
        fi
    fi

    if [[ -z "$PYTHON_BIN" ]]; then
        for candidate in python3.12 python3.11 python3.10 python3; do
            if have_cmd "$candidate" && "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
                PYTHON_BIN="$(command -v "$candidate")"
                break
            fi
        done
        [[ -n "$PYTHON_BIN" ]] || die "Python 3.10 or newer is required. Install Python 3.10+ or use the micromamba setup path."

        if [[ -e "$VENV_DIR" ]]; then
            if [[ ! -x "$VENV_DIR/bin/python" ]] || ! "$VENV_DIR/bin/python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
                die "$VENV_DIR exists but does not use Python 3.10+; move it aside and rerun."
            fi
        else
            log "Creating Python 3.10+ virtual environment at $VENV_DIR..."
            "$PYTHON_BIN" -m venv "$VENV_DIR"
        fi
        # shellcheck disable=SC1091
        source "$VENV_DIR/bin/activate"
    fi
    python3 -m pip install --upgrade pip setuptools wheel
else
    log "Using Python $(python3 --version) from $VENV_DIR."
fi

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
# 5. Fix known build incompatibilities (AudioCraft 1.3.0 is the latest PyPI
#    release; numpy 2.x breaks spacy Cython builds under pip build isolation).
###############################################################################
log "Pinning Cython>=3.0.0 and pre-building audiocraft deps..."
pip install --upgrade "cython>=3.0.0"

# Install audiocraft --no-deps first so its hard-dep chain (av, spacy, etc.)
# can be resolved individually against the already-installed numpy.
log "Installing audiocraft 1.3.0 (no-deps) and its runtime dependencies..."
pip install --no-deps "audiocraft==1.3.0"
pip install av demucs einops encodec julius num2words flashy hydra-core hydra-colorlog spacy sentencepiece torchmetrics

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

EOF

if [[ "${REMIX_MICROMAMBA_ENV:-0}" == "1" ]]; then
    cat <<'EOF'
    eval "$("$HOME/.local/bin/micromamba" shell hook -s bash)"
    micromamba activate "$(pwd)/.venv"
EOF
else
    printf '    source "%s/bin/activate"\n' "$VENV_DIR"
fi

cat <<'EOF'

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

if declare -F deactivate >/dev/null; then
    deactivate
fi
log "Done."
