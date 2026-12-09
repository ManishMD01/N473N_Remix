"""producer_llm.py - Query the local Ollama producer model for a MusicGen prompt.

Sends a POST request to http://localhost:11434/api/generate using the fine-tuned
model (default: vocal-producer) and returns the cleaned comma-separated prompt.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("producer_llm")

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "vocal-producer")


def is_ollama_running(timeout: float = 3.0) -> bool:
    """Return True if the Ollama REST API is reachable."""
    try:
        requests.get(f"{OLLAMA_HOST}/api/tags", timeout=timeout)
        return True
    except requests.RequestException:
        return False


def list_models() -> list[str]:
    """Return the list of model names available in Ollama."""
    try:
        resp = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5.0)
        resp.raise_for_status()
        data = resp.json()
        return [m.get("name", "") for m in data.get("models", [])]
    except requests.RequestException as exc:
        logger.error("Could not list Ollama models: %s", exc)
        return []


def ensure_model_available(model: str = MODEL_NAME) -> bool:
    """Check whether the producer model exists in Ollama."""
    models = list_models()
    available = any(m == model or m.startswith(model + ":") for m in models)
    if not available:
        logger.error(
            "Model '%s' not found in Ollama. Available: %s. "
            "Import it with: ollama create %s -f Modelfile",
            model,
            models,
            model,
        )
    return available


def generate_prompt(
    bpm: float,
    key: str,
    lyrics: str,
    user_style: str,
    model: str = MODEL_NAME,
    host: str = OLLAMA_HOST,
    temperature: float = 0.7,
    max_tokens: int = 120,
) -> str:
    """Ask the local producer LLM for a MusicGen instrumental prompt."""
    if not is_ollama_running():
        raise RuntimeError(
            f"Ollama is not running at {host}. Start it with: ollama serve"
        )
    if not ensure_model_available(model):
        raise RuntimeError(f"Ollama model '{model}' is not available.")

    prompt = (
        "System: You are an expert music producer. Output ONLY a comma-separated "
        "MusicGen instrumental prompt under 60 words including BPM, key, instruments, "
        "mood, and ending with 'instrumental backing track, no vocals, no lead melody'.\n"
        f"User: BPM: {bpm}, Key: {key}, Lyrics: {lyrics}, Style: {user_style}\n"
        "Assistant:"
    )

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "top_p": 0.9,
        },
    }

    logger.info("Querying Ollama model '%s' for producer prompt...", model)
    resp = requests.post(f"{host}/api/generate", json=payload, timeout=120.0)
    resp.raise_for_status()
    data = resp.json()
    raw = data.get("response", "").strip()

    # Clean the output: strip markdown/code fences/quotes and keep one line.
    cleaned = raw.replace("```", "").replace('"', "").strip()
    cleaned = " ".join(cleaned.split())
    logger.info("Producer prompt: %s", cleaned)
    return cleaned
