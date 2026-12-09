"""audio_analyzer.py - Tempo, key, and lyrics extraction for vocal stems.

Provides:
    get_bpm_and_key(audio_path) -> (float, str)  # librosa BPM + Krumhansl-Schmuckler key
    transcribe_lyrics(audio_path) -> str          # faster-whisper transcription
"""

from __future__ import annotations

import logging
import os
from typing import Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("audio_analyzer")

_KEY_PROFILES: dict[str, list[float]] = {
    "major": [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    "minor": [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
}
_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _ensure_librosa() -> None:
    try:
        import librosa  # type: ignore  # noqa: F401
    except ImportError as exc:
        raise ImportError("librosa is required for audio analysis: " + str(exc)) from exc


def get_bpm_and_key(audio_path: str) -> Tuple[float, str]:
    """Detect BPM and estimate musical key (major/minor) via chroma correlation."""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    _ensure_librosa()

    import librosa  # type: ignore
    import numpy as np  # type: ignore

    logger.info("Analyzing tempo and key for %s", audio_path)
    y, sr = librosa.load(audio_path, sr=22050, mono=True)

    # Tempo estimation via onset strength autocorrelation.
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo = float(librosa.feature.tempo(onset_envelope=onset_env, sr=sr)[0])
    logger.info("Detected BPM: %.2f", tempo)

    # Krumhansl-Schmuckler key estimation using chroma feature correlation.
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    chroma_norm = chroma_mean / (np.linalg.norm(chroma_mean) + 1e-9)

    best_score = -1.0
    best_key = "C major"
    for tonic in range(12):
        for mode, profile in _KEY_PROFILES.items():
            profile_arr = np.array(profile, dtype=float)
            profile_norm = profile_arr / (np.linalg.norm(profile_arr) + 1e-9)
            # Rotate profile to align with tonic.
            rotated = np.roll(profile_norm, -tonic)
            score = float(np.dot(chroma_norm, rotated))
            if score > best_score:
                best_score = score
                best_key = f"{_NOTE_NAMES[tonic]} {mode}"
    logger.info("Estimated key: %s (score %.3f)", best_key, best_score)
    return tempo, best_key


def transcribe_lyrics(audio_path: str) -> str:
    """Transcribe vocal lyrics with faster-whisper, then unload the model."""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:
        raise ImportError("faster-whisper is required for transcription: " + str(exc)) from exc

    import torch  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    logger.info("Transcribing lyrics with faster-whisper (base) on %s...", device)

    model = WhisperModel("base", device=device, compute_type=compute_type)
    segments, _info = model.transcribe(audio_path, beam_size=5, vad_filter=True)
    lyrics = " ".join(segment.text.strip() for segment in segments).strip()

    # Immediately unload model from VRAM.
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    logger.info("Transcription complete (%d chars). Whisper model unloaded.", len(lyrics))
    return lyrics
