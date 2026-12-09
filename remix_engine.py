"""remix_engine.py - MusicGen melody-conditioned generation + vocal/instrumental mix.

Pipeline:
    1. Load facebook/musicgen-melody on CUDA (or CPU fallback).
    2. Resample the vocal to 32 kHz as the melody condition.
    3. Generate a 30-second (or vocal-length) instrumental via generate_with_chroma.
    4. Unload MusicGen and clear CUDA cache.
    5. Normalize vocal & instrumental, duck instrumental -3 dB to -4 dB,
       overlay, and export output_remix.wav.
"""

from __future__ import annotations

import logging
import os
import tempfile
from typing import Tuple

import torch
import torchaudio

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("remix_engine")

MUSICGEN_MODEL = "facebook/musicgen-melody"
SAMPLE_RATE = 32000
MAX_DURATION = 30.0
INSTRUMENTAL_DUCK_DB = -3.5


def clear_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info("CUDA cache cleared.")


def load_vocal_melody(audio_path: str) -> Tuple[torch.Tensor, int]:
    """Load vocal and resample to 32 kHz mono waveform for MusicGen conditioning."""
    import librosa  # type: ignore

    logger.info("Loading vocal %s and resampling to %d Hz...", audio_path, SAMPLE_RATE)
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    waveform = torch.from_numpy(y).unsqueeze(0).float()  # [1, T]
    return waveform, SAMPLE_RATE


def generate_instrumental(
    prompt: str,
    melody_waveform: torch.Tensor,
    sample_rate: int,
    duration: float | None = None,
) -> torch.Tensor:
    """Generate melody-conditioned instrumental with musicgen-melody."""
    try:
        from audiocraft.models import MusicGen  # type: ignore
    except ImportError as exc:
        raise ImportError("audiocraft is required for MusicGen: " + str(exc)) from exc

    if not torch.cuda.is_available():
        logger.warning("CUDA unavailable; MusicGen will run on CPU (very slow).")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Loading %s on %s...", MUSICGEN_MODEL, device)
    model = MusicGen.get_pretrained(MUSICGEN_MODEL)
    model.to(device)

    gen_duration = duration if duration is not None else MAX_DURATION
    model.set_generation_params(duration=gen_duration)

    # Clamp melody to generation length in samples.
    max_samples = int(gen_duration * sample_rate)
    melody = melody_waveform[:, :max_samples].to(device)

    logger.info("Generating %.2f s instrumental with chroma conditioning...", gen_duration)
    with torch.no_grad():
        outputs = model.generate_with_chroma(
            descriptions=[prompt],
            melodies=[melody],
            sample_rates=[sample_rate],
            progress=True,
        )
    # outputs: [B, C, T]
    instrumental = outputs[0].cpu()
    logger.info("MusicGen generation complete: shape %s", tuple(instrumental.shape))

    # Unload MusicGen and clear VRAM for the mixing stage.
    del model
    clear_cuda_cache()
    return instrumental


def save_tensor_wav(waveform: torch.Tensor, sample_rate: int, path: str) -> None:
    import soundfile as sf  # type: ignore

    waveform = waveform.detach().cpu()
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    # soundfile expects [T, C] or [T,]; convert [C, T] -> [T, C]
    data = waveform.T.numpy()
    sf.write(path, data, sample_rate)


def mix_stems(
    vocal_path: str,
    instrumental_waveform: torch.Tensor,
    sample_rate: int,
    output_path: str = "output_remix.wav",
    duck_db: float = INSTRUMENTAL_DUCK_DB,
) -> str:
    """Normalize, duck instrumental, overlay vocal, export final remix."""
    from pydub import AudioSegment  # type: ignore

    with tempfile.TemporaryDirectory() as tmpdir:
        inst_path = os.path.join(tmpdir, "instrumental.wav")
        save_tensor_wav(instrumental_waveform, sample_rate, inst_path)

        logger.info("Loading stems with pydub...")
        vocal = AudioSegment.from_file(vocal_path)
        instrumental = AudioSegment.from_file(inst_path)

        # Match durations: trim/pad instrumental to vocal length.
        vocal_len = len(vocal)
        inst_len = len(instrumental)
        if inst_len > vocal_len:
            instrumental = instrumental[:vocal_len]
        elif inst_len < vocal_len:
            silence = AudioSegment.silent(duration=vocal_len - inst_len, frame_rate=instrumental.frame_rate)
            instrumental = instrumental + silence

        # Normalize both stems to -20 dBFS so neither clips.
        target = -20.0
        vocal = vocal.apply_gain(target - vocal.dBFS)
        instrumental = instrumental.apply_gain(target - instrumental.dBFS)

        # Duck instrumental so vocals sit clearly in front.
        instrumental = instrumental.apply_gain(duck_db)
        logger.info("Ducking instrumental by %.1f dB", duck_db)

        mixed = vocal.overlay(instrumental)
        mixed.export(output_path, format="wav")
        logger.info("Final remix exported to %s (%.2f s)", output_path, len(mixed) / 1000.0)
    return output_path


def remix(
    vocal_path: str,
    prompt: str,
    output_path: str = "output_remix.wav",
    duration: float | None = None,
) -> str:
    """Run the full MusicGen + mix pipeline for a vocal file."""
    logger.info("=== Remix Engine: %s ===", vocal_path)
    clear_cuda_cache()

    melody_waveform, sample_rate = load_vocal_melody(vocal_path)
    vocal_duration = melody_waveform.shape[1] / sample_rate
    if duration is None:
        duration = min(vocal_duration, MAX_DURATION)
    logger.info("Vocal duration: %.2f s; generation duration: %.2f s", vocal_duration, duration)

    instrumental = generate_instrumental(prompt, melody_waveform, sample_rate, duration=duration)
    clear_cuda_cache()

    return mix_stems(vocal_path, instrumental, sample_rate, output_path=output_path)
