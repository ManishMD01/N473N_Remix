"""train_llm.py - QLoRA fine-tuning of a local LLM for MusicGen prompt generation.

Fine-tunes unsloth/Qwen2.5-7B-Instruct-bnb-4bit (4-bit quantized) using LoRA
(r=16, lora_alpha=16) via trl SFTTrainer on a synthetic dataset mapping
(BPM, Key, Lyrics, User Style) -> comma-separated MusicGen instrumental prompt,
then exports the merged model to GGUF q4_k_m for Ollama import.

Usage:
    python train_llm.py --train          # fine-tune and export GGUF
    python train_llm.py --dataset-only   # regenerate synthetic dataset JSON only
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from typing import Any, Dict, List

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_llm")

DATASET_PATH = "data/producer_dataset.json"
GGUF_OUTPUT = "models/vocal-producer-q4_k_m.gguf"
MODEL_NAME = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
MAX_SEQ_LENGTH = 512
LORA_R = 16
LORA_ALPHA = 16


def setup_logging() -> None:
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("trl").setLevel(logging.WARNING)
    logging.getLogger("unsloth").setLevel(logging.INFO)


def check_cuda() -> bool:
    try:
        import torch  # type: ignore

        available = torch.cuda.is_available()
        if available:
            logger.info(
                "CUDA available: %s (%s)",
                torch.cuda.get_device_name(0),
                torch.cuda.get_device_properties(0).total_memory // (1024 ** 2),
            )
        else:
            logger.warning("CUDA not available; training will run on CPU (very slow).")
        return available
    except ImportError:
        logger.error("torch is not installed.")
        return False


# ---------------------------------------------------------------------------
# Synthetic dataset generation
# ---------------------------------------------------------------------------

STYLES = [
    "Dark Cyberpunk Synthwave",
    "Chill Lo-Fi Hip Hop",
    "Aggressive Hard Trap",
    "Uplifting Progressive House",
    "Intimate Acoustic Ballad",
    "Retro 80s Synthwave",
    "Deep Minimal Techno",
    "Ethereal Ambient",
    "Hardstyle Festival",
    "Neo Soul Funk",
]

BPM_KEYS: List[Dict[str, Any]] = [
    {"bpm": 128, "key": "A minor"},
    {"bpm": 90, "key": "C major"},
    {"bpm": 140, "key": "F# minor"},
    {"bpm": 124, "key": "G major"},
    {"bpm": 78, "key": "E minor"},
    {"bpm": 122, "key": "D major"},
    {"bpm": 150, "key": "B minor"},
    {"bpm": 95, "key": "A major"},
    {"bpm": 130, "key": "D# minor"},
    {"bpm": 88, "key": "F major"},
    {"bpm": 115, "key": "G# minor"},
    {"bpm": 126, "key": "C# major"},
    {"bpm": 100, "key": "Bb major"},
    {"bpm": 138, "key": "E major"},
    {"bpm": 85, "key": "C minor"},
]


def _lyric_for_style(style: str) -> str:
    pool: Dict[str, str] = {
        "Dark Cyberpunk Synthwave": "neon lights flicker in the rain, chrome hearts breaking, static in the wires",
        "Chill Lo-Fi Hip Hop": "coffee steam rising, late night study beats, rainy window pane",
        "Aggressive Hard Trap": "run it up, never look back, king of the throne, loud and proud",
        "Uplifting Progressive House": "rise above the clouds, feel the sunrise, open skies, eternal dream",
        "Intimate Acoustic Ballad": "just you and me, soft guitar strings, whispered words, quiet room",
        "Retro 80s Synthwave": "midnight drive, palm trees silhouetted, cassette tape spinning",
        "Deep Minimal Techno": "hypnotic groove, deep underground, four on the floor",
        "Ethereal Ambient": "floating in space, soft waves, distant stars, weightless",
        "Hardstyle Festival": "harder than the rest, jump to the beat, festival ground",
        "Neo Soul Funk": "groove in your pocket, smooth bass line, soulful morning light",
    }
    return pool.get(style, "heartbeat rhythm, midnight melody")


def generate_synthetic_dataset(path: str = DATASET_PATH, examples_per_style: int = 2) -> List[Dict[str, str]]:
    """Build an Alpaca/ChatML-style dataset mapping vocal analysis -> MusicGen prompt."""
    records: List[Dict[str, str]] = []
    idx = 0
    for style in STYLES:
        for _ in range(examples_per_style):
            analysis = BPM_KEYS[idx % len(BPM_KEYS)]
            idx += 1
            bpm = analysis["bpm"]
            key = analysis["key"]
            lyrics = _lyric_for_style(style)

            instrument_map: Dict[str, str] = {
                "Dark Cyberpunk Synthwave": "dark cinematic pads, arpeggiated synth bass, plucked synth leads, heavy sidechain compression, driving four-on-the-floor kick, atmospheric reverb",
                "Chill Lo-Fi Hip Hop": "dusty vinyl crackle, mellow electric piano, soft brushed drums, warm sub bass, lo-fi tape saturation",
                "Aggressive Hard Trap": "distorted 808 bass, rapid hi-hat rolls, aggressive brass stabs, hard trap snare, cinematic risers",
                "Uplifting Progressive House": "soaring plucked leads, rolling bassline, shimmering arpeggios, big room kick, lush pads",
                "Intimate Acoustic Ballad": "fingerpicked acoustic guitar, soft piano, light percussion, warm vocal harmonies, intimate room tone",
                "Retro 80s Synthwave": "gated reverb snare, analog bassline, shiny synth leads, drum machine, neon atmosphere",
                "Deep Minimal Techno": "repetitive percussive groove, deep sub bass, minimal hi-hats, dubby chord stabs",
                "Ethereal Ambient": "soft granular pads, slow evolving textures, distant chimes, wide stereo reverb",
                "Hardstyle Festival": "hard distorted kick, screeching lead synth, fast reversed bass, anthemic melody",
                "Neo Soul Funk": "slap bass guitar, Rhodes electric piano, tight funk drums, wah guitar, smooth organ",
            }
            instruments = instrument_map.get(style, "modern electronic drums, synth pads, bassline")

            prompt = (
                f"BPM {bpm}, {key}, {style.lower()} vibe, {instruments}, "
                f"{bpm} BPM {key} instrumental backing track, no vocals, no lead melody"
            )

            records.append(
                {
                    "instruction": (
                        "You are an expert music producer. Given a vocal's BPM, musical key, "
                        "transcribed lyrics, and a desired remix style, write a single comma-separated "
                        "MusicGen instrumental prompt under 60 words. Include BPM, key, instruments, "
                        "mood, and end with 'instrumental backing track, no vocals, no lead melody'. "
                        "Output only the prompt."
                    ),
                    "input": f"BPM: {bpm}, Key: {key}, Lyrics: {lyrics}, Style: {style}",
                    "output": prompt,
                }
            )

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    logger.info("Wrote %d synthetic examples to %s", len(records), path)
    return records


def load_dataset(path: str = DATASET_PATH) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        logger.info("Dataset not found; generating synthetic dataset at %s", path)
        return generate_synthetic_dataset(path)
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)
    logger.info("Loaded %d examples from %s", len(records), path)
    return records


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(dataset_path: str = DATASET_PATH, output_dir: str = "vocal-producer-lora") -> str:
    """Fine-tune with Unsloth + trl SFTTrainer and export LoRA adapters."""
    try:
        import torch  # type: ignore
        from unsloth import FastLanguageModel  # type: ignore
        from transformers import TrainingArguments  # type: ignore
        from trl import SFTTrainer  # type: ignore
        from datasets import Dataset  # type: ignore
    except ImportError as exc:
        logger.error("Missing training dependency: %s", exc)
        raise

    records = load_dataset(dataset_path)

    def formatting_func(example: Dict[str, str]) -> str:
        return (
            "### System:\nYou are an expert music producer. Output ONLY a comma-separated "
            "MusicGen instrumental prompt under 60 words including BPM, key, instruments, "
            "and the suffix 'instrumental backing track, no vocals, no lead melody'.\n"
            f"### User:\nBPM: {example['input'].split(', Key: ')[1].split(', Lyrics: ')[0]}, "
            f"{example['input']}\n### Assistant:\n{example['output']}"
        )

    logger.info("Loading base model %s in 4-bit...", MODEL_NAME)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    train_dataset = Dataset.from_list(records)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        formatting_func=formatting_func,
        args=TrainingArguments(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=10,
            max_steps=60,
            learning_rate=2e-4,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=10,
            save_strategy="no",
            output_dir=output_dir,
            report_to="none",
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
        ),
        max_seq_length=MAX_SEQ_LENGTH,
        packing=False,
        dataset_text_field="text",
    )

    logger.info("Starting LoRA fine-tuning...")
    trainer.train()

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("LoRA adapters saved to %s", output_dir)
    return output_dir


# ---------------------------------------------------------------------------
# GGUF export for Ollama
# ---------------------------------------------------------------------------

def merge_and_export_to_gguf(
    lora_dir: str,
    gguf_path: str = GGUF_OUTPUT,
    quantization: str = "q4_k_m",
) -> str:
    """Merge LoRA into base model and export to GGUF via llama.cpp conversion."""
    try:
        from unsloth import FastLanguageModel  # type: ignore
    except ImportError as exc:
        logger.error("unsloth required for export: %s", exc)
        raise

    logger.info("Loading adapters from %s for merge...", lora_dir)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=lora_dir,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )

    merged_dir = os.path.join(lora_dir, "merged")
    os.makedirs(merged_dir, exist_ok=True)
    logger.info("Merging LoRA and saving to %s ...", merged_dir)
    model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")

    ggml_dir = os.path.join(lora_dir, "ggml")
    os.makedirs(ggml_dir, exist_ok=True)

    # Attempt to locate llama.cpp conversion script.
    convert_script = None
    for candidate in [
        "/opt/llama.cpp/convert.py",
        "/usr/local/llama.cpp/convert.py",
        os.path.expanduser("~/llama.cpp/convert.py"),
        os.path.join(os.getcwd(), "llama.cpp", "convert.py"),
    ]:
        if os.path.exists(candidate):
            convert_script = candidate
            break

    if convert_script is None:
        logger.warning(
            "llama.cpp convert.py not found. Skipping automatic GGUF conversion. "
            "Install llama.cpp and run: python %s/convert.py %s --outtype q4_k_m --outfile %s",
            os.path.dirname(convert_script) if convert_script else "<llama.cpp>",
            merged_dir,
            gguf_path,
        )
        return merged_dir

    logger.info("Converting merged model to GGUF (%s)...", quantization)
    subprocess.run(
        [
            sys.executable,
            convert_script,
            merged_dir,
            "--outtype",
            quantization,
            "--outfile",
            gguf_path,
        ],
        check=True,
    )
    logger.info("GGUF model exported to %s", gguf_path)
    return gguf_path


def main() -> int:
    parser = argparse.ArgumentParser(description="QLoRA fine-tune + GGUF export for MusicGen producer LLM")
    parser.add_argument("--train", action="store_true", help="Run fine-tuning and GGUF export")
    parser.add_argument("--dataset-only", action="store_true", help="Only generate the synthetic dataset JSON")
    parser.add_argument("--dataset", default=DATASET_PATH, help="Path to dataset JSON")
    parser.add_argument("--output", default="models/vocal-producer-lora", help="LoRA output directory")
    parser.add_argument("--gguf", default=GGUF_OUTPUT, help="Output GGUF path")
    args = parser.parse_args()

    setup_logging()
    check_cuda()

    if args.dataset_only:
        generate_synthetic_dataset(args.dataset)
        return 0

    if args.train:
        lora_dir = train_model(args.dataset, args.output)
        merge_and_export_to_gguf(lora_dir, args.gguf)
        logger.info("Training and export complete. GGUF: %s", args.gguf)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
