"""main.py - CLI / Gradio entry point for the AI Vocal-to-Remix Pipeline.

Stages:
    1. Audio analysis (BPM, key, lyrics).
    2. Producer LLM -> MusicGen instrumental prompt.
    3. MusicGen melody-conditioned generation + vocal/instrumental mix.

Gradio UI:
    Upload vocal .wav/.mp3, type a remix style, view detected metadata + LLM prompt,
    listen to and download the final remix.

CLI fallback:
    python main.py --vocal vocals.wav --style "Dark Cyberpunk Synthwave"
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import Optional

import gradio as gr

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("remix_pipeline")

from audio_analyzer import get_bpm_and_key, transcribe_lyrics  # noqa: E402
from producer_llm import generate_prompt, is_ollama_running  # noqa: E402
from remix_engine import remix, clear_cuda_cache  # noqa: E402


def run_pipeline(
    vocal_file: Optional[str],
    user_style: str,
    progress=gr.Progress(),
) -> tuple:
    """Execute the full pipeline and return UI-ready outputs."""
    if vocal_file is None:
        return (
            "Please upload a vocal .wav or .mp3 file.",
            "",
            "",
            "",
            None,
        )

    if not os.path.exists(vocal_file):
        return (
            f"File not found: {vocal_file}",
            "",
            "",
            "",
            None,
        )

    if not is_ollama_running():
        return (
            "Ollama is not running. Start it with: ollama serve",
            "",
            "",
            "",
            None,
        )

    try:
        # Stage 1: audio analysis.
        progress(0.1, desc="Analyzing BPM and key...")
        bpm, key = get_bpm_and_key(vocal_file)
        bpm_text = f"{bpm:.1f} BPM"
        key_text = key

        progress(0.35, desc="Transcribing lyrics (Whisper)...")
        lyrics = transcribe_lyrics(vocal_file)
        if not lyrics:
            lyrics = "[No lyrics detected]"

        # Stage 2: producer LLM prompt.
        progress(0.55, desc="Querying producer LLM...")
        prompt = generate_prompt(bpm, key, lyrics, user_style)

        # Stage 3: MusicGen generation + mix.
        progress(0.75, desc="Generating instrumental with MusicGen...")
        output_path = "outputs/output_remix.wav"
        remix(vocal_file, prompt, output_path=output_path)

        progress(1.0, desc="Complete")
        clear_cuda_cache()

        analysis_text = (
            f"BPM: {bpm_text}\n"
            f"Key: {key_text}\n"
            f"Lyrics: {lyrics}\n"
        )
        return (
            analysis_text,
            prompt,
            lyrics,
            output_path,
            output_path,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Pipeline failed")
        clear_cuda_cache()
        return (
            f"Error: {exc}",
            "",
            "",
            "",
            None,
        )


def build_gradio() -> gr.Blocks:
    with gr.Blocks(title="AI Vocal-to-Remix Pipeline") as demo:
        gr.Markdown("# AI Vocal-to-Remix Pipeline")
        gr.Markdown(
            "Upload a vocal `.wav`/`.mp3`, choose a remix style, and get a "
            "producer-generated, melody-conditioned instrumental mixed with your vocals."
        )

        with gr.Row():
            with gr.Column():
                vocal_input = gr.Audio(
                    label="Upload Vocal (.wav / .mp3)",
                    type="filepath",
                )
                style_input = gr.Textbox(
                    label="Remix Style / Vibe",
                    placeholder="e.g. Dark Cyberpunk Synthwave",
                    value="Dark Cyberpunk Synthwave",
                )
                run_btn = gr.Button("Generate Remix", variant="primary")
            with gr.Column():
                analysis_output = gr.Textbox(
                    label="Detected Analysis",
                    lines=5,
                    interactive=False,
                )
                prompt_output = gr.Textbox(
                    label="Producer Prompt (MusicGen)",
                    lines=3,
                    interactive=False,
                )
                lyrics_output = gr.Textbox(
                    label="Transcribed Lyrics",
                    lines=3,
                    interactive=False,
                )

        audio_output = gr.Audio(label="Final Remix", type="filepath")
        download_output = gr.File(label="Download Remix (WAV)")

        run_btn.click(
            fn=run_pipeline,
            inputs=[vocal_input, style_input],
            outputs=[
                analysis_output,
                prompt_output,
                lyrics_output,
                audio_output,
                download_output,
            ],
        )

        gr.Markdown(
            "---\nRequires Ollama running with the `vocal-producer` model imported "
            "from `Modelfile`. Train/export with: `python train_llm.py --train`"
        )
    return demo


def cli_main(vocal_path: str, style: str, output: str = "outputs/output_remix.wav") -> int:
    if not is_ollama_running():
        logger.error("Ollama is not running. Start it with: ollama serve")
        return 1

    bpm, key = get_bpm_and_key(vocal_path)
    logger.info("Analysis: %.1f BPM, %s", bpm, key)
    lyrics = transcribe_lyrics(vocal_path)
    logger.info("Lyrics: %s", lyrics)
    prompt = generate_prompt(bpm, key, lyrics, style)
    logger.info("Producer prompt: %s", prompt)
    remix(vocal_path, prompt, output_path=output)
    logger.info("Remix saved to %s", output)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AI Vocal-to-Remix Pipeline")
    parser.add_argument("--vocal", help="Path to vocal .wav/.mp3 (CLI mode)")
    parser.add_argument("--style", default="Dark Cyberpunk Synthwave", help="Remix style")
    parser.add_argument("--output", default="outputs/output_remix.wav", help="Output remix path")
    parser.add_argument("--ui", action="store_true", help="Launch Gradio web UI")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link")
    parser.add_argument("--port", type=int, default=7860, help="Gradio server port")
    args = parser.parse_args()

    if args.vocal or (not args.ui and sys.stdin.isatty() and False):
        return cli_main(args.vocal, args.style, args.output)

    # Default: launch Gradio UI.
    demo = build_gradio()
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    sys.exit(main())
