# Anime Pipeline Skill

Novel chapters → anime videos, controlled by `scripts/config.json`.

## Local stack

  llama server :8080: configured script model (currently `gemma-4-26B-A4B` uncensored/heretic IQ4_XS).
  ComfyUI :8188: Qwen Image 2.1 stills (GGUF DiT, text encoder on CPU), MiniMax H3 Ref2VA pruned int8 motion (4-step turbo LoRA, 20 steps, 960x544 fast / 1280x720 final) and EchoMimic lip sync.
  Qwen3-TTS :5003: single TTS engine, user-voice zero-shot clone (`cosy-server/ref.json`).
  FFmpeg assembly v2: audio master first stereo assembly, music ducking, loudness normalization and QA gated promotion.
  Dashboard: `scripts/pipeline_server.py` on :8000; root `watchdog.bat` handles guarded recovery and appends startup output to `%TEMP%\anime-watchdog\*_watchdog.log`.

## Quick start

1. From the project root, run `watchdog.bat`, then `Open Dashboard.bat`.
2. Or from `hermes-skill/`, run `python scripts/episode_producer.py 63`.
3. Current defaults: `videos/ch063_youtube.mp4`, 1920×1080 at 24 fps; hook cards and kinetic captions off. Duration follows narration, not a fixed episode length.

Run regression checks from `hermes-skill/`: `python -m unittest discover -s scripts -p "test*.py"`.

See `SKILL.md` for workflow and ownership notes.
