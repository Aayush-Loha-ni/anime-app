---
name: anime pipeline skill
description: Produce anime videos from novel chapters using llama.cpp, ComfyUI, CosyVoice and FFmpeg.
version: 2.0.0
author: [hermes-agent]
license: MIT
platforms: [windows]
compatibility: "Requires llama.cpp :8080 (Qwen3-14B GGUF), ComfyUI (Qwen-Image-2.1, MiniMax H3 Ref2VA int8, EchoMimic), CosyVoice :5003 and FFmpeg."
prerequisites:
  commands: ["python", "ffmpeg"]
metadata:
  hermes:
    tags: [anime, video-generation, comfyui, llm, tts, ffmpeg]
    category: creative
---

# Anime Pipeline

Use for chapter-to-video production, episode rebuilds and scene redo requests.

## Stack

- llama-server :8080: script/scene generation via OpenAI-compatible `/v1/chat/completions`; GGUF + flags in `scripts/config.json` (`llm_*`) and `C:\Users\aayus\llama-server\models\` (currently Qwen3-14B-abliterated Q4_K_M, 8k ctx, q8 KV).
- ComfyUI :8188: Qwen-Image-2.1 stills and character sheets; MiniMax H3 Ref2VA int8 motion, EchoMimic lip-sync.
- CosyVoice :5003 (`cosy-server/server.py`): the single TTS engine, user-voice zero-shot clone configured by `cosy-server/ref.json`.
- FFmpeg assembly v2: audio-master-first assembly, stereo audio, music ducking and loudness normalization; QA gates media promotion.
- Dashboard: `scripts/pipeline_server.py` on :8000. Root `watchdog.bat` checks services; hidden launches append stdout/stderr and watchdog actions to `%TEMP%\opencode\*_watchdog.log`.

## Commands

From `hermes-skill/`:

```bash
python scripts/episode_producer.py 63
python scripts/episode_producer.py 63 70
python scripts/episode_producer.py 63 --platform youtube
```

From the project root, run `watchdog.bat` for service recovery or `Open Dashboard.bat` to open the dashboard. Recovery retries health checks, skips live renders and never kills unverified listeners.

## Configuration and ownership

`scripts/config.json` is authoritative. Current output is YouTube landscape (1920×1080, 24 fps); hook cards and kinetic captions are off. Outputs live in `videos/`.

Character tags live in `characters/characters.json`. Chapter/scene seeds support repeatable stills. Render ownership, stop flow and QA remain in `episode_producer.py` and `pipeline_server.py`; do not bypass their gates.

## Verification

```bash
python -m unittest discover -s scripts -p "test*.py"
```
