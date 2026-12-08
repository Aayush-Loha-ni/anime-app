---
name: anime pipeline skill
description: Produce anime videos from novel chapters using llama.cpp, ComfyUI, Qwen3-TTS and FFmpeg.
version: 2.0.0
author: [hermes-agent]
license: MIT
platforms: [windows]
compatibility: "Requires llama.cpp :8080 (Gemma-4-26B-A4B GGUF), ComfyUI (Qwen-Image-2.1, MiniMax H3 Ref2VA int8, EchoMimic), Qwen3-TTS :5003 and FFmpeg."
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

- llama-server :8080: script/scene generation via OpenAI-compatible `/v1/chat/completions`; GGUF + flags in `scripts/config.json` (`llm_*`) and `~/llama-server/models\` (currently gemma-4-26B-A4B uncensored/heretic IQ4_XS, q8 KV; llm_ctx in config (32768)). `scripts/launch_llm.py` starts it from that same config — use it rather than hand-writing a llama-server command, which is how the watchdog drifted onto a stale model path before.
- ComfyUI :8188: Qwen-Image-2.1 stills and character sheets; MiniMax H3 Ref2VA int8 motion, EchoMimic lip-sync.
- Qwen3-TTS :5003 (`cosy-server/server.py`): the single TTS engine, user-voice zero-shot clone configured by `cosy-server/ref.json`. Needs a reference TRANSCRIPT in that file — an empty `text` aborts startup by design.
- FFmpeg assembly v2: audio-master-first assembly, stereo audio, music ducking and loudness normalization; QA gates media promotion.
- Dashboard: `scripts/pipeline_server.py` on :8000. Root `watchdog.bat` checks services; hidden launches append stdout/stderr and watchdog actions to `%TEMP%\anime-watchdog\*_watchdog.log`.

## Commands

From `hermes-skill/`:

```bash
python scripts/episode_producer.py 63
python scripts/episode_producer.py 63 70
python scripts/episode_producer.py 63 --platform youtube
```

From the project root, run `watchdog.bat` for service recovery or `Open Dashboard.bat` to open the dashboard. Recovery retries health checks, skips live renders and never kills unverified listeners. `watchdog.bat` cycles every `WD_INTERVAL` seconds (default 60, minimum 5): a bare run starts a minimised `--loop` copy and returns immediately, so the dashboard can be opened straight after. Only one loop ever runs — it takes a lock directory (`watchdog.lock/`) that a second invocation declines, because competing loops would fight over the `:8080` relaunch. Stop it with `taskkill /FI "WINDOWTITLE eq anime-watchdog" /F`; a lock left behind by a killed loop is reclaimed automatically, since liveness is judged by the lock heartbeat age (WD_STALE_S).

## Configuration and ownership

`scripts/config.json` is authoritative — and now actually so. `config.yaml` is **warning-only** for every key that already has a value (built-in or JSON): it prints `[CONFIG] key: config.yaml=X ignored — config.json=Y is authoritative` on any disagreement and contributes nothing else, because every `h3_*` key it declares now exists in `config.json`. T2I/image params live in `config.json` only; do not re-add a `t2i:` block to `pipeline/config.yaml`. Current output is YouTube landscape (1920×1080, 24 fps); hook cards and kinetic captions are off. Outputs live in `videos/`.

Character tags live in `characters/characters.json`. Chapter/scene seeds support repeatable stills. Render ownership, stop flow and QA remain in `episode_producer.py` and `pipeline_server.py`; do not bypass their gates. Post-render rating and the auto-tuner moved to `pipeline/quality_evolve.py` (re-exported from `episode_producer`, so `ep.evolve_quality()` still works).

## Verification

```bash
python -m unittest discover -s scripts -p "test*.py"
```
