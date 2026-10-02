#!/usr/bin/env python3
"""
Anime Pipeline - Episode Producer
Orchestrates the full video production pipeline:
    llama-server (Gemma-4-26B-A4B) -> ComfyUI (Qwen-Image-2.1 + MiniMax H3) -> Qwen3-TTS clone -> FFmpeg

Usage:
  python episode_producer.py 63
  python episode_producer.py 63 70
  python episode_producer.py --chapter 63 --platform youtube
  python episode_producer.py --check
"""

import argparse
import base64
import errno
import hashlib
import http.client
import json
import math
import tempfile
import threading
from contextlib import contextmanager
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
import urllib.request
from urllib.parse import urlparse
import shlex
import urllib.error
import wave
from pathlib import Path

from json_util import loads_json
from reference_selector import ReferenceImageSelector
from best_image_selector import BestImageSelector

# Pipeline upgrade modules
# ponytail: only what is actually called. comfy_patch (426 lines) and
# migrate were imported here and never invoked from the render path; both
# are now deleted outright, along with style_bible and four rights symbols
# that were also dead imports (2026-09-29).
try:
    from pipeline.director_package import (generate_director_package as _gen_dp,
                                            save_director_package, load_director_package)
    from pipeline.rights_manifest import (load_rights_manifest, preflight_rights_gate)
    from pipeline.audio_planner import generate_audio_plan, save_audio_plan
    from pipeline.subtitle_generator import generate_subtitles
    from pipeline.release_report import (create_release_report, save_release_report)
    from pipeline.release_package import build_release_package
    from pipeline.analytics_log import add_entry as add_analytics_entry
    from pipeline import config_loader as yaml_config
    from pipeline.viral_narration import viral_prompt_block
    _PIPELINE_UPGRADE = True
except ImportError:
    _PIPELINE_UPGRADE = False

# ponytail: UTF-8 stdout/stderr up front. The codex logs '←' on every phase
# gate; on a cp1252 console print() raises UnicodeEncodeError and the whole
# render dies inside log(). Piped/detached launches inherit UTF-8, but a
# plain CLI run must never crash on a log arrow.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# --- Configuration -------------------------------------------------
ROOT = Path(__file__).parent.parent.parent  # Anime Series root
CONFIG_FILE = Path(__file__).parent / "config.json"


def _home(*parts):
    # ponytail: portable %USERPROFILE% join. Identical to the old
    # C:\Users\aayus literal on this machine; works on any box.
    return str(Path.home().joinpath(*parts))


def load_config():
    """Load config with defaults + YAML two-tier engine config."""
    defaults = {
        "llm_url": "http://127.0.0.1:8080",
        "llm_model": "gemma-4-26B-A4B-uncensored-IQ4_XS",
        "llm_temperature": 0.2,
        "llm_seed": 42,
        "llm_exe": _home("llama-server", "llama-cpp", "llama-server.exe"),
        "llm_gguf": _home("llama-server", "models", "gemma-4-26B-A4B-it-ultra-uncensored-heretic.i1-IQ4_XS.gguf"),
        "llm_vlm_gguf": _home("llama-server", "models", "Qwen3VL-8B-Instruct-Q4_K_M.gguf"),
        "llm_vlm_mmproj": _home("llama-server", "models", "mmproj-Qwen3VL-8B-Instruct-F16.gguf"),
        "llm_vision_enabled": True,
        "comfyui_url": "http://localhost:8188",
        "tts_url": "http://localhost:5003",
        "output_dir": str(ROOT / "videos"),
        "chapters_dir": str(ROOT / "chapters"),
        "images_dir": str(ROOT / "images"),
        "scenes_dir": str(ROOT / "scenes"),
        "characters_file": str(ROOT / "characters" / "characters.json"),
        "music_dir": str(ROOT / "music"),
        "sfx_dir": str(ROOT / "sfx"),
        "hook_enabled": False,
        "ffmpeg": "ffmpeg",
        "width": 1920,
        "height": 1080,
        "platform": "youtube",
        "voice_speed": 1.0,
        # P3: per-voice speed preset (voice_speeds) over global voice_speed.
        "voice_speeds": {},
        "vlm_narrative": False,
        "qa_auto_editor": True,
        "comfy_exe": _home("AppData", "Local", "Programs", "Comfy Desktop", "Comfy Desktop.exe"),
        "crossfade_video": 0.25,
        "subtitles": False,
        "caption_safe_margin_v": 320,
        "kinetic_captions": False,
        "caption_chunk_words": 3,
        "music_volume": 0.15,
        "audio_ducking": True,
        "lufs_target": -14,
        "sfx_whoosh": True,
        "fps": 24,
        "scene_duration": 5,
        # Qwen-Image-2.1 is a FLOW-MATCHING model. Comfy-Org's own templates
        # and Qwen's repo both ship: steps 25, cfg 1, euler, simple.
        #   - karras sigmas are wrong for flow matching ("sigm are vastly
        #     compressed under FlowMatch which negates their usability").
        #     Measured on the real model, dpmpp_2m/euler + karras produced
        #     near-black stills (mean luma 3.9/4.7) while every non-karras
        #     schedule was healthy (simple 31.6, normal 31.7, beta 55.9).
        #   - cfg above ~2 oversaturates and adds edge artefacts; the official
        #     workflow does not use CFG at all.
        "image_cfg": 1.0,
        "image_sampler": "euler",
        "image_scheduler": "simple",
        "face_check_enabled": True,
        # m1: retry offset 50000 — 5000 collided across chapters
        # (ch1-S1-retry == ch6-S1-normal under base+chapter*1000+scene).
        "face_check_retry_offset": 50000,
        "face_check_max_reframes": 4,
        "video_engine": "h3",
        "motion_prompt_extend": False,
        # H3 follows Comfy-Org's video_minimax_h3_r2v recipe: 20 steps,
        # res_multistep/simple, the int8 video VAE + the audio VAE, and the
        # 32B Qwen3-VL encoder on the GPU. The old values (8 steps, fp16 VAE,
        # encoder on CPU, a 3-LoRA LoraLoader chain) produced clips that
        # ignored the reference still entirely.
        "h3_steps": 20,
        "h3_frames": 124,
        "h3_fps": 24,
        "h3_final_steps": 20,
        "h3_final_frames": 243,
        "h3_final_fps": 24,
        "h3_audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
        "h3_turbo_lora": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
        "h3_turbo_strength": 1.0,
        "h3_encoder_device": "default",
        "h3_sampler": "res_multistep",
        "h3_scheduler": "simple",
        # Stills: TRIED the GPU and reverted. Same seed, CPU 138s vs GPU 58s
        # per still (2.4x) with an identical picture (correlation 0.99889,
        # MAE 0.415). But in a real render the extra resident VRAM tips
        # ComfyUI's memory planner over: "aimdo memory compile error" ->
        # "Fatal Python error: Aborted", ComfyUI dies, and every remaining
        # clip falls back to a panning still. A 2.4x still speedup is not
        # worth losing the whole render, so the encoder stays on the CPU.
        # ponytail: this is the one real speed lever left and it is closed.
        # Revisit only on a card with more than 16 GB, or once the still UNET
        # gets smaller.
        "still_encoder_device": "cpu",
        "lora_strength": 0.7,
        "assembly_version": "v2",
        "cugan_enabled": True,
        "rife_enabled": True,
        "image_seed_base": 2000,
        "checkpoint": "qwen_image_2.1_Q6_K.gguf",
        "qwen_text_encoder": "qwen3vl_8b_int8_convrot.safetensors",
        "qwen_vae": "qwen_image_2.1_vae_bf16.safetensors",
        "comfyui_input": "",
        "comfyui_output": "",
        "gpu_max_temp": 85,
        "gpu_cooldown_temp": 78,
        "echo_enabled": True,
        "lipsync_engine": "echo",
        "echo_version": "V1",
        "shorts_enabled": False,
        "echo_shots": ["close-up", "medium"],
        "echo_size": 512,
        "echo_frames": 100,
        "echo_steps": 6,
        "echo_cfg": 2.5,
        "echo_fps": 24,
        "echo_infer_mode": "audio_drived_acc",
        "echo_vae": "sd-vae-ft-mse.safetensors",
        "narration_only": True,
        "animation_style": "cinematic",
        # Every key in _CONFIG_SCHEMA needs a shipped default, otherwise an
        # unparsable value falls back to 0/0.0 and disarms the setting.
        # sheet_anchor_denoise was missing: a bad config.json value zeroed
        # the head-anchor denoise instead of restoring 0.7.
        "sheet_anchor_denoise": 0.7,
        "quality": "fast",
        # Feed the previous shot's last frame to H3 as a second reference
        # (<Picture 2>) so identity/lighting carry across cuts. Costs one
        # extra reference encode per clip; disable to go back to single-ref.
        "h3_continuity_relay": True,
        # Temporal luminance smoothing on generated clips (ffmpeg deflicker).
        # Safe: measured on the 19 real H3 clips of ch001 it moved episode
        # mean luma by -0.33 and preserved scene ordering exactly (r=1.000).
        # But only a ~3% median cut in frame-to-frame shimmer, because real
        # H3 output is already temporally steady (1.3-20.7 luma std). It
        # rides the encode we already run, so it stays on — the win is
        # small but free and riskless.
        "clip_deflicker": True,
        # Cross-clip colour/exposure matching. DEFAULT OFF, deliberately.
        #
        # Measured on the 19 real H3 clips of ch001: luma ranged 18.3..114.4
        # (spread 96/255) and r-b ranged -40..+70. Grading every clip to a
        # common reference cut that spread to 7.3 (a 94% "improvement") —
        # but the brightness ORDERING correlation came out at -0.195. The
        # fire scene went 114 -> 45 and the dark alley 18 -> 46. Every scene
        # ended at the same luma.
        #
        # That spread was never drift. It was the content: a burning fire, a
        # white sky, unlit corridors. All 19 clips shared the mood "somber",
        # so mood is not a usable grouping key, and the pipeline has no
        # location information to tell "same place" from "different place".
        # Without a signal that separates intent from error, any global
        # grade flattens the episode's lighting.
        #
        # Capping the correction does NOT rescue it. The cap is 107/255,
        # wider than any real delta, so a fire/corridor/alley triple still
        # inverts perfectly: 112 -> 45, 45 -> 45, 16 -> 47 (r = -1.0). The
        # code is retained because it is correct and would work once scenes
        # carry a location key, but it must stay off.
        #
        # ponytail: the synthetic-clip tests said this was a 20.0 -> 0.0 win.
        # Solid-colour clips are useless for calibrating a colour filter;
        # only real footage gives a valid number. Re-measure here before
        # flipping this back on.
        "clip_colour_grade": False,
        "lra_max": 14.0,
    }
    _DEFAULTS.update(defaults)  # pre-override snapshot for _validate_config

    user_config = {}
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            user_config = json.load(f)
        defaults.update(user_config)

    # Merge YAML config (engine-specific params).
    # ponytail: config.json is authoritative (SKILL.md), but this merge used
    # to run AFTER the JSON load and overwrite it, so editing config.json
    # silently did nothing for every h3_* key. JSON now wins; the YAML file
    # only fills gaps and warns on disagreement instead of quietly winning.
    try:
        yaml_cfg = yaml_config.load_config()
        engine_cfg = yaml_config.get_active_engine_config(yaml_cfg)
        _yaml_vals = {f"h3_{k}": v for k, v in engine_cfg.items()
                      if not str(k).startswith("_")}
        _yaml_vals["video_engine"] = engine_cfg["_engine"]
        _yaml_vals["quality"] = engine_cfg["_quality"]
        for _k, _yv in _yaml_vals.items():
            _in_json = _k in user_config
            _jv = user_config.get(_k)
            if _in_json and str(_jv) != str(_yv):
                print(f"  [CONFIG] {_k}: config.yaml={_yv!r} ignored — "
                      f"config.json={_jv!r} is authoritative", file=sys.stderr)
            elif not _in_json:
                defaults.setdefault(_k, _yv)
        defaults["_yaml_fallback"] = engine_cfg.get("_fallback", True)
    except Exception as e:
        print(f"  [CONFIG] YAML merge skipped: {e}", file=sys.stderr)

    # ponytail: a bad value falls back to the shipped default, never to
    # typ() — int() is 0 and float() is 0.0, which re-arms the seed
    # collision (face_check_retry_offset) and the heat guard (gpu_max_temp).
    _validate_config(defaults, _DEFAULTS)
    return defaults


# Shipped defaults, captured before user config / YAML override them.
# _validate_config falls back to these instead of typ() (0 / 0.0).
_DEFAULTS = {}


_CONFIG_SCHEMA = {
    # key: (type, min, max)  — None means no bound
    "llm_temperature": (float, 0.0, 2.0),
    "llm_seed": (int, 0, None),
    "image_cfg": (float, 0.0, 4.0),
    "image_sampler": (str, None, None),
    "still_encoder_device": (str, None, None),
    "image_scheduler": (str, None, None),
    "image_seed_base": (int, 0, 999999),
    "h3_steps": (int, 1, 100),
    "h3_frames": (int, 5, 362),
    "h3_fps": (int, 8, 60),
    "fps": (int, 8, 120),
    "scene_duration": (float, 1.0, 30.0),
    "voice_speed": (float, 0.5, 2.0),
    "music_volume": (float, 0.0, 1.0),
    "lufs_target": (float, -30.0, 0.0),
    "crossfade_video": (float, 0.0, 5.0),
    "echo_size": (int, 128, 2048),
    "echo_frames": (int, 8, 500),
    "echo_steps": (int, 1, 100),
    "echo_cfg": (float, 0.1, 20.0),
    "echo_fps": (int, 8, 60),
    "face_check_max_reframes": (int, 0, 12),
    "face_check_retry_offset": (int, 0, 999999),
    "sheet_anchor_denoise": (float, 0.0, 1.0),
    "lora_strength": (float, 0.0, 2.0),
    "gpu_max_temp": (int, 60, 105),
    "gpu_cooldown_temp": (int, 50, 100),
    "quality": (str, None, None),  # fast | final
}

# string keys whose valid values are a fixed set (bounds can't express this)
_CONFIG_ENUMS = {"quality": ("fast", "final")}


def _validate_config(cfg, fallback=None):
    """Coerce bad types and clamp out-of-range values. Logs warnings.

    `fallback` supplies the shipped default for an unparsable value; without
    it the old behaviour of typ() (0 / 0.0) applies, which silently disarms
    the heat guard and re-arms the documented seed collision.
    """
    fallback = fallback or {}
    for key, (typ, lo, hi) in _CONFIG_SCHEMA.items():
        if key not in cfg:
            continue
        val = cfg[key]
        try:
            coerced = typ(val)
            if isinstance(coerced, float) and not math.isfinite(coerced):
                raise ValueError("non-finite")
        except (ValueError, TypeError):
            default = fallback.get(key)
            try:
                coerced = typ(default) if default is not None else typ()
            except (ValueError, TypeError):
                coerced = typ()
            print(f"  [CONFIG] {key}={val!r} invalid, restoring default {coerced!r}", file=sys.stderr)
        if lo is not None and coerced < lo:
            print(f"  [CONFIG] {key}={coerced} below min {lo}, clamped", file=sys.stderr)
            coerced = lo
        if hi is not None and coerced > hi:
            print(f"  [CONFIG] {key}={coerced} above max {hi}, clamped", file=sys.stderr)
            coerced = hi
        # ponytail: (str, None, None) never fails to coerce, so `quality`
        # accepted "final " / "123" / "" silently and the tier resolved
        # elsewhere. Enum-validate the one unconstrained string.
        if key in _CONFIG_ENUMS and coerced not in _CONFIG_ENUMS[key]:
            good = fallback.get(key) or next(iter(_CONFIG_ENUMS[key]))
            print(f"  [CONFIG] {key}={coerced!r} not in {sorted(_CONFIG_ENUMS[key])}, "
                  f"restoring default {good!r}", file=sys.stderr)
            coerced = good
        cfg[key] = coerced


ANIMATION_STYLES = {
    "cinematic": {
        "label": "Cinematic anime",
        "still": "anime style, anime screenshot, anime key visual, official anime art",
        "motion": "anime style",
        "negative": "",
    },
    "retro-cel": {
        "label": "Retro 90s cel",
        "still": "retro 90s anime cel, vintage cel animation, visible film grain, muted jewel tones",
        "motion": "retro 90s anime cel animation",
        "negative": "modern glossy cgi, over-saturated digital colors",
    },
    "painterly": {
        "label": "Painterly light",
        "still": "painterly anime background art, luminous scenic lighting, detailed painted clouds and light rays",
        "motion": "painterly anime animation, luminous lighting",
        "negative": "flat vector look, harsh neon",
    },
    "gothic": {
        "label": "Dark gothic",
        "still": "dark gothic anime, moody chiaroscuro, deep shadows, candlelit warmth against cold fog",
        "motion": "dark gothic anime animation, moody atmosphere",
        "negative": "bright cheerful palette, pastel",
    },
    "noir": {
        "label": "Ink noir",
        "still": "high-contrast ink noir anime, heavy black ink shadows, restrained monochrome-tinted palette",
        "motion": "high-contrast ink noir animation",
        "negative": "colorful, pastel, low contrast",
    },
    "soft": {
        "label": "Soft watercolor",
        "still": "soft watercolor anime, gentle washes, delicate linework, airy daylight",
        "motion": "soft watercolor anime animation, gentle motion",
        "negative": "harsh contrast, heavy shadows",
    },
}


def _animation_style(scene):
    name = str((scene or {}).get("animation_style", "") or CONFIG.get("animation_style", "cinematic")).lower()
    return name if name in ANIMATION_STYLES else "cinematic"


def _visual_fingerprint(scene, still_path=None):
    fp = {"image_prompt": scene.get("image_prompt", ""),
          "animation_style": _animation_style(scene),
          "checkpoint": CONFIG.get("checkpoint", ""),
          "image_cfg": float(CONFIG.get("image_cfg", 6.0)),
          "seed_base": int(CONFIG.get("image_seed_base", 2000)),
          "framing": 2,
          "shot": [_shot_norm(scene), str(scene.get("angle", "")), str(scene.get("mood", ""))]}
    if still_path is not None:
        try:
            fp["still"] = _file_fingerprint(still_path)
        except OSError:
            pass
    return fp


def _still_cache_valid(still_path, scene, adopt=False):
    """True when the still on disk can be reused for this scene.

    ponytail: the PNG is the artefact and the sidecar is only a note recording
    which prompt/settings produced it. Treating a MISSING note as "invalid"
    meant one stray cleanup silently threw away every good still and forced a
    ~90 min re-render of byte-identical images, so an absent note now means
    "unverified".

    "Unverified" must NOT be laundered into "verified". The note records
    provenance, so synthesising one from the CURRENT scene asserts "this PNG
    came from this prompt" precisely when that is unknowable -- and it sticks:
    a still from an older prompt would then match forever, shipping one stale
    frame invisibly. So the note is only ever written by a caller that has
    DECIDED to use the file (adopt=True), never by the purge path, and the
    adoption is logged rather than silent.
    """
    p = Path(still_path)
    sidecar = p.with_suffix(".cache.json")
    if not sidecar.is_file():
        # A 0-byte or missing PNG is a half-written artefact, never a keeper.
        try:
            if p.stat().st_size <= 0:
                return False
        except OSError:
            return False
        if not adopt:
            return True
        try:
            sidecar.write_text(
                json.dumps(_visual_fingerprint(scene, still_path=p)),
                encoding="utf-8")
            log(f"  adopted still with no provenance record: {p.name}", 1)
        except OSError:
            pass
        return True
    try:
        return json.loads(sidecar.read_text(encoding="utf-8")) == _visual_fingerprint(scene, still_path=p)
    except (OSError, ValueError):
        return False


def _phash(path, size=8):
    """64-bit perceptual hash from a grayscale downscale. Returns int or None.

    sha256 fingerprints are byte-exact, so they cannot see that two DIFFERENT
    scene prompts produced the SAME picture — the "25 identical stills"
    failure class. A perceptual hash can. ponytail: 8x8 mean-dct-free variant
    (average hash) is ~10 lines and is enough to catch a collapsed render;
    swap in a real DCT pHash only if collisions become a problem.
    """
    try:
        import numpy as _np
        from PIL import Image
        with Image.open(path) as im:
            small = _np.asarray(im.convert("L").resize((size, size), Image.BILINEAR),
                                dtype=_np.float32)
        bits = (small > small.mean()).flatten()
        out = 0
        for b in bits:
            out = (out << 1) | int(b)
        return out
    except Exception:
        return None


def _phash_distance(a, b):
    """Hamming distance between two 64-bit hashes."""
    return bin((a ^ b) & 0xFFFFFFFFFFFFFFFF).count("1")


def still_luma(still_path):
    """Mean 0-255 luma of a still, or None if it cannot be read."""
    try:
        import numpy as _np
        from PIL import Image
        with Image.open(still_path) as im:
            g = im.convert("L").resize((128, 128), Image.BILINEAR)
            return float(_np.asarray(g, dtype=_np.float32).mean())
    except Exception:
        return None


def find_black_stills(scene_images, min_luma=3.0):
    """A-stills that came back effectively black.

    Found by a real ch900 render: 3 of 10 generated stills had mean luma
    0.09 / 0.36 / 2.70, and the "stills complete on disk" gate passed them
    because it only checked that the file EXISTS. H3 then animated scene 1
    from a pure black frame and hallucinated a malformed face out of nothing,
    which shipped. The VLM review that would have caught it was down and only
    warns, so nothing failed the render.

    Returns [(scene_number, luma), ...] below min_luma.
    """
    out = []
    for i, img in enumerate(scene_images):
        if not img or not Path(img).exists():
            continue
        l = still_luma(img)
        if l is not None and l < min_luma:
            out.append((i + 1, l))
    return out


def find_duplicate_stills(scene_images, threshold=4):
    """Pairs of near-identical stills across scenes in one episode.

    Returns [(scene_a, scene_b, distance), ...] with distance <= threshold.
    A 64-bit aHash has a random-pair distance of ~32, so <=4 means "the same
    picture", not "similar mood".
    """
    hashes = {}
    for i, img in enumerate(scene_images):
        if not img or not Path(img).exists():
            continue
        h = _phash(img)
        if h is not None:
            hashes[i] = h
    dupes = []
    keys = sorted(hashes)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            d = _phash_distance(hashes[keys[a]], hashes[keys[b]])
            if d <= threshold:
                dupes.append((keys[a] + 1, keys[b] + 1, d))
    return dupes


def clip_rgb_stats(video_path, samples=3, timeout=120):
    """Mean R/G/B/luma of a few frames spread through a clip.

    Reads raw rgb24 straight from ffmpeg — no temp PNGs, no exact-size
    guessing. Returns {"r","g","b","luma"} as 0..255 means, or None.

    Returns how many frames it ACTUALLY sampled in "frames": short clips
    cannot supply `samples` evenly-spaced frames, and silently averaging one
    frame instead of three would hand the grade loop a confident number
    built from almost no evidence.

    Known limit: 3 spot samples cannot see a ONE-frame flash. Use deflicker
    for temporal stability and treat this as an exposure/tint measure only.
    """
    try:
        import numpy as _np
    except Exception:
        return None
    try:
        _fps, dur = video_fps_duration(video_path)
        if not dur or dur <= 0:
            return None
        # step must not exceed the clip itself, or ffmpeg emits fewer frames
        # than asked for and we average a fraction of the evidence
        step = dur / float(max(1, samples))
        if step <= 0.05:
            return None
        proc = subprocess.run(
            [CONFIG["ffmpeg"], "-v", "error", "-i", str(video_path),
             "-vf", f"fps=1/{step:.4f},scale=32:32",
             "-frames:v", str(max(1, samples)),
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, timeout=timeout)
        raw = proc.stdout or b""
        if len(raw) < 3 * 32 * 32:
            return None
        frames = len(raw) // (3 * 32 * 32)
        arr = _np.frombuffer(raw[:frames * 3 * 32 * 32],
                            dtype=_np.uint8).reshape(-1, 3)
        means = arr.mean(axis=0)
        return {"r": float(means[0]), "g": float(means[1]), "b": float(means[2]),
                "luma": float(0.299 * means[0] + 0.587 * means[1] + 0.114 * means[2]),
                "frames": frames}
    except Exception:
        return None


def video_fps_duration(path, timeout=60):
    """(fps, duration) of a video, or (0, 0). One ffprobe call."""
    try:
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=avg_frame_rate:format=duration",
             "-of", "default=nw=1", str(path)],
            capture_output=True, text=True, timeout=timeout)
        if pr.returncode:
            return 0.0, 0.0
        fps, dur = 0.0, 0.0
        for line in (pr.stdout or "").splitlines():
            k, _, v = line.strip().partition("=")
            if k == "avg_frame_rate":
                n, _, d = v.partition("/")
                fps = (float(n) / float(d)) if float(d or 0) else 0.0
            elif k == "duration":
                dur = float(v or 0)
        return fps, dur
    except Exception:
        return 0.0, 0.0


def grade_consistency_filter(ref, cur, max_luma=0.42, max_gain=1.10):
    """ffmpeg filter nudging `cur` toward `ref`'s exposure/tint.

    Shot-to-shot exposure and tint jump is the most visible continuity
    defect and the pipeline had nothing for it: a grep for deflicker /
    colour-match across all 30 support modules returned zero hits.

    MEASURED on the 19 real H3 clips from the last render: luma ranged
    18.3..114.4 (spread 96/255) and r-b ranged -40..+70 (spread 110). So:

    - The correction is CAPPED at max_luma, not refused. A hard refusal
      above the cap did nothing useful — it skipped almost nothing, so the
      extreme clips got no correction at all while near ones got a full
      one. Capping gives every clip a bounded nudge and leaves the
      deliberate lighting (a fire scene brighter than a dark alley)
      recognisable.
    - Channel gains handle TINT ONLY, normalised to a mean of 1.0. eq
      already moves the level; a uniform gain would double-correct.
    - The caller passes an episode-median reference, not clip #1: one very
      dark or very bright shot should not define the look of all 19.

    Returns "" when the clips already agree.
    """
    if not ref or not cur:
        return ""
    d_luma = ref["luma"] - cur["luma"]
    parts = []
    want = d_luma / 255.0
    capped = False
    if abs(want) > max_luma:
        want = max_luma if want > 0 else -max_luma
        capped = True
    if abs(want) >= 0.002:
        parts.append(f"eq=brightness={want:.4f}")
    raw = {}
    for ch in ("r", "g", "b"):
        base = cur[ch]
        # floor at 1/max_gain rather than 1.0: a near-black channel must not
        # get gain 1.0 while the others are corrected, which rotates the hue
        # in proportion to how dark that channel happens to be
        raw[ch] = (min(max_gain, max(1.0 / max_gain, ref[ch] / base))
                   if base >= 1.0 else 1.0 / max_gain)
    mean_gain = sum(raw.values()) / 3.0
    gains = []
    for ch in ("r", "g", "b"):
        g = raw[ch] / mean_gain if mean_gain > 1e-6 else 1.0
        if abs(g - 1.0) > 0.005:
            gains.append(f"{ch}{ch}={g:.4f}")
    if gains:
        parts.append("colorchannelmixer=" + ":".join(gains))
    vf = ",".join(parts)
    return vf if vf else ""


def grade_reference_from(stats):
    """Episode reference look = the MEDIAN clip, not the first one.

    Measured across the 19 real clips, the first scene happened to be a
    mid-dark corridor and clip #21 was a fire at luma 114. Anchoring on
    clip #1 would drag the fire down to corridor level.
    """
    vals = [s for s in stats if s]
    if not vals:
        return None
    def med(ch):
        xs = sorted(s[ch] for s in vals)
        n = len(xs)
        return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2
    return {"r": med("r"), "g": med("g"), "b": med("b"), "luma": med("luma")}


def needs_interpolation(src, target_fps, tolerance=0.9):
    """True when a clip's MEASURED fps is materially below the timeline rate.

    The old gate compared the requested output fps against 20, so it never
    fired. The case that actually exists is a cached low-fps clip (the
    pre-enhance 12fps era the cache-condemnation path already looks for):
    those get promoted onto a 24fps timeline and judder.
    """
    fps, _dur = video_fps_duration(src)
    return 0 < fps < target_fps * tolerance


def _apply_clip_grade(src, dst, filter_chain, out_w, out_h, timeout=300,
                      target_fps=None):
    """Scale + (optional) grade + deflicker -> h264. Shared by the H3 path.

    When target_fps is given and the source is materially below it, the
    output is resampled to the timeline rate with `-r`. Be clear about what
    that is: a FRAME-RATE CONVERSION that duplicates frames, not optical
    flow. It removes the timebase mismatch on a cached low-fps clip but it
    does NOT synthesise intermediate motion — a 12fps source promoted this
    way still shows each frame twice. Real interpolation needs the RIFE
    enhancer (rife_double), which only runs on the frame-sequence path.
    """
    vf = f"scale={out_w}:{out_h}"
    if filter_chain:
        vf = f"{vf},{filter_chain}"
    if CONFIG.get("clip_deflicker", True):
        # one frame of temporal averaging; kills the per-frame luminance
        # shimmer diffusion models produce without smearing motion
        vf = f"{vf},deflicker=size=5:mode=am"
    cmd = [CONFIG["ffmpeg"], "-y", "-i", str(src), "-vf", vf]
    if target_fps:
        src_fps, _ = video_fps_duration(src)
        if 0 < src_fps < target_fps * 0.9:
            cmd += ["-r", str(target_fps)]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", str(dst)]
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    return proc.returncode == 0 and Path(dst).exists()


def _tint_error(ref, cur):
    """Mean absolute per-channel difference, 0..255. The number a grade is
    actually trying to reduce — luma and tint are corrected separately."""
    if not ref or not cur:
        return 0.0
    return sum(abs(ref[c] - cur[c]) for c in ("r", "g", "b")) / 3.0


def grade_clip_to_reference(src, dst, ref, out_w, out_h, max_passes=2,
                            target_fps=None, converge=3.0):
    """Grade `src` onto `ref`'s exposure/tint, measuring after each pass.

    Closed loop, not a prediction. Building one filter from the measured
    delta and trusting it is not reliable enough: a tint correction also
    shifts luma (the gains are normalised to an arithmetic mean of 1.0, not
    a luma-weighted one), so a single predicted pass lands a few units off.
    So apply, re-measure the OUTPUT, and correct the residual once more.

    Returns (ok, filter_string, passes, tint_error_after). filter_string is
    "" when the clip already matched and no pass was needed.
    """
    if not ref:
        return (_apply_clip_grade(src, dst, "", out_w, out_h,
                                  target_fps=target_fps), "", 0, 0.0)
    chain, cur_src, passes, created = [], Path(src), 0, []
    for attempt in range(1, max(1, max_passes) + 1):
        cur = clip_rgb_stats(cur_src)
        if cur is None:
            break
        vf = grade_consistency_filter(ref, cur)
        if not vf:
            break
        last = attempt >= max_passes
        target = Path(dst) if last else Path(dst).with_name(
            Path(dst).stem + f".g{attempt}.mp4")
        if not last:
            created.append(target)
        if not _apply_clip_grade(cur_src, target, vf, out_w, out_h,
                                 target_fps=target_fps):
            target.unlink(missing_ok=True)
            _drop(created)
            return False, ",".join(chain), passes, 0.0
        chain.append(vf)
        passes = attempt
        cur_src = target
        if last:
            break
        after = clip_rgb_stats(target)
        if after is None or _tint_error(ref, after) <= converge:
            # Converged. RENAME rather than re-encode: deflicker is a
            # temporal filter, so a second pass through it is neither free
            # nor idempotent — this halved the encode count per clip.
            target.replace(dst)
            cur_src = Path(dst)
            break
        # The correction is capped, so a clip further than the cap from the
        # reference can never converge. A second pass would stack another
        # capped nudge and flatten deliberate lighting (a fire scene pulled
        # down to a dark alley). Stop at one.
        if abs(ref["luma"] - cur["luma"]) > 255.0 * 0.42:
            break
    # Promote the last intermediate when we stopped short of a final pass
    # (cur is None, refused, or nothing to do) — one plain encode, no grade.
    if cur_src != Path(dst):
        ok = _apply_clip_grade(cur_src, dst, "", out_w, out_h,
                               target_fps=target_fps)
    else:
        ok = Path(dst).exists()
    _drop(created)
    if not ok:
        # ffmpeg leaves a partial file on failure; never let it reach the
        # timeline (it would die at validate_media after all the GPU work).
        Path(dst).unlink(missing_ok=True)
        return False, ",".join(chain), passes, 0.0
    final = clip_rgb_stats(dst)
    return True, ",".join(chain), passes, (
        round(_tint_error(ref, final), 1) if final else 0.0)


def _drop(paths):
    """Unlink only the files this function created. A directory-wide
    `<stem>.g*.mp4` glob would happily delete an unrelated
    `scene_07.gallery.mp4` sitting next to it."""
    for p in paths:
        try:
            Path(p).unlink(missing_ok=True)
        except OSError:
            pass


def _newest(paths):
    """Most recently written path. Filenames end in uuid4().hex, so
    sorted()[-1] is a random pick, not the newest — sort by mtime instead.
    Ties (same mtime) fall back to name so the choice is still deterministic.
    """
    items = [Path(p) for p in paths]
    if not items:
        return None
    try:
        return str(max(items, key=lambda p: (p.stat().st_mtime_ns, p.name)))
    except OSError:
        return str(max(items, key=lambda p: p.name))


CONFIG = load_config()


# --- Studio Rules (rules/*.md — every render loads + adheres) ---------
def load_rules():
    """Read the codex. Returns {name: text}. Missing dir = empty (warned)."""
    rd = ROOT / "rules"
    out = {}
    try:
        for p in sorted(rd.glob("*.md")):
            out[p.stem] = p.read_text(encoding="utf-8")
    except Exception:
        pass
    return out


RULES = load_rules()
RULES_VERSION = "rules:" + str(len(RULES))


def rules_adherence(scenes):
    """Non-blocking checklist: log OK/GAP per area so drift is visible."""
    try:
        cast = sorted({c.lower().replace(" ", "_")
                       for s in (scenes or []) for c in s.get("characters", [])})
        mus = list(Path(CONFIG.get("music_dir", "")).glob("*.mp3")) if Path(
            CONFIG.get("music_dir", "")).exists() else []
        log(f"  [RULES {RULES_VERSION}] codex areas: {sorted(RULES.keys())}", 2)
        log(f"  [RULES] music bed: {'OK (' + mus[0].name + ')' if mus else 'GAP — silent tails by design'}", 2)
        for c in cast:
            sheet = (ROOT / "characters" / "sheets" / f"{c}_sheet.png").exists()
            loras = [f.name for _d in _comfy_dirs("models") if (_d / "loras").exists()
                     for f in (_d / "loras").glob(f"{c}*.safetensors")]
            log(f"  [RULES] {c}: sheet={'OK' if sheet else 'GAP'} "
                f"lora={'OK (' + loras[0] + ')' if loras else '—'}", 2)
    except Exception as e:
        log(f"  [RULES] adherence check skipped ({e})", 2)


PHASE_RULES = {
    "ops": ("ops", "one engine at a time, heat guard, services up"),
    "script": ("script", "uncensored, JSON-only, guards + diversity enforced on cached loads"),
    "sheets": ("characters", "6 views, fullbody-first anchor, bible-required"),
    "images": ("images", "shot-aware framing (no torso), euler/simple CFG 1 (flow-match), sheet anchor, grade-once"),
    "clips": ("motion", "H3 Ref2VA int8, turbo LoRA, res_multistep/simple 20 steps, prompt describes scene + identity, 24fps"),
    "voice": ("voice", "Qwen3-TTS user-clone, sidecar-fresh, -50dB trim, stereo master"),
    "lips": ("lipsync", "close-up only, 24fps echo, fail-mark fast"),
    "assembly": ("assembly", "no bridges, stereo, ducked normalize=0 mix, post-music norm, -14 LUFS TP-2.0, receipt"),
    "qa": ("qa", "voice assert, sync gate (deletes on fail), VLM issues cap, ledger+receipt"),
}


def require_phase(name, checks=()):
    """Per-phase rules gate: log the codex section, then assert prerequisites.

    Fail-loud (RuntimeError) — a gate trip aborts before GPU spend, and the
    dashboard records the crash. This is how renders 'review best practices
    and follow them through' before each step.
    """
    sec, gist = PHASE_RULES.get(name, (name, ""))
    log(f"  [RULES] phase {name} ← rules/{sec}.md: {gist}", 2)
    for label, ok in checks:
        if not ok:
            raise RuntimeError(f"Rule gate failed at phase {name}: {label}")
        log(f"  [RULES] gate OK: {label}", 2)

def _comfy_wait(prompt_id, tries, delay, label):
    """Poll /history until the job lands. Returns the history entry or None.

    One implementation for all four ComfyUI poll loops. The old inline
    version did `except Exception: continue` on a loop of 240 x 5s, and
    http_get itself retries 3x with 5s sleeps — so a ComfyUI restart
    mid-render cost ~80 minutes of silent spinning per clip and then
    returned None, which surfaced much later as a missing-clip gate. Now
    N consecutive connection failures abort immediately with the reason.
    """
    unreachable = 0
    for _ in range(tries):
        time.sleep(delay)
        try:
            history = http_get(f"{CONFIG['comfyui_url']}/history/{prompt_id}", timeout=10)
        except Exception as e:
            unreachable += 1
            # 3 in a row = ComfyUI is down, not "busy". Fail fast.
            if unreachable >= 3:
                raise ComfyUIError(
                    0, f"{label}: ComfyUI unreachable after 3 attempts "
                       f"({e}) — job {prompt_id} abandoned")
            continue
        unreachable = 0
        if prompt_id in history:
            return history[prompt_id]
    return None


def _comfy_output_filename(entry):
    """First media filename in a /history entry, or None."""
    for out in (entry or {}).get("outputs", {}).values():
        for key in ("gifs", "videos", "images"):
            if out.get(key):
                name = out[key][0].get("filename")
                if name:
                    return name
    return None


# --- HTTP Helpers --------------------------------------------------
def http_get(url, timeout=30):
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url)
            resp = urllib.request.urlopen(req, timeout=timeout)
            return loads_json(resp.read().decode("utf-8"))
        # http.client.IncompleteRead is NOT an OSError, so a body truncated in
        # transit used to escape all three attempts -- most likely on the
        # multi-MB /object_info GET. CPython closes resp at return, so only
        # the retry tuple was worth changing here.
        except (ConnectionResetError, urllib.error.URLError, TimeoutError,
                OSError, http.client.HTTPException) as e:
            last = e
            if attempt < 2:
                time.sleep(5)
    raise last


class ComfyUIError(Exception):
    """ComfyUI /prompt rejection with server-side validation details."""
    def __init__(self, code, body):
        self.code = code
        self.body = body
        super().__init__(f"ComfyUI HTTP {code}: {body[:800]}")


def http_post_json(url, payload, timeout=60):
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url, data=body,
                headers={"Content-Type": "application/json"}, method="POST")
            resp = urllib.request.urlopen(req, timeout=timeout)
            return loads_json(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                detail = e.read().decode("utf-8", errors="replace")
            except Exception:
                detail = ""
            try:
                node_errs = loads_json(detail).get("node_errors", {})
            except Exception:
                node_errs = {}
            log(f"  [ComfyUI {e.code}] {json.dumps(node_errs)[:500]}")
            raise ComfyUIError(e.code, detail)
        except (ConnectionResetError, urllib.error.URLError, TimeoutError, OSError) as e:
            if attempt < 2:
                time.sleep(5)
            else:
                raise

def _llm_base():
    return (CONFIG.get("llm_url") or CONFIG.get("ollama_url")
            or "http://127.0.0.1:8080").rstrip("/")


def _llm_model():
    return CONFIG.get("llm_model") or CONFIG.get("ollama_model") or ""


def llm_health(timeout=5):
    """True when the OpenAI-compatible LLM server answers."""
    try:
        r = http_get(f"{_llm_base()}/v1/models", timeout=timeout)
        return bool(r and (r.get("data") or r.get("object") == "list"))
    except Exception:
        return False


def llm_chat(messages, timeout=300, temperature=None, seed=None, max_tokens=4096):
    """Chat completion via OpenAI-compatible API (llama-server).

    Returns the assistant text (raises on HTTP/parse failure).
    """
    payload = {
        "messages": messages,
        "temperature": (float(CONFIG.get("llm_temperature",
                                        CONFIG.get("ollama_temperature", 0.2)))
                        if temperature is None else float(temperature)),
        "stream": False,
    }
    if _llm_model():
        payload["model"] = _llm_model()
    _seed = int(CONFIG.get("llm_seed", CONFIG.get("ollama_seed", 42))) if seed is None else int(seed)
    if _seed:
        payload["seed"] = _seed
    if max_tokens:
        payload["max_tokens"] = int(max_tokens)
    result = http_post_json(f"{_llm_base()}/v1/chat/completions", payload, timeout=timeout)
    try:
        return result["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError(f"Unexpected chat response shape: {str(result)[:200]}") from e

# --- Logging + Live Progress ---------------------------------------
LIVE_PROGRESS = ROOT / "progress_live.json"
STOP_FILE = ROOT / "stop.requested"
RENDER_PID = ROOT / "render.pid"
_RUN_T0 = {"t": 0.0}
_PHASE_T0 = {}
_PROGRESS_OWNER = None
_PROGRESS_LOCK = threading.Lock()
_RENDER_LOCK = threading.Lock()
TIME_BUDGET_S = 5400  # ponytail: full episode must land inside ~90 min
# Params evolve_quality() may auto-apply. GPU-spend knobs stay here ONLY if
# a render measures them as having an effect; an inert knob in a closed loop
# oscillates and burns a full render per cycle. bright_boost was here and was
# removed — it was a prompt prefix Qwen-Image ignored (see evolve_quality).
AUTO_ALLOWLIST = ("image_steps",)


def note_phase(name):
    now = time.time()
    if name not in _PHASE_T0:
        _PHASE_T0[name] = now
    if len(_PHASE_T0) > 1:
        keys = list(_PHASE_T0.keys())
        prev = keys[-2]
        dur = now - _PHASE_T0[prev]
        try:
            pl = ROOT / "perf_log.json"
            hist = json.loads(pl.read_text(encoding="utf-8")) if pl.exists() else []
            hist.append({"phase": prev, "seconds": round(dur, 1),
                         "at": time.strftime("%Y-%m-%d %H:%M")})
            pl.write_text(json.dumps(hist[-200:]), encoding="utf-8")
        except Exception:
            pass


def over_budget():
    return _RUN_T0["t"] and (time.time() - _RUN_T0["t"]) > TIME_BUDGET_S


# Lazy selectors — created on first use so they never block if
# the LLM server is down; each call is fire-and-forget with a fallback.
_sel_lock = threading.Lock()

def _reference_selector():
    with _sel_lock:
        if not hasattr(_reference_selector, "_inst"):
            _reference_selector._inst = ReferenceImageSelector(
                _llm_base(), _pick_vlm() or _llm_model())
        return _reference_selector._inst


def _best_image_selector():
    with _sel_lock:
        if not hasattr(_best_image_selector, "_inst"):
            _best_image_selector._inst = BestImageSelector(
                _llm_base(), _pick_vlm() or _llm_model())
        return _best_image_selector._inst


def should_stop():
    return STOP_FILE.exists()


def _keep_awake_on():
    """Block OS sleep/display-off during rendering. Windows-only, no-op elsewhere."""
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
    except Exception:
        pass


def _keep_awake_off():
    """Release the sleep block (allows sleep while cooling / after render)."""
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    except Exception:
        pass


def _write_pid():
    RENDER_PID.write_text(str(os.getpid()), encoding="ascii")


def _owns_progress():
    return _PROGRESS_OWNER == (os.getpid(), threading.get_ident())


def _clear_pid():
    if not _owns_progress():
        return
    try:
        if RENDER_PID.read_text().strip() == str(os.getpid()):
            RENDER_PID.unlink()
    except FileNotFoundError:
        pass


def render_alive() -> bool:
    """True if a render looks live. Errs alive — a false negative makes
    the supervisor restart services mid-GPU-run. Checks render.pid, the
    render.lock holder, then a fresh non-terminal progress heartbeat."""
    from json_util import pid_alive
    for path in (RENDER_PID, ROOT / "render.lock"):
        try:
            txt = path.read_text().strip()
            if txt and pid_alive(int(txt)):
                return True
        except Exception:
            pass
    try:
        pl = json.loads(LIVE_PROGRESS.read_text(encoding="utf-8"))
        if (pl.get("phase") not in (None, "idle", "done", "error", "stopped")
                and time.time() - float(pl.get("heartbeat", 0)) < 20 * 60):
            return True
    except Exception:
        pass
    return False


def _atomic_write_json(path, data, **dump_kw):
    path = Path(path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as f:
            tmp = Path(f.name)
            json.dump(data, f, **dump_kw)
        for _attempt in range(3):
            try:
                tmp.replace(path)
                break
            except PermissionError:
                time.sleep(0.1)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _read_progress():
    try:
        return json.loads(LIVE_PROGRESS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def log(msg, indent=0):
    print("  " * indent + msg)
    if not _owns_progress():
        return
    try:
        with _PROGRESS_LOCK:
            lp = _read_progress()
            lp.setdefault("log", []).append(f"{time.strftime('%H:%M:%S')} {msg}")
            lp["log"] = lp["log"][-200:]
            _atomic_write_json(LIVE_PROGRESS, lp)
    except Exception as e:
        print(f"  [WARN] progress log failed: {e}", file=sys.stderr)


def set_progress(phase, current=0, total=0, detail=""):
    if not _owns_progress():
        return
    try:
        with _PROGRESS_LOCK:
            now = time.time()
            pct = round(100 * current / total, 1) if total else 0.0
            elapsed = round(now - _RUN_T0["t"], 1) if _RUN_T0["t"] else 0.0
            eta = ""
            if current and total and current < total and elapsed:
                left = elapsed / current * (total - current)
                eta = f"{int(left // 60)}m {int(left % 60)}s"
            _atomic_write_json(LIVE_PROGRESS,
                               {"phase": phase, "current": current, "total": total,
                                "percent": pct, "detail": detail,
                                "elapsed_s": elapsed, "eta": eta,
                                "updated": time.strftime("%H:%M:%S"),
                                "heartbeat": now,
                                "log": _read_progress().get("log", [])})
    except Exception as e:
        print(f"  [WARN] progress update failed: {e}", file=sys.stderr)

# --- Service Checks + Failure Catalog ------------------------------
FAILURE_MODES = {
    # id: (description, recovery hint)
    "llm_down": ("LLM server not responding", "launch: llama-server on :8080"),
    "llm_model_missing": ("Configured LLM model file missing", "recover the GGUF into llama-server/models"),
    "comfyui_down": ("ComfyUI not responding", "launch Comfy Desktop backend"),
    "comfyui_400": ("ComfyUI rejected workflow (bad node/input)", "see node_errors, retry degraded"),
    "comfyui_oom": ("ComfyUI out of memory", "halve frames/steps, retry"),
    "tts_down": ("Qwen3-TTS server not responding", "run cosy-server/server.py"),
    "stale_cache": ("Cached file older than its source", "delete cache, regenerate"),
    "missing_output": ("Expected output file absent after success", "retry once, then fail loud"),
    "disk_full": ("Output disk nearly full", "free space before rendering"),
}


def _launch_detached(cmd, cwd=None):
    try:
        if os.name == "nt":
            proc = subprocess.Popen(cmd, cwd=cwd,
                             creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
                             close_fds=True)
        else:
            proc = subprocess.Popen(cmd, cwd=cwd, start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return proc
    except Exception as e:
        log(f"  [WARN] Auto-launch failed ({e}), start manually")
        return None


def _llm_launch_cmd(vision=False):
    exe = Path(CONFIG.get("llm_exe", _home("llama-server", "llama-cpp", "llama-server.exe")))
    if vision:
        model = Path(CONFIG.get("llm_vlm_gguf", _home("llama-server", "models", "Qwen3VL-8B-Instruct-Q4_K_M.gguf")))
        mmproj = Path(CONFIG.get("llm_vlm_mmproj", _home("llama-server", "models", "mmproj-Qwen3VL-8B-Instruct-F16.gguf")))
        # VRAM budget (16GB): VLM ~4.8GB GPU + Qwen-Image-2.1 GGUF + TTS 3.5GB.
        # Partial offload keeps grading co-resident with Comfy; lower -ngl on OOM.
        # --image-min-tokens 1024: the loader warns Qwen-VL "requires at minimum
        # 1024 image tokens to function correctly on grounding tasks"
        # (llama.cpp issue 16842). Without it the grader sees a low-res crop
        # and misses defects it is supposed to catch.
        # ctx 4096, not 2048: the clip-vs-still check sends BOTH images, and
        # 2 x 1024 image tokens does not fit 2048 — it came back as a bare
        # HTTP 400 with no usable message.
        return [str(exe), "--model", str(model), "--mmproj", str(mmproj),
                "--port", "8080", "--host", "127.0.0.1", "-ngl", "24",
                "--ctx-size", "4096", "-ctk", "q8_0", "-ctv", "q8_0",
                "--image-min-tokens", "1024"]
    model = Path(CONFIG.get("llm_gguf", _home("llama-server", "models", "gemma-4-26B-A4B-it-ultra-uncensored-heretic.i1-IQ4_XS.gguf")))
    # --reasoning off: guards the hybrid-reasoning failure mode where the model
    # spends the whole token budget in reasoning_content and returns content="",
    # so every script/scene generation would have received empty text. Qwen3
    # needed it; Gemma-4 defaults enable_thinking to false in its own template,
    # so this is belt-and-braces now. See rules/script.md.
    #
    # ctx 32768, not 8192: scene_target_count returns up to 30 scenes and a
    # 25-scene chapter needs ~4300 completion tokens, so 8192 ctx left 4552 for
    # a 3640-token prompt and the JSON truncated mid-array (finish_reason
    # "length" -> unparseable -> 3x retry -> abort). Gemma-4-26B-A4B keeps
    # long-range KV on only 5 of 30 layers and llama.cpp puts the whole KV
    # cache in SYSTEM RAM, not VRAM, so context costs RAM (~1.1 GiB at 32k),
    # not the 12.96 GB of weights that actually fill the 16 GB card. Measured
    # free: no speed cost (9-scene probe ~192 s at 32k vs ~225 s at 8k).
    # Trained max is 262144; raise llm_ctx if chapters get bigger.
    #
    # --parallel 1 is load-bearing, not a tuning knob: llama-server splits
    # --ctx-size across slots, so the default 4 slots gave each one only
    # 32768/4 = 8192. A 3640-token script prompt then had 4552 left, and the
    # response was cut mid-array with finish_reason "length" — which reads
    # exactly like a max_tokens cap but is not one. The pipeline is strictly
    # one request at a time, so give the single slot the whole window.
    return [str(exe), "--model", str(model), "--port", "8080",
            "--host", "127.0.0.1", "-ngl", "99", "--parallel", "1",
            "--ctx-size", str(int(CONFIG.get("llm_ctx", 32768))),
            "-ctk", "q8_0", "-ctv", "q8_0",
            "--reasoning", "off", "--reasoning-budget", "0"]


_svc_cache_ep = {"ts": 0.0, "data": None}

# P3 ops: launch paths overridable via config/env (hardcoded = this machine
# only). Module level, not local to ensure_services(): start_tts_server()
# needs the same pair, and a launcher that cannot see its own paths is how
# ensure_tts() ended up being mistaken for one.
COMFY_EXE = Path(CONFIG.get(
    "comfy_exe",
    _home("AppData", "Local", "Programs", "Comfy Desktop", "Comfy Desktop.exe")))
TTS_SERVER = ROOT / "cosy-server" / "server.py"
TTS_PYTHON = Path(sys.executable)


def ensure_services(auto_start=True, wait_s=180):
    """Check services, auto-start missing ones, re-check. Returns (ok, status)."""
    # ponytail: 2s cache avoids hammering 3x 5s-blocking HTTP calls on
    # repeated dashboard polls / supervisor checks. Cache is module-level
    # so pipeline_server.py async checks and supervisor sync checks share it.
    now = time.time()
    if auto_start is False and _svc_cache_ep["data"] is not None and now - _svc_cache_ep["ts"] < 2.0:
        return _svc_cache_ep["data"]

    def _check():
        s = {"llm": False, "comfyui": False, "tts": False}
        try:
            if llm_health(timeout=5):
                s["llm"] = True
        except Exception:
            pass
        try:
            http_get(f"{CONFIG['comfyui_url']}/system_stats", timeout=5)
            s["comfyui"] = True
        except Exception:
            pass
        try:
            tts_url = CONFIG.get("tts_url", "http://localhost:5003")
            r = http_get(f"{tts_url}/health", timeout=5)
            # ponytail: gate on loaded, not just listening. During the ~3GB
            # preload window status is ok but synthesis would wedge behind
            # the load — wait it out (deadline loop) instead of failing late.
            s["tts"] = bool(r and r.get("status") == "ok" and r.get("loaded", False))
        except Exception:
            pass
        return s

    status = _check()
    if all(status.values()) or not auto_start:
        for k, v in status.items():
            log(f"[{'OK' if v else 'FAIL'}] {k}")
        result = (all(status.values()), status)
        if auto_start is False:
            _svc_cache_ep.update(ts=time.time(), data=result)
        return result

    if not status["llm"]:
        log("[FAIL] llm_down, auto-starting...")
        _launch_detached(_llm_launch_cmd())
    if not status["comfyui"]:
        log("[FAIL] comfyui_down, auto-starting...")
        try:
            if COMFY_EXE.exists() and os.name == "nt":
                os.startfile(str(COMFY_EXE))
        except Exception as e:
            log(f"  [WARN] Comfy launch failed: {e}")
    if not status["tts"]:
        log("[FAIL] tts_down, auto-starting...")
        if TTS_SERVER.exists() and TTS_PYTHON.exists():
            _launch_detached([str(TTS_PYTHON), str(TTS_SERVER)], cwd=str(TTS_SERVER.parent))

    deadline = time.time() + wait_s
    while time.time() < deadline:
        time.sleep(10)
        status = _check()
        if all(status.values()):
            break
    for k, v in status.items():
        log(f"[{'OK' if v else 'FAIL'}] {k}")
    missing = [k for k, v in status.items() if not v]
    if missing:
        log(f"Unrecovered modes: {missing} "
            f"({'; '.join(FAILURE_MODES.get(m + '_down', ('?', '?'))[1] for m in missing)})")
    result = (all(status.values()), status)
    _svc_cache_ep.update(ts=time.time(), data=result)
    return result


def check_services():
    ok, _ = ensure_services(auto_start=False)
    return ok


PREFLIGHT_TRIAGE_S = 7 * 24 * 3600  # unresolved criticals older than this
LAST_PREFLIGHT_PROBLEMS = []       # set by preflight(); read by the API

# Zero-shot voice-clone reference specs (Qwen3-TTS family).
# 6s is the hard floor below which the speaker embedding is underspecified;
# 10-20s is the recommended band, 30-60s the quality ceiling.
VOICE_REF_MIN_S = 6.0
VOICE_REF_MAX_S = 60.0
VOICE_REF_MIN_PEAK_DB = -40.0     # a silent ref clones as a silent/muddy voice
VOICE_REF_TARGET_PEAK_DB = -3.0


def voice_ref_problems(wav_path):
    """Validate a TTS reference clip. Returns a list of human-readable
    problems — empty means usable. Never raises.

    Uses ffprobe (duration) + ffmpeg volumedetect (level), both of which
    the pipeline already depends on, so this costs no new dependency and no
    GPU.
    """
    out = []
    wav = Path(wav_path)
    try:
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(wav)],
            capture_output=True, text=True, timeout=30)
        dur = float(((pr.stdout or "").strip().splitlines() or ["0"])[0] or 0)
    except Exception as e:
        return [f"could not read {wav.name} ({e})"]
    if not dur:
        return [f"{wav.name} has no readable duration — is it a valid WAV?"]
    if dur < VOICE_REF_MIN_S:
        out.append(f"{wav.name} is {dur:.1f}s, under the {VOICE_REF_MIN_S:g}s "
                   f"minimum for a usable clone — re-record 10-20s of clean speech")
    elif dur > VOICE_REF_MAX_S:
        out.append(f"{wav.name} is {dur:.0f}s, over the {VOICE_REF_MAX_S:g}s "
                   f"practical maximum — trim to 10-30s")
    try:
        vd = subprocess.run(
            [CONFIG["ffmpeg"], "-hide_banner", "-nostats", "-i", str(wav),
             "-af", "volumedetect", "-f", "null", "-"],
            capture_output=True, text=True, timeout=60)
        m = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?) dB", vd.stderr or "")
        if m is None:
            out.append(f"{wav.name} level could not be measured")
        else:
            peak = float(m.group(1))
            if peak <= -60.0:
                out.append(f"{wav.name} is silent (peak {peak:.0f} dB) — "
                           f"the cloned voice would be mute")
            elif peak < VOICE_REF_MIN_PEAK_DB:
                out.append(f"{wav.name} is very quiet (peak {peak:.0f} dB) — "
                           f"re-record; aim for ~{VOICE_REF_TARGET_PEAK_DB:g} dB")
    except Exception as e:
        out.append(f"{wav.name} level check failed ({e})")
    return out


def preflight(chapter_num):
    """Detect failure modes before burning GPU time. Returns True if clear.

    Problems are also stashed in LAST_PREFLIGHT_PROBLEMS so the dashboard
    can name the actual blocker instead of "see the log".
    """
    global LAST_PREFLIGHT_PROBLEMS
    problems = []
    for _d in (CONFIG.get("music_dir", ""), CONFIG.get("sfx_dir", ""), CONFIG.get("output_dir", "")):
        try:
            if _d:
                Path(_d).mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
    chapters = list(Path(CONFIG["chapters_dir"]).glob("*.txt"))
    if not chapters:
        problems.append("no chapters found")
    if str(CONFIG.get("animation_style", "cinematic")).lower() not in ANIMATION_STYLES:
        problems.append(f"unknown animation_style {CONFIG.get('animation_style')} "
                        f"(options: {', '.join(sorted(ANIMATION_STYLES))})")
    engine = str(CONFIG.get("video_engine", "h3")).lower()
    # ponytail: key -> candidate model subdirs (H3 DiT int8 in
    # diffusion_models, TE in text_encoders, VAE in vae, LoRAs in loras).
    wanted = {"checkpoint": ("diffusion_models",),
              "qwen_text_encoder": ("text_encoders",),
              "qwen_vae": ("vae",),
              "h3_checkpoint": ("diffusion_models",),
              "h3_text_encoder": ("text_encoders",),
              "h3_vae": ("vae",),
              "h3_audio_vae": ("vae",),
              "h3_turbo_lora": ("loras",)}
    _mroots = [Path(_home("AppData", "Local", "Comfy-Desktop", "ComfyUI-Shared", "models")),
               Path(_home("AppData", "Local", "Comfy-Desktop", "ComfyUI-Installs", "Sinner's World", "ComfyUI", "models"))]
    # Fail loud on a missing model file as well as a missing root. The old
    # code appended the problem AND set models_ok=False, then returned False
    # on `problems` — so the warn-and-continue branch below was unreachable
    # and its comment described behaviour that did not exist. There are no
    # working fallbacks for a missing weight file; say so and stop.
    if not any(r.exists() for r in _mroots):
        problems.append("no ComfyUI model root exists — update paths for this machine")
    for key, subs in wanted.items():
        name = CONFIG.get(key)
        if not name:
            continue
        if "h3" in key and engine != "h3":
            continue
        if not any((r / sub / name).exists() for r in _mroots for sub in subs):
            problems.append(f"model missing: {name} in {subs} — install or fix config (engine={engine})")
    try:
        free_gb = shutil.disk_usage(CONFIG["output_dir"]).free / 1e9
        if free_gb < 10:
            problems.append(f"disk_full ({free_gb:.1f}GB free)")
    except Exception as e:
        # Fail closed: not knowing the free space is not the same as having
        # space. A full disk surfaces as a 40-minute GPU render that dies at
        # the mux step.
        problems.append(f"cannot stat output_dir for free space: {e}")
    # Ledger triage gate. Two defects fixed here:
    #  1. a corrupt issues.json used to fall through the bare except and skip
    #     the gate entirely (fail-open on the one file that blocks renders);
    #  2. it had no triage window, so a crash from last month blocked
    #     every render forever. Matches pipeline/preflight.py's 7-day rule.
    _ledger = ROOT / "issues.json"
    try:
        with open(_ledger, encoding="utf-8") as f:
            _led = json.load(f)
    except FileNotFoundError:
        _led = []
    except (OSError, ValueError) as e:
        problems.append(f"issues.json unreadable ({e}) — fix or delete it to render")
        _led = []
    if _led:
        try:
            from supervisor import parse_ts
        except Exception:
            parse_ts = None
        now = time.time()
        _open = []
        for e in _led:
            if not isinstance(e, dict) or e.get("severity") != "critical" or e.get("resolved"):
                continue
            ts = parse_ts(e.get("ts")) if parse_ts else None
            if ts is not None and now - ts > PREFLIGHT_TRIAGE_S:
                continue  # already triaged by age
            _open.append(e)
        if _open:
            problems.append(
                f"{len(_open)} unresolved CRITICAL in issues.json — "
                + f"resolve via /api/issues/resolve, or auto-clears after "
                  f"{PREFLIGHT_TRIAGE_S // 86400}d: "
                + "; ".join(str(e.get("symptom", "?"))[:80] for e in _open[:3]))
    vref = Path(ROOT / "cosy-server" / "ref.json")
    # ponytail: single-engine pipeline — the user-voice ref must be usable
    # before GPU spend (no voice = no episode, fail here not at scene 1).
    #
    # Validate the file the TTS SERVER actually loads, not just ref.json's
    # copy of it: server.py hardcodes REF_WAV and reports the real path on
    # /health as "reference". Gating ref.json alone gave false assurance —
    # it validated a 25s wav while the server was synthesising from a
    # different (41s) file.
    _served = None
    try:
        # http_get returns the parsed body, NOT (code, body) — unpacking it
        # into two names silently "worked" by yielding the dict's KEYS.
        _health = http_get(f"{CONFIG.get('tts_url', 'http://localhost:5003')}/health",
                           timeout=5)
        if isinstance(_health, dict) and _health.get("reference"):
            _served = Path(_health["reference"])
    except Exception:
        _served = None
    try:
        with open(vref, encoding="utf-8") as f:
            _rj = json.load(f)
        _wav = Path(_rj.get("wav", ""))
        if not _wav.exists():
            problems.append(f"bad user voice ref: {vref} (wav does not exist: {_wav})")
        if not str(_rj.get("text", "")).strip() and _served is None:
            problems.append(f"user voice ref text missing in {vref}")
        # Existence is not quality. XTTS zero-shot cloning is specified for
        # 6-30s of clean speech; a 1.5s or silent reference passes a bare
        # exists() and poisons the cloned voice for the WHOLE episode —
        # discovered only after every still and clip has been paid for.
        # Gate duration and level now, for free.
        # ponytail: build the list explicitly. The previous form was a
        # 2-tuple whose FIRST element was `()` when /health was unreachable,
        # so the loop raised "not enough values to unpack" and the bare
        # except below reported it as "missing user voice ref" — the gate
        # blocked every render whenever the TTS server was down, which is
        # exactly when you most need the message to be accurate.
        _refs = [("ref.json", _wav)]
        if _served:
            _refs.append(("served by the TTS server", _served))
        for _label, _path in _refs:
            problems.extend(f"voice ref ({_label}): {p}"
                            for p in voice_ref_problems(_path))
    except Exception as e:
        problems.append(f"missing/unreadable user voice ref: {vref} ({e})")
    # Rights manifest preflight gate. Fail-CLOSED: the old bare
    # `except Exception: log(WARN)` meant a missing/corrupt manifest or any
    # bug in the gate SKIPPED the check and let a render through with
    # unconfirmed rights. This gate exists for compliance, so a broken gate
    # is itself a blocker.
    if _PIPELINE_UPGRADE:
        try:
            manifest = load_rights_manifest(ROOT)
        except Exception as e:
            problems.append(f"rights_manifest.json could not be loaded: {e}")
        else:
            if not manifest.get("novel_adaptation_rights", {}).get("owner_confirmation", False):
                problems.append("novel adaptation rights not confirmed in rights_manifest.json")
            try:
                ok_rights, rights_blockers, rights_warnings = preflight_rights_gate(manifest)
            except Exception as e:
                problems.append(f"rights gate failed to run: {e}")
            else:
                if not ok_rights:
                    for issue in rights_blockers:
                        problems.append(f"rights: {issue}")
                for warn in rights_warnings:
                    log(f"  [WARN] rights: {warn}", 1)

    LAST_PREFLIGHT_PROBLEMS = list(problems)
    if problems:
        for p in problems:
            log(f"[FAIL] {p}")
        return False
    LAST_PREFLIGHT_PROBLEMS = []
    log("[OK] Preflight clear")
    return True

# --- Character Bible -----------------------------------------------
def load_character_bible():
    cb_path = Path(CONFIG["characters_file"])
    if cb_path.exists():
        with open(cb_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


CHAR_BIBLE = load_character_bible()


def load_props_bible():
    props_path = ROOT / "characters" / "props.json"
    if props_path.exists():
        with open(props_path, "r", encoding="utf-8") as f:
            return json.load(f).get("props", {})
    return {}


PROPS_BIBLE = load_props_bible()


def props_for_scene(scene):
    """Match props bible entries against scene text. Returns tag string."""
    text = " ".join([scene.get("narration", ""), scene.get("dialogue", ""),
                     scene.get("image_prompt", "")]).lower()
    keys = {"wooden_box": ["box", "wooden"],
            "revolver": ["revolver", "gun", "pistol"],
            "ledger": ["ledger", "account book", "calculations"],
            "leather_notebook": ["notebook"],
            "gas_lamp": ["lamp post", "gas lamp", "lamp-post", "lamppost"],
            "tea_set": ["tea house", "tea cup", "teapot", "tea set"]}
    tags = []
    for prop, words in keys.items():
        if any(w in text for w in words) and prop in PROPS_BIBLE:
            tags.append(PROPS_BIBLE[prop].get("prompt_tags", ""))
    return ", ".join(t for t in tags if t)

# --- Platform Presets (social-ready) -------------------------------
PLATFORMS = {
    "tiktok": {"width": 1080, "height": 1920},
    "reels": {"width": 1080, "height": 1920},
    "shorts": {"width": 1080, "height": 1920},
    "vertical": {"width": 1080, "height": 1920},
    "youtube": {"width": 1920, "height": 1080},
    "landscape": {"width": 1920, "height": 1080},
}


def get_output_dims():
    """Resolve output dims from platform preset, fallback to width/height."""
    plat = str(CONFIG.get("platform", "youtube")).lower()
    if plat in PLATFORMS:
        return PLATFORMS[plat]["width"], PLATFORMS[plat]["height"]
    return int(CONFIG.get("width", 1920)), int(CONFIG.get("height", 1080))


def vertical_fit_filter(w, h, sharpen=True):
    """Scale-to-cover + center-crop + gentle detail recovery.

    Lanczos upscale preserves edges; mild unsharp restores texture
    lost in the 512px->1080p jump without ringing or noise boost.
    sharpen=False at BUILD stage (cinematic/parallax bake it at NORM
    stage instead) — running it twice oversharpens edges into shimmer.
    """
    _sharp = ",unsharp=5:5:0.35:5:5:0.0" if sharpen else ""
    return (f"scale={w}:{h}:flags=lanczos:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},setsar=1{_sharp}")


def audio_duration(audio_path):
    """Duration of an audio file in seconds (0.0 on failure)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(audio_path)],
            capture_output=True, text=True, timeout=30)
        return max(0.0, float(out.stdout.strip()))
    except Exception:
        return 0.0


_ABBR = {"mr.": "mister", "mrs.": "madam", "ms.": "miss", "dr.": "doctor",
           "st.": "saint", "no.": "number", "vs.": "versus", "etc.": "etcetera"}
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven",
         "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
         "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
         "eighty", "ninety"]


def _num_word(n):
    n = int(n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + _num_word(rest))
    return str(n)


def clean_tts_text(text):
    """Normalize text so the TTS engine reads smoothly and accurately."""
    t = text.strip().strip('"').strip("'")
    t = re.sub(r"\[.*?\]", "", t)          # stage directions
    t = t.replace("…", ",").replace("...", ",")
    t = re.sub(r"\s*--\s*", ", ", t)
    # Expand abbreviations (TTS mangles "Dr.", "St." etc.)
    for ab, full in _ABBR.items():
        t = re.sub(r"(?i)\b" + re.escape(ab), full, t)
    # Numbers to words ("12" -> "twelve")
    t = re.sub(r"\b\d{1,3}\b", lambda m: _num_word(m.group(0)), t)
    # ALL-CAPS hook words read as shouting -> normalize (overlays carry the punch)
    t = re.sub(r"\b[A-Z]{2,}\b", lambda m: m.group(0).capitalize(), t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def compute_scene_durations(scenes, dialogue_audios):
    default = float(CONFIG.get("scene_duration", 5))
    # fps is the single source of truth everywhere (validate_media checks it).
    fps = max(1, int(CONFIG.get("fps", 24)))
    for i, scene in enumerate(scenes):
        aud = dialogue_audios[i] if i < len(dialogue_audios) else None
        d = audio_duration(aud) if aud and Path(aud).exists() else 0.0
        if d > 0:
            # ponytail: no 8s ceiling — the old clamp silently truncated long
            # narration in the master (assembly warn'd and cut the tail). Only
            # the minimum is floored; long lines get their natural slot.
            scene["_dur"] = math.ceil(max(2.5, d + 0.7) * fps) / fps
            # ponytail: center the voice (lead = tail) instead of front-
            # loading it — abrupt starts + dead tails read as "cut".
            scene["_lead"] = round(max(0.15, (scene["_dur"] - d) / 2), 2)
        else:
            scene["_dur"] = default
            scene["_lead"] = 0.2
    return [s["_dur"] for s in scenes]
def create_cinematic_shot(image_path, output_path, duration=5, fps=None, scene=None):
    """Camera-move treatment for faceless stills: the scene's camera_move
    drives a real push/pull/pan/tracking/handheld move (not just push),
    plus a dutch roll when angle is dutch. Talking motion is reserved
    for face clips (EchoMimic) — this covers everything else.
    """
    fps = fps or int(CONFIG.get("fps", 24))
    out_w, out_h = get_output_dims()
    image_path = Path(image_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_frames = max(1, int(duration * fps))
    T = total_frames
    move = (scene or {}).get("camera_move", "push-in") if scene else "push-in"
    cx, cy = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    ex, ey, ez = cx, cy, f"min(1.12,1.0+0.12*on/{T})"  # push-in default
    if move == "pull-out":
        ez = f"max(1.0,1.12-0.12*on/{T})"
    elif move == "pan-left":
        ez, ex = "1.12", f"(iw-iw/zoom)*(1-on/{T})"
    elif move == "pan-right":
        ez, ex = "1.12", f"(iw-iw/zoom)*on/{T}"
    elif move == "tracking":
        ez = "1.12"
        ex, ey = f"(iw-iw/zoom)*on/{T}", f"(ih-ih/zoom)*on/{T}"
    elif move == "handheld":
        ez = "1.08"
        ex = "(iw-iw/zoom)/2+10*sin(2*PI*on/24)"
        ey = "(ih-ih/zoom)/2+8*cos(2*PI*on/30)"
    rot = ""
    if scene and scene.get("angle") == "dutch":
        # ponytail: rotate after zoompan (operates on full frames, not the
        # zoompan sub-window); fillcolor hides the corner gaps.
        # 'n' not 'on': rotate's expr parser has no output-frame counter.
        rot = ",rotate=a='0.06+0.03*n/%d:fillcolor=black'" % T
    cmd = [
        CONFIG["ffmpeg"], "-y", "-loop", "1", "-i", str(image_path),
        "-vf", (
            f"scale=2160:-1,zoompan=z='{ez}':"
            f"x='{ex}':y='{ey}':"
            f"d={total_frames}:fps={fps}:s={out_w}x{out_h}{rot},"
            f"{vertical_fit_filter(out_w, out_h, sharpen=False)},"
            f"vignette=PI/4.5,"
            f"noise=alls=6:allf=t"
        ),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-t", str(duration), str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=120)
    return output_path.exists() and result.returncode == 0


def create_parallax_clip(image_path, output_path, duration=5, fps=None, scene=None):
    """2.5D parallax: face-anchored foreground drifts against zooming background.

    Falls back to a static cinematic pan when no face is found. Returns
    "parallax", "cinematic" or None, because a parallax clip IS motion and the
    still-pan gate must not count it as a degraded scene.
    """
    import numpy as np
    fps = fps or int(CONFIG.get("fps", 24))
    out_w, out_h = get_output_dims()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import cv2
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError("unreadable image")
        img = cv2.resize(img, (out_w, out_h))
        det = _get_face_detector()
        faces = []
        if det is not None:
            det.setInputSize((out_w, out_h))
            _, found = det.detect(img)
            if found is not None:
                faces = [f[:4] for f in found]
        if faces:
            x, y, w, h = [int(v) for v in max(faces, key=lambda f: f[2] * f[3])]
        else:
            # ponytail: a face is a refinement here, not a requirement. YuNet
            # is trained on photographic faces and found one in 2 of 25 anime
            # stills (measured), so raising here made parallax unreachable for
            # every anime scene and the still-pan gate could never pass. Anchor
            # on the centre third instead: the pass still produces real
            # foreground drift against a zooming background, which is the whole
            # point, instead of degrading to a static pan.
            w, h = out_w // 3, out_h // 3
            x, y = (out_w - w) // 2, (out_h - h) // 2
        pad = int(max(w, h) * 0.35)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(out_w, x + w + pad), min(out_h, y + h + pad)
        mask = np.zeros((out_h, out_w), np.uint8)
        cv2.ellipse(mask, ((x0 + x1) // 2, (y0 + y1) // 2),
                    ((x1 - x0) // 2, (y1 - y0) // 2), 0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (31, 31), 0)
        fg = (img.astype(np.float32) * (mask[..., None] / 255)).astype(np.uint8)
        hole = cv2.dilate(255 - mask, np.ones((15, 15), np.uint8))
        bg = cv2.inpaint(img, hole, 8, cv2.INPAINT_TELEA)
        n = max(1, int(duration * fps))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        tmp = str(output_path.with_suffix(".raw.mp4"))
        vw = cv2.VideoWriter(tmp, fourcc, fps, (out_w, out_h))
        for i in range(n):
            t = i / max(1, n - 1)
            zb = 1.0 + 0.10 * t
            M = cv2.getRotationMatrix2D((out_w / 2, out_h / 2), 0, zb)
            bgf = cv2.warpAffine(bg, M, (out_w, out_h),
                                 borderMode=cv2.BORDER_REPLICATE)
            dx, dy = int(14 * t), int(-8 * t)
            Mt = np.float32([[1, 0, dx], [0, 1, dy]])
            fgf = cv2.warpAffine(fg, Mt, (out_w, out_h))
            m2 = np.zeros((out_h, out_w), np.uint8)
            cv2.ellipse(m2, ((x0 + x1) // 2 + dx, (y0 + y1) // 2 + dy),
                        ((x1 - x0) // 2, (y1 - y0) // 2), 0, 0, 360, 255, -1)
            m2 = cv2.GaussianBlur(m2, (31, 31), 0) / 255.0
            frame = (fgf.astype(np.float32) * m2[..., None] +
                     bgf.astype(np.float32) * (1 - m2[..., None])).astype(np.uint8)
            vw.write(frame)
        vw.release()
        cmd = [CONFIG["ffmpeg"], "-y", "-i", tmp,
               "-vf", f"{vertical_fit_filter(out_w, out_h, sharpen=False)},vignette=PI/4.5,noise=alls=6:allf=t",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
               "-pix_fmt", "yuv420p", "-t", str(duration), str(output_path)]
        ok = subprocess.run(cmd, capture_output=True, timeout=120).returncode == 0
        try:
            Path(tmp).unlink()
        except Exception:
            pass
        # "parallax" is a real 2.5D move, "cinematic" is the static pan. The
        # caller counts them separately: the still-pan gate exists to catch
        # panning stills masquerading as video, and it cannot tell them apart
        # from a bool.
        return "parallax" if (ok and output_path.exists()) else None
    except Exception as e:
        log(f"  [WARN] Parallax failed ({e}), cinematic fallback")
        if create_cinematic_shot(image_path, output_path, duration=duration,
                                 fps=fps, scene=scene):
            return "cinematic"
        return None


def create_dual_shot_clip(image_a, image_b, output_path, duration=5, fps=None):
    """Two narration-linked images in one scene, dissolved at the midpoint."""
    fps = fps or int(CONFIG.get("fps", 24))
    out_w, out_h = get_output_dims()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    half = max(1.0, duration / 2.0)
    tmp_a = output_path.parent / (output_path.stem + "_a.mp4")
    tmp_b = output_path.parent / (output_path.stem + "_b.mp4")
    # ponytail: full-length segments + midpoint offset. The old half-plus-
    # fringe build emitted ~half the requested duration, then assembly's
    # -stream_loop replayed image A mid-scene, cancelling the beat-B cut.
    ok_a = create_cinematic_shot(image_a, tmp_a, duration=duration, fps=fps)
    ok_b = create_cinematic_shot(image_b, tmp_b, duration=duration, fps=fps)
    if not (ok_a and ok_b):
        return False
    cmd = [
        CONFIG["ffmpeg"], "-y", "-i", str(tmp_a), "-i", str(tmp_b),
        "-filter_complex",
        f"[0:v][1:v]xfade=transition=fade:duration=0.6:offset={half}[vout]",
        "-map", "[vout]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-t", str(duration), str(output_path),
    ]
    ok = subprocess.run(cmd, capture_output=True, timeout=120).returncode == 0
    for p in (tmp_a, tmp_b):
        try:
            p.unlink()
        except Exception:
            pass
    return ok and output_path.exists()


def narration_beats(narration):
    """Split narration into beats (sentences) for image changes."""
    parts = [p.strip() for p in re.split(r"[.!?]+", narration or "") if p.strip()]
    return parts

# --- Script Writer (LLM server) ------------------------------------
def scene_target_count(text_len):
    if text_len < 2000:
        return 8
    if text_len < 5000:
        return 12
    if text_len < 10000:
        return 18
    if text_len < 20000:
        return 25
    return 30


def _sibling_render_live():
    """True when a render owned by ANOTHER process holds the machine."""
    try:
        pidf = ROOT / "render.pid"
        if not pidf.exists():
            return False
        from json_util import pid_alive
        pid = int(pidf.read_text().strip())
        return pid != os.getpid() and pid_alive(pid)
    except Exception:
        return False


def _kill_llm_slot():
    """Stop whichever llama-server owns :8080 (text or vision profile)."""
    r = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command",
         "$hit = @(Get-NetTCPConnection -State Listen -ErrorAction Stop | "
         "Where-Object { $_.LocalPort -eq 8080 }); "
         "if (!$hit) { exit 2 }; "
         "$hit.OwningProcess | Sort-Object -Unique | ForEach-Object { "
         "$n = (Get-Process -Id $_ -ErrorAction SilentlyContinue).ProcessName; "
         "if ($n -eq 'llama-server') { Stop-Process -Id $_ -Force } else { exit 3 } }; exit 0"],
        capture_output=True, text=True, timeout=60)
    return r


def unload_llm():
    """Stop the LLM server on :8080 so ComfyUI gets full VRAM (relaunch via watchdog/supervisor)."""
    try:
        if _sibling_render_live():
            log("  [WARN] sibling render owns the machine — refusing LLM kill")
            return False
        r = _kill_llm_slot()
        if r.returncode == 0:
            log(f"  LLM server stopped ({_serving_id() or 'slot empty'}), VRAM freed")
            return True
        # rc=2 is _kill_llm_slot's "nothing was listening on :8080" — the slot
        # is already free, which is the goal. It was logging a WARN that read
        # like a failed swap and sent triage down the wrong path.
        if r.returncode == 2:
            log("  LLM server already stopped (slot empty), VRAM free")
            return True
        log(f"  [WARN] llm stop: rc={r.returncode} {(r.stdout + r.stderr).strip()[:120]}")
    except Exception as e:
        log(f"  [WARN] llm unload failed: {e}")
    return False


def _serving_id():
    """Model id currently serving :8080 ('' when down). Profile-agnostic."""
    try:
        r = http_get(f"{_llm_base()}/v1/models", timeout=5)
        ids = [m.get("id", "") for m in r.get("data", [])]
        return ids[0] if ids else ""
    except Exception:
        return ""


def _vlm_id():
    return Path(CONFIG.get(
        "llm_vlm_gguf",
        _home("llama-server", "models", "Qwen3VL-8B-Instruct-Q4_K_M.gguf"))).stem


def ensure_vlm():
    global _vlm_consecutive_failures
    """Swap the :8080 slot to the vision profile for grading phases."""
    if not bool(CONFIG.get("llm_vision_enabled", False)):
        return False
    if _pick_vlm():
        # A live VLM means vision is available again, so re-arm the breaker.
        # Without this, two failures anywhere in the pipeline disabled the
        # framing gate for the whole process -- and pipeline_server renders
        # many chapters per process, so chapter 2 inherited chapter 1's outage.
        _vlm_consecutive_failures = 0
        return True
    if _sibling_render_live():
        log("  [WARN] sibling render owns the machine — refusing VLM swap")
        return False
    try:
        _kill_llm_slot()
    except Exception:
        pass
    proc = _launch_detached(_llm_launch_cmd(vision=True))
    if proc is None:
        return False
    deadline = time.time() + 180
    while time.time() < deadline:
        time.sleep(10)
        if _pick_vlm():
            log(f"  VLM vision profile live on :8080 ({_serving_id()})")
            return True
        # ponytail: the swap launches into a NEW_CONSOLE, so an OOM or bad
        # flag dies with its output invisible and used to surface only as
        # "unhealthy after 180s". Poll the child so a dead launch is named.
        rc = proc.poll()
        if rc is not None:
            log(f"  [WARN] VLM process exited during startup (rc={rc}) — "
                f"usually VRAM: stop ComfyUI or lower -ngl in _llm_launch_cmd")
            return False
    log("  [WARN] VLM launch unhealthy after 180s (process alive, not serving)")
    return False


def stop_vlm():
    """Vacate the :8080 slot after grading (motion/TTS phases need the VRAM)."""
    try:
        if not _is_vlm_serving():
            return True
        if _kill_llm_slot().returncode == 0:
            log("  VLM stopped")
            return True
    except Exception as e:
        log(f"  [WARN] vlm stop failed: {e}")
    return False


def ensure_llm():
    if llm_health(timeout=5):
        return True
    log("[FAIL] LLM server not running (llama-server on :8080)")
    return False





def ensure_comfyui():
    try:
        http_get(f"{CONFIG['comfyui_url']}/system_stats", timeout=5)
        return True
    except Exception:
        log("[FAIL] ComfyUI not running")
        return False


def _comfy_port():
    try:
        return int(urlparse(CONFIG.get("comfyui_url", "")).port or 8188)
    except Exception:
        return 8188


def _comfy_owner_cmd():
    """(pid, argv) for the ComfyUI server, or (None, None).

    ponytail: only ever a python running main.py on OUR port. Same guard as
    _kill_llm_slot -- never a bare "kill python".
    """
    port = _comfy_port()
    ps = (
        "$p = %d; "
        "$hit = @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue "
        "| Where-Object { $_.LocalPort -eq $p }); "
        "if (!$hit) { Write-Output 'NONE'; exit 0 }; "
        "$proc = Get-CimInstance Win32_Process -Filter "
        "\"ProcessId=$($hit[0].OwningProcess)\" -ErrorAction SilentlyContinue; "
        "if (!$proc) { Write-Output 'NONE'; exit 0 }; "
        "if ($proc.Name -ne 'python.exe' -or "
        "$proc.CommandLine -notmatch 'main\\.py') { Write-Output 'GUARD'; exit 0 }; "
        "Write-Output ($proc.ProcessId.ToString() + '|' + $proc.CommandLine)"
        % port)
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive",
                            "-Command", ps],
                           capture_output=True, text=True, timeout=60)
    except Exception as e:
        log(f"  [WARN] ComfyUI lookup failed: {e}")
        return None, None
    out = (r.stdout or "").strip()
    if not out or "|" not in out:
        if out == "GUARD":
            log("  [WARN] port owner is not a ComfyUI python -- refusing")
        return None, None
    pid, _, cmd = out.partition("|")
    try:
        return int(pid.strip()), cmd.strip()
    except ValueError:
        return None, None


def _comfy_argv(cmd):
    """Rebuild argv + cwd from a ComfyUI command line ('main.py' is relative)."""
    try:
        argv = shlex.split(cmd, posix=False)
    except ValueError:
        return None, None
    argv = [a.strip('"') for a in argv if a.strip('"')]
    if not argv:
        return None, None
    exe = argv[0]
    if "main.py" in argv:  # relative -> cwd is the ComfyUI checkout
        rest = argv[argv.index("main.py"):]
        base = os.path.dirname(os.path.dirname(exe))
        for cand in (os.path.join(base, "ComfyUI"),
                     os.path.dirname(base), base):
            if os.path.isfile(os.path.join(cand, "main.py")):
                return [exe] + rest, cand
        return None, None
    return argv, None


_COMFY_LAUNCH_CACHE = ROOT / ".comfy_launch.json"


def _remember_comfy_launch(argv, cwd):
    """Persist the last known-good ComfyUI launch so a COLD start can use it.

    ponytail: rebuild the command line from the running process works right up
    until the process is dead -- which is the only time the recovery path
    actually needs it. os.startfile(COMFY_EXE) does not bring the backend up
    in a non-interactive session either. So record the argv/cwd once, while
    there is something running to read it from.
    """
    try:
        _COMFY_LAUNCH_CACHE.write_text(
            json.dumps({"argv": list(argv), "cwd": cwd}), encoding="utf-8")
    except OSError:
        pass


def _recall_comfy_launch():
    try:
        d = json.loads(_COMFY_LAUNCH_CACHE.read_text(encoding="utf-8"))
        argv = [str(a) for a in d["argv"]]
        cwd = d.get("cwd")
        if not argv:
            return None, None
        if cwd:
            if Path(cwd, "main.py").is_file():
                return argv, str(cwd)
            return None, None
        # No cwd recorded: safe only when main.py is absolute, otherwise
        # ComfyUI would resolve custom_nodes/ relative to the producer's cwd
        # and load no H3 node whatsoever.
        return argv, None
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None, None


def restart_comfyui(why="", wait_s=240):
    """Hard-restart ComfyUI so the next job starts from a clean allocator.

    ponytail: /free is NOT a guarantee. It only sets flags on the prompt
    queue, so ComfyUI applies them when the next job starts, and anything a
    custom node still holds survives -- measured here as 4761 MiB still
    resident after 3 attempts. H3 peaks at ~13.1GB of 16.3GB, so that
    residue is the difference between rendering and comfy-aimdo aborting the
    process outright (cudaErrorMemoryAllocation, which surfaces as
    connection-refused). A process restart is the one release every report
    agrees on.

    This also repairs a recovery path that could never fire: the H3 handler
    logged "restarting it" and then called ensure_comfyui(), which only
    PROBES. When ComfyUI was genuinely dead it logged "would not come back"
    and degraded the scene anyway -- so one aimdo abort still killed the
    rest of the chapter.
    """
    if _sibling_render_live():
        log("  [WARN] sibling render owns the machine - not restarting ComfyUI")
        return False
    pid, cmd = _comfy_owner_cmd()
    if pid is None:
        # No live process to copy the command line from. This is precisely the
        # case that matters: the H3 recovery branch fires BECAUSE ComfyUI
        # died, so "restart what is running" cannot be the whole answer. Hand
        # it to the preflight launcher, which starts Comfy Desktop itself.
        log("  ComfyUI is not running - starting it via the service launcher")
        # ensure_services returns (ok, status); bool() of that tuple is
        # ALWAYS True, which reported a successful recovery while ComfyUI was
        # still down -- the worst possible answer here.
        ok, _status = ensure_services(auto_start=True)
        if ok:
            return True
        # Comfy Desktop's startfile does not bring the backend up in a
        # non-interactive session. Fall back to the last launch we saw work.
        argv, cwd = _recall_comfy_launch()
        if not argv:
            log("  [WARN] ComfyUI down and no recorded launch to reuse; "
                "start it manually")
            return False
        log("  ComfyUI down - relaunching with the last known-good command")
        proc = _launch_detached(argv, cwd=cwd)
        if proc is None:
            return False
        deadline = time.time() + wait_s
        while time.time() < deadline:
            time.sleep(5)
            if ensure_comfyui():
                log("  ComfyUI back up")
                return True
            if proc.poll() is not None:
                log(f"  [WARN] ComfyUI exited during startup "
                    f"(rc={proc.returncode})")
                return False
        log(f"  [WARN] ComfyUI not healthy after {wait_s}s")
        return False
    argv, cwd = _comfy_argv(cmd)
    if not argv:
        log("  [WARN] could not reconstruct ComfyUI command line")
        return False
    _remember_comfy_launch(argv, cwd)
    log(f"  ComfyUI restart{(' (' + why + ')') if why else ''}: pid {pid}")
    try:
        r = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           capture_output=True, text=True, timeout=60)
    except Exception as e:
        log(f"  [WARN] ComfyUI kill failed: {e}")
        return False
    if r.returncode != 0:
        # ponytail: taskkill fails routinely (access denied / already gone) and
        # the old code discarded the result. A denied kill left the old server
        # up, so the wait loop below spun to its deadline and then started a
        # SECOND ComfyUI on the same port, while the health probe was satisfied
        # by the old one -- reporting a successful restart after a failed kill.
        log(f"  [WARN] ComfyUI kill failed rc={r.returncode}: "
            f"{(r.stdout + r.stderr).strip()[:110]}")
        return False
    # Wait on the PROCESS, not an HTTP probe: ensure_comfyui() only says
    # "not answering yet", which is not the same as gone, and letting the new
    # instance race the dying one for VRAM is the exact failure this exists to
    # prevent.
    deadline = time.time() + 60
    gone = False
    while time.time() < deadline:
        try:
            listing = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                                     capture_output=True, text=True,
                                     timeout=30).stdout
        except Exception as e:
            # Could not confirm either way. Do NOT relaunch into a port the
            # dying process may still be holding.
            log(f"  [WARN] tasklist failed while waiting for ComfyUI to exit "
                f"({str(e)[:60]}) - not relaunching", 1)
            return False
        if listing.find(str(pid)) < 0:
            gone = True
            break
        time.sleep(1)
    if not gone:
        log("  [WARN] ComfyUI pid survived taskkill; not relaunching")
        return False
    proc = _launch_detached(argv, cwd=cwd)
    if proc is None:
        return False
    deadline = time.time() + wait_s
    while time.time() < deadline:
        time.sleep(5)
        if ensure_comfyui():
            log("  ComfyUI back up")
            return True
        if proc.poll() is not None:
            log(f"  [WARN] ComfyUI exited during startup (rc={proc.returncode})")
            return False
    log(f"  [WARN] ComfyUI not healthy after {wait_s}s")
    return False


def start_tts_server(wait_s=420):
    """Actually START the TTS server if it is down. Returns True when serving.

    ponytail: the old ensure_tts() only PROBES. It is named like the LLM helpers and
    that invited the mistake of calling it where a launcher was needed: Phase
    5 gated on it after the clip phase had deliberately killed TTS to free
    ~3GB, nothing ever restarted it, and the render died at the voice gate
    ~3h in -- twice, each time believing the gate had been fixed.

    Reuses the same launch pair as the preflight service check (TTS_PYTHON /
    TTS_SERVER) instead of inventing a second launcher.
    """
    if check_tts_server():
        return True
    if not (TTS_SERVER.exists() and Path(TTS_PYTHON).exists()):
        log("  [WARN] TTS server script or interpreter missing; start it manually")
        return False
    log("  TTS server down - launching it for the voice phase")
    proc = _launch_detached([str(TTS_PYTHON), str(TTS_SERVER)],
                            cwd=str(TTS_SERVER.parent))
    if proc is None:
        return False
    deadline = time.time() + wait_s
    while time.time() < deadline:
        time.sleep(5)
        if check_tts_server():
            return True
        if proc.poll() is not None:
            log(f"  [WARN] TTS process exited during startup "
                f"(rc={proc.returncode})")
            return False
    log(f"  [WARN] TTS not serving after {wait_s}s")
    return False


def free_comfyui_vram():
    """Evict loaded ComfyUI models so the LLM server gets full VRAM (and vice versa).

    ponytail: VERIFY the free actually happened instead of assuming it. A
    bare /free + sleep(5) was silently ineffective at the clips boundary, and
    H3 then had no headroom: comfy-aimdo aborts the process on a failed CUDA
    allocation, which surfaced as connection-refused and downgraded every
    remaining scene to a still-pan. Measured here: 10654 MiB -> 318 MiB.

    Note the reading is BOARD total, not ComfyUI's share. Per-process VRAM is
    "[N/A]" on Windows WDDM drivers, so attribution is impossible here; a
    reading taken while TTS is up therefore counts TTS's ~3GB too, and this
    reports that honestly instead of blaming ComfyUI for it.
    """
    body = json.dumps({"unload_models": True, "free_memory": True}).encode()
    best = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                f"{CONFIG['comfyui_url']}/free", data=body,
                headers={"Content-Type": "application/json"}, method="POST")
            urllib.request.urlopen(req, timeout=30).read()
        except Exception as e:
            log(f"  [WARN] VRAM free failed: {e}")
        time.sleep(3)
        used = _gpu_used_mib()
        if used is None:
            time.sleep(2)
            continue
        best = used if best is None else min(best, used)
        # Under ~2GB on the board means nothing substantial is resident.
        if used <= 2048:
            log(f"  VRAM freed ({used} MiB in use across the board)")
            return True
    log(f"  [WARN] {best} MiB still in use after 3 free attempts "
        f"(ComfyUI + any other resident process)")
    return False


def _gpu_used_mib():
    """Total VRAM in use across all GPUs, or None when nvidia-smi is absent.

    ponytail: this is BOARD usage, not ComfyUI's. TTS (~3GB) and the desktop
    compositor are included, so a reading taken before the TTS evict made
    ComfyUI look like it was still holding 2359 MiB when it had released
    everything. Use it only as a whole-machine signal; for "will H3 fit",
    _comfy_vram_mib() is the honest number.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20).stdout
        # One line PER GPU: "2048\n4096". isdigit() on the joined string is
        # always False, which silently disabled the whole verify-and-restart
        # path on any multi-GPU box.
        vals = [int(v.strip()) for v in out.split() if v.strip().isdigit()]
        return max(vals) if vals else None
    except Exception:
        return None


def _comfy_vram_mib():
    """VRAM held by the ComfyUI process specifically, or None if unknown."""
    pid, _cmd = _comfy_owner_cmd()
    if pid is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20).stdout
        for line in out.splitlines():
            p, _, mib = line.partition(",")
            if p.strip() == str(pid) and mib.strip().isdigit():
                return int(mib.strip())
    except Exception:
        pass
    return None


# H3 peaks at ~13098 MiB of 16302. Anything resident above this at the clip
# boundary leaves less headroom than H3 needs, so comfy-aimdo aborts on the
# allocation. 2048 keeps ~1.2GB of slack over the observed peak.
_H3_HEADROOM_MIN_MIB = 2048

# ponytail: 90s was sized for an idle GPU. face_visibility_check() runs during
# the STILL phase, where ComfyUI holds ~10-12GB, and the first grade after each
# vision swap also pays the model load. Both timeouts returned None, which
# SILENTLY downgraded the framing gate to "prompt head-lock only" and recorded
# no failure. Budget for the contended case.
_VLM_GRADE_TIMEOUT_S = 300

# A timeout is not a pass. The framing gate returns True/"ungraded" when the
# VLM cannot be reached, which is indistinguishable from a clean grade unless
# it is counted -- so count it, and stop paying for it. At 300s a timeout is
# 5 minutes PER STILL; with ~50 stills a chapter that lost the VLM mid-phase
# would burn two hours waiting for answers nobody is reading. Two
# consecutive failures means the vision server is not coming back this run.
_FRAME_GATE = {"checked": 0, "ungraded": 0, "failed": 0}
_vlm_consecutive_failures = 0
_VLM_TRIP_AFTER = 3


def gpu_heat_guard():
    """Pause before GPU work if the card is too hot. No-op without NVIDIA."""
    max_t = CONFIG.get("gpu_max_temp", 85)
    cool_t = CONFIG.get("gpu_cooldown_temp", 78)
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        temp = int(out.stdout.strip().split()[0])
    except Exception:
        return  # no NVIDIA GPU / smi missing / empty output
    if temp < max_t:
        return
    log(f"  [HEAT] GPU {temp}C >= {max_t}C, cooling to {cool_t}C...")
    _keep_awake_off()  # ponytail: let the laptop sleep while paused on heat
    try:
        while True:
            set_progress("cooling", 0, 1, f"GPU {temp}C")
            if should_stop():
                log("  [HEAT] stop requested during cooldown, aborting")
                return
            time.sleep(30)
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=temperature.gpu",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=15)
                temp = int(out.stdout.strip().split()[0])
            except Exception:
                return
            if temp <= cool_t:
                log(f"  [HEAT] cooled to {temp}C, resuming")
                return
    finally:
        _keep_awake_on()  # ponytail: re-block sleep when work resumes


def _unwrap_scenes(obj):
    """LLM JSON mode can wrap arrays as {"scenes": [...]}. Extract the list.

    Salvage: a single scene-like object (model ignored the array instruction)
    wraps into [obj] with a WARN so the episode still renders degraded
    instead of crashing on an otherwise good scene.
    """
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        if isinstance(obj.get("scenes"), list):
            return obj["scenes"]
        if "narration" in obj or "dialogue" in obj:
            log("  [WARN] Model returned one scene object, salvaging as 1-scene list", 2)
            return [obj]
        for v in obj.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v
    return None


def _parse_scenes(text):
    """Robustly extract a scene list from model output. Returns list|None."""
    try:
        return _unwrap_scenes(loads_json(text))
    except Exception:
        pass
    m = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if m:
        try:
            return _unwrap_scenes(loads_json(m.group(0)))
        except Exception:
            pass
    # ponytail: Extra-data repair (model emits [...] [...] or {...}{...}).
    # Greedy match above spans both; try each candidate longest-first.
    for cand in sorted(re.findall(r"\[.*?\]", text, flags=re.DOTALL),
                       key=len, reverse=True):
        try:
            scenes = _unwrap_scenes(loads_json(cand))
            if isinstance(scenes, list) and scenes:
                return scenes
        except Exception:
            continue
    return None


def _parse_probe(content, target=None):
    raw = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw).strip()
    scenes = _parse_scenes(raw)
    if not (isinstance(scenes, list) and bool(scenes) and isinstance(scenes[0], dict)):
        return False
    if target and len(scenes) < max(3, target // 2):
        return False  # ponytail: count check here retries; post-loop is backstop
    texts = [(s.get("narration") or s.get("dialogue") or "").strip().lower()
             for s in scenes]
    texts = [t for t in texts if t]
    return not texts or len(set(texts)) / len(texts) >= 0.5


def _load_cached_scenes(scenes_file):
    """Load a cached scenes file and put it through the same validation as a
    freshly generated script.

    P1: renumber like fresh gens — one gapped/dupe number misaligned every
    later scene via positional lists keyed by scene_num.
    This used to be an inline loop with no type guard, so a cached file
    holding a dict instead of a list died deep inside produce_episode with
    "TypeError: 'str' object does not support item assignment".
    """
    with open(scenes_file, encoding="utf-8") as f:
        scenes = loads_json(f.read())
    try:
        _normalize_scenes(scenes)
    except (ValueError, AttributeError, TypeError) as e:
        raise RuntimeError(
            f"{Path(scenes_file).name} is not a list of scene objects ({e}). "
            f"Fix the file or delete it to regenerate.") from e
    return scenes


def _normalize_scenes(scenes):
    if not isinstance(scenes, list) or any(not isinstance(s, dict) for s in scenes):
        raise ValueError("Scenes must be a list of objects")
    for i, s in enumerate(scenes):
        s["scene_number"] = i + 1
        for key in ("narration", "dialogue", "image_prompt", "negative_prompt", "animation_hint",
                    "shot_size", "angle", "camera_move", "mood", "type", "purpose", "pose",
                    "text_overlay", "hook_type"):
            s[key] = s.get(key, "").strip() if isinstance(s.get(key, ""), str) else ""
        chars = s.get("characters", [])
        s["characters"] = [c.strip() for c in (chars if isinstance(chars, list) else [chars])
                           if isinstance(c, str) and c.strip()]
        stages = s.get("stages", [])
        s["stages"] = [{k: str(st.get(k) or "") for k in ("character", "stage", "tags")}
                       for st in (stages if isinstance(stages, list) else []) if isinstance(st, dict)]
        if "lock_face" in s and not isinstance(s["lock_face"], bool):
            s["lock_face"] = str(s["lock_face"]).lower() != "false"
        for key in ("h3_steps",):
            if key in s:
                try:
                    value = float(s[key])
                    if not math.isfinite(value) or value <= 0:
                        raise ValueError(key)
                    s[key] = int(value)
                except (TypeError, ValueError):
                    s.pop(key)
    return scenes


def _enforce_shot_diversity(scenes):
    """Rewrite repeated shot fields so video differs scene-to-scene.

    ponytail: LLM ignores 'vary shots' (ch001: 25x static/eye-level).
    Cheapest fix: rotate repeats through pools, no re-prompt.
    """
    scenes = _normalize_scenes(scenes)
    pools = {"camera_move": ["push-in", "pull-out", "pan-left", "pan-right", "tracking", "handheld"],
             "angle": ["eye-level", "low", "high", "dutch", "over-shoulder"],
             "mood": ["tense", "somber", "hopeful", "menacing", "melancholic"],
             "shot_size": ["close-up", "medium", "wide", "extreme-wide"]}
    capacity = max(1, math.floor(len(scenes) * 0.4))
    for key, pool in pools.items():
        counts = {}
        for s in scenes:
            value = s[key].lower().replace(" ", "-").replace("_", "-")
            if value not in pool or counts.get(value, 0) >= capacity:
                value = next(p for p in pool if counts.get(p, 0) < capacity)
            counts[value] = counts.get(value, 0) + 1
            s[key] = value
    for s in scenes:
        if s["animation_hint"] in ("", "static"):
            s["animation_hint"] = s["camera_move"]
    return scenes


def shot_plan_pass(scenes):
    """P2: scene→shot planner (no LLM — deterministic, keeps from-zero contained).

    Guarantees: one action + <=1 camera move per shot, purpose HOOK/TURN/LAND
    from hook_type/text_overlay, pose seeded from animation_hint keywords.
    Read by motion/stills instead of re-deriving.
    """
    _pose_kw = {"walk": "walk", "run": "run", "sprint": "run", "sit": "sit",
                "kneel": "kneel", "reach": "reach", "carry": "carry",
                "turn": "look", "look": "look", "stand": "stand"}
    n = len(scenes)
    for i, s in enumerate(scenes):
        ht = str(s.get("hook_type", "") or "").upper()
        if n == 1:
            purpose = "HOOK"  # m4: single-shot episode is HOOK-only by design
        elif i == 0:
            purpose = "HOOK"
        elif i >= n - 2:
            purpose = "LAND"
        else:
            purpose = "TURN" if ("TURN" in ht or "REVEAL" in ht or "TWIST" in ht) else ("HOOK" if i < 3 else "TURN")
        s.setdefault("purpose", purpose)
        if not s.get("pose"):
            blob = f"{s.get('animation_hint','')} {s.get('image_prompt','')}".lower()
            for kw, pose in _pose_kw.items():
                if kw in blob:
                    s["pose"] = pose
                    break
        # one camera move only — comma lists collapse to first
        cm = str(s.get("camera_move", "") or "")
        if "," in cm:
            s["camera_move"] = cm.split(",")[0].strip()
    return scenes


def write_canon_snapshot(chapter_num, scenes):
    """P2: cross-chapter continuity memory (canon file per chapter)."""
    try:
        cast = sorted({c for s in scenes for c in s.get("characters", [])})
        beats = [{"n": s.get("scene_number"), "purpose": s.get("purpose", "?"),
                  "shot": s.get("shot_size", ""), "move": s.get("camera_move", ""),
                  "chars": s.get("characters", [])} for s in scenes]
        snap = {"chapter": chapter_num, "cast": cast, "beats": beats}
        p = Path(CONFIG["scenes_dir"]) / f"canon_ch{chapter_num:03d}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        log(f"  [WARN] canon snapshot skipped ({e})", 2)


def llm_narrative_check(scenes, every=8):
    """P2: LLM narrative spot-check every N scenes (best-effort, never blocks)."""
    if not bool(CONFIG.get("vlm_narrative", False)):
        return None
    try:
        picks = [s for s in scenes if (s.get("scene_number", 0) % every) == 1]
        for s in picks[:3]:
            llm_chat([{"role": "user",
                       "content": f"One-line continuity check for anime shot: {s.get('image_prompt','')[:200]}"}],
                     timeout=60, max_tokens=100)
        log(f"  [LLM] narrative check on {len(picks[:3])} scenes", 2)
    except Exception as e:
        log(f"  [WARN] VLM narrative skipped ({str(e)[:80]})", 2)
    return None


def _validate_scenes(scenes, target):
    """Shared script validation (fresh gens AND file-loaded). Returns reason or None."""
    if not isinstance(scenes, list) or not scenes or not isinstance(scenes[0], dict):
        return "Unparseable script response"
    # ponytail: count guard (ch001 from-zero: model returned 1 salvaged
    # scene for a 12KB chapter). Short lists retry instead of rendering
    # a 1-scene "episode".
    if len(scenes) < max(3, target // 2):
        return f"Degenerate count: {len(scenes)}/{target} scenes"
    # Degeneration guard: identical lines repeated = collapsed script
    texts = [(s.get("narration") or s.get("dialogue") or "").strip().lower()
             for s in scenes]
    texts = [t for t in texts if t]
    if texts and len(set(texts)) / len(texts) < 0.5:
        return (f"Degenerate script: only {len(set(texts))}/{len(texts)} "
                "unique lines")
    # ponytail: tail-repeat guard (ch001: scenes 21-25 identical passed
    # the global ratio). Last 5 identical = collapsed ending.
    if len(texts) >= 5 and len(set(texts[-5:])) == 1:
        return f"Degenerate ending: last 5 scenes identical: {texts[-1][:60]!r}"
    return None


def _chapter_excerpt(chapter_text, limit=12000):
    """Chapter text for the breakdown prompt, capped at the context budget.

    The old `chapter_text[:12000]` truncated SILENTLY: a long chapter lost
    its ending with no warning, and the tail-repeat guard then fired on the
    truncated text. Now it says so, and keeps the head and tail rather than
    cutting off the ending outright.
    """
    if len(chapter_text) <= limit:
        return chapter_text
    head = int(limit * 0.75)
    tail = limit - head
    log(f"  [WARN] chapter {len(chapter_text)} chars > {limit} budget — "
        f"truncated to {head}+{tail} (head+tail kept, middle dropped)", 1)
    return (chapter_text[:head] + "\n\n[... middle omitted: chapter exceeds "
            f"the {limit}-char breakdown budget ...]\n\n" + chapter_text[-tail:])


def break_into_scenes(chapter_text, chapter_num):
    """Break chapter into viral hook-style scenes via the LLM server. Deterministic."""
    target = scene_target_count(len(chapter_text))
    char_bible_str = ""
    if CHAR_BIBLE and CHAR_BIBLE.get("characters"):
        names = ", ".join(CHAR_BIBLE["characters"].keys())
        char_bible_str = f"Known characters: {names}."
    try:
        viral_block = viral_prompt_block()
    except Exception:
        viral_block = "Scene 1 must open with a shocking hook. Max 25 words per narration."

    prompt = f"""You are a viral anime scriptwriter. Break this novel chapter into EXACTLY {target} scenes for a fast-paced social media anime video.

RULES:
- Scene 1 must open with a SHOCKING hook line (curiosity, danger, or mystery). Never start slow.
- Each scene: 1 short narration (under 20 words, SIMPLE everyday language) OR 1 dialogue line.
- Narration style: bedtime-story storyteller EVERYONE understands, optimized
  to go viral on YouTube. Hard rules:
  hook in the first 5 seconds (never introduce, start mid-mystery);
  short simple sentences, plain everyday words, one clear idea per scene;
  warm storyteller energy, as if telling a child a thrilling tale;
  every line ends with or implies a question the next line answers
  ("But something was wrong...", "And then he saw it.");
  talk TO the viewer sometimes ("Can you see it?", "Listen...");
  concrete things you can picture, never abstract summaries;
  re-hook constantly: each scene must make skipping feel like missing out.
- At least 20% of scenes must be "establishing" WORLD-BUILDING shots: the white-sky city,
  canals, terraces, fog, tea house exteriors - no characters needed, pure atmosphere that
  shows the world of the story.
- SPREAD establishing shots through the WHOLE episode: at least one in the first quarter,
  one in the middle half, one in the final quarter. World-building must breathe through
  the entire story, never clustered. Every future chapter follows these same rules.
- Vary shots: close-up, wide establishing, object detail, reaction.
- Use power words: secret, forbidden, dead, betrayed, hidden, final, escaped, caught.
{viral_block}

{char_bible_str}

Return ONLY a valid JSON array with EXACTLY {target} items, no other text.
Top level MUST be [...] — never a single {{...}} object, never wrapped.
Each item:
{{"scene_number": N, "type": "action|dialogue|establishing",
"characters": ["name"] or [], "narration": "...", "dialogue": "...",
"image_prompt": "detailed visual prompt, anime",
"animation_hint": "camera/motion hint",
"shot_size": "close-up|medium|wide|extreme-wide",
"angle": "eye-level|low|high|dutch|over-shoulder",
"camera_move": "static|push-in|pull-out|pan-left|pan-right|tracking|handheld",
"mood": "tense|somber|hopeful|menacing|melancholic",
"stages": [{{"character": "name", "stage": "short_stage_name",
"tags": "outfit/prop/lighting change tags"}}] or [],
"text_overlay": "3-6 VIRAL WORDS IN CAPS", "hook_type": "shock|mystery|emotion|cliffhanger|tension"}}
Only add a stage entry when a character's outfit, props, injury, or lighting
meaningfully change (NOT for emotion, location, or time-of-day alone).

STUDIO RULES (adhere strictly):
- Faithful, UNCENSORED adaptation: keep the chapter's darkness, horror, and
  dread intact. Never sanitize, moralize, or soften. No comforting conclusions
  the chapter didn't earn.
- Scene 1 MUST name one visible verb readable at phone scale (an event, not
  a mood). Beat map: minor turn ~every 10s, major turn ~45% and in the last
  15%; final scene ends on a face or an unanswered question.
- Return ONLY the JSON array: EXACTLY {target} scenes, top level [...].
  No prose, no fences, never a single object.

CHAPTER:
{_chapter_excerpt(chapter_text)}"""

    temp0 = float(CONFIG.get("llm_temperature", CONFIG.get("ollama_temperature", 0.2)))
    seed0 = int(CONFIG.get("llm_seed", CONFIG.get("ollama_seed", 42))) + chapter_num
    free_comfyui_vram()
    result, last_err = None, None
    for attempt in range(3):
        try:
            # Slightly raise temperature on retries for a parseable answer.
            # timeout 900 / max_tokens 8192: a 25-scene chapter measured 4281
            # completion tokens in 419 s, so the old 300/4096 pair truncated
            # mid-array AND timed out on every attempt. The two other long
            # generators in this file (motion-prompt expand, narrative check)
            # pass their own small budgets and are unaffected.
            _probe = llm_chat([{"role": "user", "content": prompt}],
                              timeout=int(CONFIG.get("llm_script_timeout", 900)),
                              temperature=temp0 + attempt * 0.1,
                              seed=seed0 + attempt * 1000,
                              max_tokens=int(CONFIG.get("llm_script_max_tokens", 8192)))
            # Validate parse early so a bad answer retries instead of crashing
            if _probe and _parse_probe(_probe, target):
                result = {"message": {"content": _probe}}
                break
            log(f"  [WARN] Script answer unparseable, retry {attempt + 1}/3... "
                f"head={(_probe or '')[:160]!r}", 2)
            result = None
            # ponytail: persist WHY — a bare '3x: None' tells no one the model
            # kept returning unparseable JSON (parse-fail != HTTP-fail).
            last_err = RuntimeError(
                f"model returned unparseable JSON 3x (head={(_probe or '')[:80]!r})")
            time.sleep(5)
        except Exception as e:
            last_err = e
            log(f"  [WARN] Script gen failed ({e}), retry {attempt + 1}/3...")
            time.sleep(10)
    if result is None:
        raise RuntimeError(f"Script generation failed 3x: {last_err}")
    msg = result.get("message", {})
    raw = msg.get("content", "")
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL).strip()
    # Strip markdown fences the model likes to add
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    scenes = _parse_scenes(cleaned)
    _bad = _validate_scenes(scenes, target)
    if _bad:
        raise ValueError(_bad)
    # Normalize scene numbers + enforce video-vs-image variety
    for i, s in enumerate(scenes):
        s["scene_number"] = i + 1
    scenes = _enforce_shot_diversity(scenes)
    # Cache for consistency across runs
    scenes_file = Path(CONFIG["scenes_dir"]) / f"ch{chapter_num:03d}.json"
    scenes_file.parent.mkdir(parents=True, exist_ok=True)
    with open(scenes_file, "w", encoding="utf-8") as f:
        json.dump(scenes, f, indent=2, ensure_ascii=False)
    return scenes


# --- Image Generator (ComfyUI) -------------------------------------
# P2: pose preset library (text-only ControlNet substitute — no new nodes).
# scene["pose"] picks one; keeps off-model gesturing out of free text.
POSE_PRESETS = {
    "stand": "standing neutral pose, feet planted, arms relaxed",
    "walk": "mid-stride walking pose, coat and hair in motion",
    "run": "running pose leaning forward, dynamic motion lines avoided",
    "sit": "seated pose, hands resting, weight settled",
    "kneel": "kneeling pose, weight low, hands braced",
    "reach": "reaching forward pose, arm extended toward viewer",
    "look": "head turned looking over shoulder, eyes visible",
    "carry": "carrying pose, arms bearing weight, shoulders tensed",
}


def _lora_is_qwen(path):
    """True when a LoRA file targets the Qwen DiT (not SDXL).

    LoRAs are architecture-locked, so attaching an SDXL LoRA to a Qwen DiT
    is meaningless. Qwen-native LoRAs carry diffusion_model.* keys and
    ss_base_model_version=qwen_image_2. The old code skipped EVERY LoRA on a
    Qwen DiT, discarding the Qwen-native character LoRA and leaving the sheet
    anchor as the only identity source.
    """
    try:
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            meta = f.metadata() or {}
        if any(k.startswith("diffusion_model.") for k in keys):
            return True
        return "qwen" in (meta.get("ss_base_model_version") or "").lower()
    except Exception:
        return False


def _shot_norm(scene):
    """Normalized shot_size: 'close up'/'CU' -> 'close-up', etc.

    ponytail: the LLM emits variants ('extreme wide', 'close up'); every
    gate compared raw strings, so variants silently fell through to the
    wrong branch (full-body fallback, face-lock kept, echo skipped).
    """
    if not isinstance(scene, dict):
        return ""
    return str(scene.get("shot_size", "") or "").lower().replace(" ", "-").replace("_", "-").strip()


def pose_for_scene(scene):
    p = str(scene.get("pose", "") or "").lower().strip()
    return POSE_PRESETS.get(p, "")
def generate_image(scene, index, chapter_num, focus_text=None, suffix="", seed_offset=0,
                   framing=True):
    """Generate reference image for video creation. Cinematic anime style."""
    prompt_text = scene.get("image_prompt", "masterpiece, best quality, anime scene, dark fantasy")
    if focus_text:
        prompt_text = f"{prompt_text}, depicting: {focus_text}"
    negative = scene.get("negative_prompt", "worst quality, low quality, blurry")

    characters_in_scene = scene.get("characters", [])
    if CHAR_BIBLE and characters_in_scene:
        for char_name in characters_in_scene:
            char_key = char_name.lower().replace(" ", "_")
            char_data = CHAR_BIBLE.get("characters", {}).get(char_key, {})
            danbooru = char_data.get("danbooru_tags", "")
            prompt_tags = char_data.get("prompt_tags", "")
            if danbooru:
                prompt_text = f"{prompt_text}, {danbooru}"
            elif prompt_tags:
                prompt_text = f"{prompt_text}, {prompt_tags}"
            else:
                # IDENTITY FALLBACK: no tags + no ref image would leave the
                # character undescribed, so compose from bible fields
                bits = [char_data.get(k, "") for k in
                        ("hair", "eyes", "clothing", "distinguishing_features")]
                fallback = ", ".join(b for b in bits if b)
                if fallback:
                    prompt_text = f"{prompt_text}, {fallback}"

    # STAGE LOCKS: outfit/prop/lighting changes live in the text prompt
    stage_tags_all = [ (st.get("tags") or "").strip()
                       for st in scene.get("stages", []) or [] ]
    stage_tags_all = [t for t in stage_tags_all if t]
    if stage_tags_all:
        prompt_text = f"{prompt_text}, {', '.join(stage_tags_all)}"

    _neg_extra = ANIMATION_STYLES[_animation_style(scene)]["negative"]
    negative = (
        f"{negative}, worst quality, low quality, blurry, deformed, ugly, "
        "bad anatomy, bad hands, extra fingers, missing fingers, extra limbs, "
        "fused fingers, too many fingers, long neck, mutated, poorly drawn, "
        "bad proportions, malformed limbs, missing arms, missing legs, "
        "extra digit, fewer digits, cropped, jpeg artifacts, signature, "
        "watermark, username, artist name, text, error, nsfw, nude, "
        "childish, amateur, low detail, flat colors, bright colors, "
        # ponytail: VLM on the rain-dance test reported soft focus, blue
        # cast, crushed blacks, highlight banding/oversaturation. None of
        # those are covered by "blurry"/"flat colors" alone.
        "out of focus, soft focus, blurry focus, hazy, bloom, motion blur, "
        "colour cast, color cast, blue tint, cold cast, underexposed, "
        "crushed blacks, oversaturated, banding, gradient banding, "
        "deformed face, ugly face, distorted face, head out of frame, cropped head, "
        "head cut off, decapitated, faceless, no face, 3d render"
        + (f", {_neg_extra}" if _neg_extra else "")
    )

    scene_num = scene.get("scene_number", index + 1)

    # HARD ANIME LOCK (2D anime only, never photoreal)
    narration_focus = scene.get("narration") or scene.get("dialogue") or ""
    focus_words = " ".join(narration_focus.strip().split()[:14])
    if focus_words:
        prompt_text = f"{prompt_text}, depicting: {focus_words}"
    prop_tags = props_for_scene(scene)
    if prop_tags:
        prompt_text = f"{prompt_text}, {prop_tags}"
    # Setting bible: world-building environments (white-sky city, Vethmore).
    # ponytail: the world is a DEFAULT, not an opt-in. This gate used to add the
    # environment only when the scene text happened to contain "white sky",
    # "city" or "fog", so every other scene got NO world tags at all and Qwen
    # filled the gap with its own default: bright suburban daylight. That is how
    # a sunless gothic city render came out with a blonde schoolgirl under a
    # blue sky. The series is set in the copy, so white_sky_city is the default
    # and Vethmore (the original) is the explicit opt-out.
    settings = CHAR_BIBLE.get("settings", {})
    scene_text = " ".join([scene.get("narration", ""), scene.get("dialogue", ""),
                           scene.get("image_prompt", "")]).lower()
    _vethmore_words = ("vethmore", "coal smoke", "morning", "kitchen")
    _skey = "vethmore" if any(w in scene_text for w in _vethmore_words) \
        else "white_sky_city"
    _vtags = settings.get(_skey, {}).get("visual_tags", "")
    if _vtags:
        prompt_text = f"{prompt_text}, {_vtags}"
    # Shot preset direction (storyboard discipline)
    shot = " ".join(x for x in [scene.get("shot_size", ""), scene.get("angle", ""),
                                scene.get("mood", "") + " mood" if scene.get("mood") else ""]
                    if x).strip()
    if shot:
        prompt_text = f"{prompt_text}, {shot} shot"
    # ponytail: framing follows SHOT SIZE, not a blanket full-body rule.
    # "full body, head to boots" in a 1344x768 landscape frame forces the
    # model to fill frame width with torso and push the head out — exactly
    # the torso-only close-ups that shipped. Wides keep head-to-toe (user
    # mandate); close-up/medium get head-first portrait composition.
    # Close-up companions (suffix "c") serve lips.
    if framing and characters_in_scene:
        _shot = _shot_norm(scene)
        # ponytail: no shot_size used to land in the full-body else-branch, so
        # every scene the LLM left un-sized (40% of cached scenes) got
        # "head to boots" and a ~90px face. Un-sized defaults to medium now;
        # only an EXPLICIT wide/establishing intent earns full body.
        if not _shot:
            _shot = "medium"
        if _shot == "close-up":
            prompt_text = (f"{prompt_text}, close-up portrait, face fills most of frame, "
                           "head and shoulders, eyes and expression dominant, "
                           "face large and centered, head fully inside frame, "
                           "generous headroom above head, not torso shot, not waist-up")
            negative += (", torso shot, torso only, waist-up crop, waist up only, "
                         "body shot without face, midsection, hips, torso filling frame")
        elif _shot == "medium":
            prompt_text = (f"{prompt_text}, medium shot chest-up, face large and centered, "
                           "head and shoulders prominent, not a torso shot, "
                           "head fully inside frame, generous headroom above head")
            negative += (", torso shot, torso only, waist-up crop, waist up only, "
                         "body shot without face, midsection, hips, torso filling frame")
        else:
            prompt_text = (f"{prompt_text}, full body, head to boots, complete figure head to toe, "
                           "head fully inside frame, face clearly visible, generous headroom above head")
    # P2: pose preset (scene["pose"]) — deterministic posture vocab.
    _pose = pose_for_scene(scene)
    if _pose:
        prompt_text = f"{prompt_text}, {_pose}"

    # ANIME DNA (researched): hard cel-shadow bands, weighted ink lines,
    # character rooted IN a painted environment, disciplined palette
    _style = ANIMATION_STYLES[_animation_style(scene)]
    prompt_text = (
        "2d anime, masterpiece, best quality, absurdres, highres, "
        "detailed face, detailed eyes, sharp pronounced facial structure, "
        "defined jawline and cheekbones, crisp facial detail, "
        f"{prompt_text}, "
        "character standing in detailed painted environment, "
        "figure and background in same scene, environmental storytelling, "
        f"{_style['still']}, "
        "hand-drawn linework with natural weight variation, crisp ink contours, clean line art, "
        "2d animation, key visual, flat color palette, sakuga motion, "
        "two-tone cel shading, hard-edged shadow shapes, flat restrained local colors, "
        "limited harmonious palette, jewel tones, "
        "motivated key light with rim lighting, cinematic composition, "
        "studio quality, broadcast quality, professional anime, "
        # ponytail: "selective focus" + "film grain" read as blur/soft-focus
        # requests and were in the positive block (VLM: soft, 1.5% face).
        # Sharpness is asked for explicitly instead.
        "sharp focus, crisp edges, high micro-contrast, "
        "clean neutral colour grade, even exposure, no colour cast, "
        "readable silhouette, clear face and costume boundaries, "
        "8k resolution, ultra detailed"
    )
    # ANTI-CGI DRIFT: explicitly ban 3D render artifacts (they creep back otherwise)
    negative = (negative + ", photorealistic, live action, live-action, pixar, "
                "disney, western cartoon, 3d render, cgi, unreal engine, blender render, "
                "photorealistic skin, oily skin, subsurface scattering, "
                "volumetric 3d shadows, realistic skin texture, 3d ai puppet")

    save_prefix = f"ch{chapter_num:03d}_s{scene_num:02d}{suffix}_{uuid.uuid4().hex}"
    # m4: watch prompt bloat (SDXL CLIP truncated ~77 tokens/encoder;
    # Qwen3-VL TE takes far longer context, length log still useful).
    log(f"  Still prompt chars: {len(prompt_text)} (scene {scene_num}{suffix})", 3)
    # Portrait-native for vertical platforms so nothing is squeezed/cropped
    out_w, out_h = get_output_dims()
    if out_h > out_w:
        gen_w, gen_h = 768, 1344
    else:
        gen_w, gen_h = 1344, 768
    seed = int(CONFIG.get("image_seed_base", 2000)) + chapter_num * 1000 + scene_num + seed_offset

    # ponytail: sheet anchor — character scenes start from the sheet front
    # (I2I) so faces stay on-model across the episode; establishing
    # shots (no cast) stay pure T2I.
    _anchor, _sdenoise = None, 1.0
    _sano = [c.lower().replace(" ", "_") for c in (scene.get("characters", []) or [])]
    # A Qwen-native character LoRA is a BETTER identity source than the
    # anchor, and the anchor is actively harmful next to it: the sheet is a
    # character card on flat grey, so I2I at any denoise drags that studio
    # backdrop over the scene (verified across denoise 0.55/0.7/0.85 and
    # span 0.30/0.55). LoRA present -> pure T2I, identity from the LoRA.
    _qwen_lora = None
    _is_qwen_dit = "qwen" in str(CONFIG.get("checkpoint", "")).lower()
    if _sano and _is_qwen_dit:
        for _l in sorted(f for _d in _comfy_dirs("models") if (_d / "loras").exists()
                         for f in (_d / "loras").glob(f"{_sano[0]}*.safetensors")):
            if _lora_is_qwen(_l):
                _qwen_lora = _l
                break
        if _qwen_lora:
            log(f"  Qwen LoRA identity, skipping sheet anchor: {_qwen_lora.name}", 2)
    # ponytail: on a Qwen DiT the anchor is never used, LoRA or not. Measured
    # on ch001: five consecutive the_man_with_the_box scenes all anchored from
    # the same sheet front at denoise 0.7 and came back at pHash distance 0-2 —
    # one picture repeated, which is what tripped the duplicate-still gate. At
    # that denoise the anchor outvotes the prompt (no box in the box scene, no
    # vials in the vials scene) and drags the sheet's flat backdrop in. The
    # bible's danbooru_tags already carry identity in the text prompt, so pure
    # T2I keeps the character AND obeys the shot. Kept for the legacy non-Qwen
    # path, where none of this was measured.
    if _sano and not _qwen_lora and not _is_qwen_dit:
        _sp = ROOT / "characters" / "sheets" / f"{_sano[0]}_front.png"
        if _sp.exists():
            try:
                # ponytail: cover-crop the anchor to scene aspect, biased to the
                # TOP. Sheets are full-body portraits (768x1024), the scene is
                # landscape (1344x768), so a CENTER crop lands on the hips —
                # every character still came out as a headless torso, and it
                # shipped silently because the VLM face gate was dead. The head
                # sits in the top ~12% of a sheet, so anchor there.
                # T2I fallback on any error.
                from PIL import Image as _PIL
                _im = _PIL.open(_sp).convert("RGB")
                # Take head+shoulders FIRST. Cover-cropping the whole sheet to
                # landscape keeps the sheet's flat backdrop, and at anchor
                # denoise the I2I then paints that backdrop over the scene —
                # a head-only crop carries identity with almost no bg to
                # inherit, so the prompt supplies the environment.
                _span = float(CONFIG.get("sheet_anchor_head_span", 0.55))
                _im = _im.crop((0, 0, _im.width, max(1, int(_im.height * _span))))
                _sc = max(gen_w / _im.width, gen_h / _im.height)
                _im = _im.resize((int(_im.width * _sc + 0.5),
                                  int(_im.height * _sc + 0.5)), _PIL.LANCZOS)
                _x = (_im.width - gen_w) // 2
                _y = int((_im.height - gen_h)
                         * float(CONFIG.get("sheet_anchor_head_frac", 0.06)))
                _im = _im.crop((_x, _y, _x + gen_w, _y + gen_h))
                _ac = ROOT / "_temp" / f"anchor_{_sano[0]}_s{scene_num:02d}.png"
                _ac.parent.mkdir(parents=True, exist_ok=True)
                _im.save(_ac)
                _anchor = stage_comfy_input(str(_ac))
                _sdenoise = float(CONFIG.get("sheet_anchor_denoise", 0.55))
            except Exception as e:
                log(f"  [WARN] Sheet anchor skipped ({e})", 2)

    def build_workflow():
        # ponytail: character LoRA (edvyn ep5 proven: trigger + description
        # summons him on-model). Convention: models/loras/<key>*.safetensors.
        # Qwen-Image-2.1 (DiT): UNETLoader/UnetLoaderGGUF + CLIPLoader + VAELoader.
        # Legacy SDXL checkpoint path kept for old caches only.
        _ckpt = str(CONFIG.get("checkpoint", ""))
        _is_qwen = "qwen" in _ckpt.lower()
        _unet_cls = "UnetLoaderGGUF" if _ckpt.lower().endswith(".gguf") else "UNETLoader"
        _te = str(CONFIG.get("qwen_text_encoder", "qwen3vl_8b_int8_convrot.safetensors"))
        _vae = str(CONFIG.get("qwen_vae", "qwen_image_2.1_vae_bf16.safetensors"))
        _model_ref, _clip_ref, _extra, _trigger = ["1", 0], ["0", 0], {}, None
        # (LoRA/anchor selection helpers live at module scope — the anchor
        # block above needs the same Qwen-vs-SDXL test)
        for _ck in [c.lower().replace(" ", "_") for c in (scene.get("characters", []) or [])]:
            _hits = sorted(f for _d in _comfy_dirs("models")
                           if (_d / "loras").exists()
                           for f in (_d / "loras").glob(f"{_ck}*.safetensors"))
            # prefer a Qwen-format LoRA when the DiT is Qwen (sorted() alone
            # would pick the older SDXL file alphabetically)
            if _hits and _is_qwen:
                _qwen_hits = [f for f in _hits if _lora_is_qwen(f)]
                _hits = _qwen_hits or _hits
            if _hits:
                if _is_qwen and not _lora_is_qwen(_hits[-1]):
                    log(f"  LoRA skipped on Qwen DiT (SDXL-only): {_hits[-1].name}", 2)
                    break
                _ls = float(CONFIG.get("lora_strength", 0.7))
                _extra["20"] = {"class_type": "LoraLoader",
                                 "inputs": {"model": ["1", 0], "clip": ["0", 0],
                                            "lora_name": _hits[-1].name,
                                            "strength_model": _ls, "strength_clip": _ls}}
                _model_ref, _clip_ref, _trigger = ["20", 0], ["20", 1], _ck
                log(f"  LoRA: {_hits[-1].name} @ {_ls}", 2)
                break
        # Qwen native: the trigger is the LoRA's own token, not the file stem.
        # ponytail: only when a LoRA actually loaded ("20" is that node).
        # The configured token belongs to ONE character (ohwx_edvyn) and was
        # being appended to every Qwen prompt — including scenes with no LoRA
        # behind it, which dragged LoRA-less characters toward Edvyn's face.
        if "20" in _extra:
            _trigger = str(CONFIG.get("qwen_lora_trigger", "")).strip() or _trigger
        _ptest = prompt_text + (f", {_trigger}" if _trigger else "")
        if _is_qwen:
            wf = {
                "1": ({"class_type": "UnetLoaderGGUF",
                       "inputs": {"unet_name": _ckpt}}
                      if _unet_cls == "UnetLoaderGGUF" else
                      {"class_type": "UNETLoader",
                       "inputs": {"unet_name": _ckpt, "weight_dtype": "default"}}),
                 "0": {"class_type": "CLIPLoader",
                       "inputs": {"clip_name": _te, "type": "qwen_image",
                                  "device": str(CONFIG.get(
                                      "still_encoder_device", "default"))}},
                "7": {"class_type": "VAELoader",
                      "inputs": {"vae_name": _vae}},
                 "2": {"class_type": "TextEncodeQwenImage21",
                       "inputs": {"prompt": _ptest, "negative_prompt": negative,
                                  "clip": _clip_ref, "vae": ["7", 0],
                                  # INT, multiples of 32; 0 = keep each ref at own size.
                                  "resolution": 1024}},
                "4": ({"class_type": "VAEEncode",
                       "inputs": {"pixels": ["10", 0], "vae": ["7", 0]}}
                      if _anchor else
                      {"class_type": "EmptyLatentImage",
                       "inputs": {"width": gen_w, "height": gen_h, "batch_size": 1}}),
                 "5": {"class_type": "KSampler",
                       "inputs": {"seed": seed,
                                  "steps": int(CONFIG.get("auto_tune", {}).get("image_steps", 25)),
                                  "cfg": float(CONFIG.get("image_cfg", 1.0)),
                                  "sampler_name": str(CONFIG.get("image_sampler", "euler")),
                                  "scheduler": str(CONFIG.get("image_scheduler", "simple")),
                                  "denoise": _sdenoise, "model": _model_ref,
                                  "positive": ["2", 0], "negative": ["2", 1],
                                  "latent_image": ["4", 0]}},
                "6": {"class_type": "VAEDecode",
                      "inputs": {"samples": ["5", 0], "vae": ["7", 0]}},
                "7b": {"class_type": "SaveImage",
                       "inputs": {"filename_prefix": save_prefix, "images": ["6", 0]}},
            }
            if _anchor:
                wf["10"] = {"class_type": "LoadImage", "inputs": {"image": _anchor}}
            wf.update(_extra)
            return wf
        # Legacy SDXL checkpoint path (pre-Qwen caches only).
        _model_ref, _clip_ref = ["1", 0], ["1", 1]
        if "20" in _extra:
            _extra["20"]["inputs"]["clip"] = ["1", 1]
        wf = {
            "1": {"class_type": "CheckpointLoaderSimple",
                  "inputs": {"ckpt_name": CONFIG["checkpoint"]}},
            "2": {"class_type": "CLIPTextEncode",
                  "inputs": {"text": _ptest, "clip": _clip_ref}},
            "3": {"class_type": "CLIPTextEncode",
                  "inputs": {"text": negative, "clip": _clip_ref}},
            "4": ({"class_type": "VAEEncode",
                   "inputs": {"pixels": ["10", 0], "vae": ["1", 2]}}
                  if _anchor else
                  {"class_type": "EmptyLatentImage",
                   "inputs": {"width": gen_w, "height": gen_h, "batch_size": 1}}),
            "5": {"class_type": "KSampler",
                  "inputs": {"seed": seed,
                             "steps": int(CONFIG.get("auto_tune", {}).get("image_steps", 25)),
                             "cfg": float(CONFIG.get("image_cfg", 1.0)),
                             "sampler_name": str(CONFIG.get("image_sampler", "euler")),
                             "scheduler": str(CONFIG.get("image_scheduler", "simple")),
                             "denoise": _sdenoise, "model": _model_ref,
                             "positive": ["2", 0], "negative": ["3", 0],
                             "latent_image": ["4", 0]}},
            "6": {"class_type": "VAEDecode",
                  "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
            "7": {"class_type": "SaveImage",
                  "inputs": {"filename_prefix": save_prefix, "images": ["6", 0]}},
        }
        if _anchor:
            wf["10"] = {"class_type": "LoadImage", "inputs": {"image": _anchor}}
        wf.update(_extra)
        return wf

    def submit(wf):
        result = http_post_json(f"{CONFIG['comfyui_url']}/prompt",
                                {"prompt": wf, "client_id": str(uuid.uuid4())}, timeout=30)
        entry = _comfy_wait(result["prompt_id"], 120, 3, "still")
        if not entry:
            return None
        for out in entry.get("outputs", {}).values():
            if out.get("images"):
                return out["images"][0]["filename"]
        return None

    return submit(build_workflow())

# --- Character Sheets (model-sheet consistency bible) -----------------
SHEET_VIEWS = [
    ("front", "front view bust portrait, facing viewer, symmetrical, face fully visible looking at viewer, eyes open"),
    ("threequarter", "three-quarter view bust portrait, head turned slightly left, face fully visible, eyes open"),
    ("profile", "full side profile view bust portrait, facing right"),
    ("back", "back three-quarter view bust portrait, looking over shoulder"),
    ("fullbody", "full body standing portrait, facing viewer, neutral pose, head to boots"),
    ("closeup", "extreme close-up face portrait, detailed eyes, face fully visible looking at viewer, eyes open"),
]
# ponytail: angle views need room to rotate (0.75); near-front views stay
# tight to the anchor (0.6). Uniform 0.6 collapsed everything to busts.
SHEET_DENOISE = {"front": 0.6, "threequarter": 0.6, "profile": 0.75, "back": 0.75,
                 "fullbody": 0.75, "closeup": 0.6}


def sheet_seed(char_key):
    keys = list((CHAR_BIBLE.get("characters", {}) or {}).keys())
    return 5000 + (keys.index(char_key) if char_key in keys else len(char_key)) * 17


def generate_character_sheet(char_key):
    """6-view model sheet for one character. Skips if sheet exists."""
    sheets_dir = ROOT / "characters" / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    out = sheets_dir / f"{char_key}_sheet.png"
    if out.exists():
        return out
    char_data = (CHAR_BIBLE.get("characters", {}) or {}).get(char_key, {})
    # ponytail: BOTH tag sets (prompt_tags alone drops age/body words the
    # model needs; danbooru alone drops costume detail). Never say
    # "reference/model sheet" — the image model renders collages instead.
    base = ", ".join(t for t in (char_data.get("prompt_tags", ""),
                                 char_data.get("danbooru_tags", "")) if t).strip()
    if not base:
        log(f"  [WARN] No bible tags for {char_key}, sheet skipped")
        return None
    neg = ("worst quality, low quality, blurry, deformed, 3d render, cgi, "
           "photorealistic, multiple people, multiple faces, collage, grid, "
           "expression sheet, turnaround, sketch, multiple views, crowd, text, watermark")
    # ponytail: fullbody FIRST as the I2I anchor — a bust anchor has no
    # body/angle info to reveal, so every view collapsed back to busts.
    _vdir = dict(SHEET_VIEWS)
    _order = ["fullbody", "front", "threequarter", "profile", "back", "closeup"]
    made, base_path = {}, None
    for vname in _order:
        vdir = _vdir[vname]
        if should_stop():
            return None
        set_progress("sheets", _order.index(vname) + 1, len(_order), f"{char_key} {vname}")
        prompt = (f"2d anime, single clean portrait, {vdir}, {base}, "
                  "plain light gray background, no scenery, single character, solo, "
                  "one face only, sharp pronounced facial structure, defined jawline and "
                  "cheekbones, crisp facial detail, neutral expression, consistent character "
                  "design, official anime art, "
                  "clean line art, two-tone cel shading, detailed face, detailed eyes")
        seed = sheet_seed(char_key) + _order.index(vname)
        # ponytail: I2I anchor — fullbody locks identity for the rest.
        # 2-pass refine (poor-man's FaceDetailer, core nodes only — Civitai
        # needs login, Impact needs a detector that fails on anime):
        # pass 1 composes, pass 2 re-renders at 0.35 with a face prompt.
        face_prompt = (f"2d anime, sharp detailed face, crisp facial features, "
                       f"detailed eyes, refined face, {base}, high quality, very aesthetic")
        latent_node = {"class_type": "EmptyLatentImage",
                       "inputs": {"width": 896, "height": 1152, "batch_size": 1}}
        denoise, extra_nodes = 1.0, {}
        if base_path is not None:
            staged_base = stage_comfy_input(base_path)
            extra_nodes["10"] = {"class_type": "LoadImage",
                                 "inputs": {"image": staged_base}}
            latent_node = {"class_type": "VAEEncode",
                           "inputs": {"pixels": ["10", 0], "vae": ["30", 0]}}
            denoise = SHEET_DENOISE.get(vname, 0.6)
        _sckpt = str(CONFIG.get("checkpoint", ""))
        _s_te = str(CONFIG.get("qwen_text_encoder", "qwen3vl_8b_int8_convrot.safetensors"))
        _s_vae = str(CONFIG.get("qwen_vae", "qwen_image_2.1_vae_bf16.safetensors"))
        wf = {
            "1": ({"class_type": "UnetLoaderGGUF",
                   "inputs": {"unet_name": _sckpt}}
                  if _sckpt.lower().endswith(".gguf") else
                  {"class_type": "UNETLoader",
                   "inputs": {"unet_name": _sckpt, "weight_dtype": "default"}}),
            "0": {"class_type": "CLIPLoader",
                  "inputs": {"clip_name": _s_te, "type": "qwen_image", "device": "cpu"}},
            "30": {"class_type": "VAELoader",
                   "inputs": {"vae_name": _s_vae}},
             "2": {"class_type": "TextEncodeQwenImage21",
                   "inputs": {"prompt": prompt, "negative_prompt": neg,
                              "clip": ["0", 0], "vae": ["30", 0],
                              "resolution": 1024}},
             "11": {"class_type": "TextEncodeQwenImage21",
                    "inputs": {"prompt": face_prompt, "negative_prompt": neg,
                               "clip": ["0", 0], "vae": ["30", 0],
                               "resolution": 1024}},
            "4": latent_node,
            "5": {"class_type": "KSampler",
                   "inputs": {"seed": seed,
                              "steps": int(CONFIG.get("auto_tune", {}).get("image_steps", 25)),
                              "cfg": float(CONFIG.get("image_cfg", 1.0)),
                              "sampler_name": str(CONFIG.get("image_sampler", "euler")),
                              "scheduler": str(CONFIG.get("image_scheduler", "simple")),
                              "denoise": denoise, "model": ["1", 0],
                              "positive": ["2", 0], "negative": ["2", 1],
                              "latent_image": ["4", 0]}},
            "6": {"class_type": "VAEDecode",
                  "inputs": {"samples": ["5", 0], "vae": ["30", 0]}},
            "8": {"class_type": "VAEEncode",
                  "inputs": {"pixels": ["6", 0], "vae": ["30", 0]}},
            "9": {"class_type": "KSampler",
                   "inputs": {"seed": seed + 999,
                              "steps": int(CONFIG.get("auto_tune", {}).get("image_steps", 25)),
                              "cfg": float(CONFIG.get("image_cfg", 1.0)),
                              "sampler_name": str(CONFIG.get("image_sampler", "euler")),
                              "scheduler": str(CONFIG.get("image_scheduler", "simple")),
                              "denoise": 0.35, "model": ["1", 0],
                              "positive": ["11", 0], "negative": ["11", 1],
                              "latent_image": ["8", 0]}},
            "12": {"class_type": "VAEDecode",
                   "inputs": {"samples": ["9", 0], "vae": ["30", 0]}},
            "7": {"class_type": "SaveImage",
                  "inputs": {"filename_prefix": f"sheet_{char_key}_{vname}_{uuid.uuid4().hex}",
                             "images": ["12", 0]}},
        }
        wf.update(extra_nodes)
        log(f"  Sheet {char_key}: {vname}...", 2)
        try:
            result = http_post_json(f"{CONFIG['comfyui_url']}/prompt",
                                    {"prompt": wf, "client_id": str(uuid.uuid4())}, timeout=30)
            prompt_id = result["prompt_id"]
            got = _comfy_output_filename(_comfy_wait(prompt_id, 120, 3, "sheet"))
            src = find_comfy_file(got) if got else None
            if src is None:
                log(f"  [WARN] Sheet view missing: {char_key} {vname}", 2)
                continue
            dst = sheets_dir / f"{char_key}_{vname}.png"
            shutil.copy2(src, dst)
            made[vname] = dst
            if base_path is None:
                base_path = str(dst)  # fullbody anchors the rest
        except (ComfyUIError, Exception) as e:
            log(f"  [WARN] Sheet view failed: {char_key} {vname} ({str(e)[:100]})", 2)
    _tiled = [(v, made[v]) for v, _ in SHEET_VIEWS if v in made]
    if len(_tiled) < 2:
        return None
    # ponytail: ordered + labeled panels (FRONT first). Absolute fontfile —
    # font names segfault this ffmpeg build (hook lesson).
    _ff = "C\\:/Windows/Fonts/arial.ttf" if Path("C:/Windows/Fonts/arial.ttf").exists() else "C\\:/Windows/Fonts/impact.ttf"
    _labs = []
    for vname, m in _tiled:
        _lab = m.parent / f"{m.stem}_lab.png"
        _tag = vname.replace("_", " ").upper()
        r = subprocess.run(
            [CONFIG["ffmpeg"], "-y", "-i", str(m), "-vf",
             f"drawtext=text='{_tag}':fontfile='{_ff}':fontsize=44:fontcolor=white:"
             f"x=24:y=24:box=1:boxcolor=black@0.6:boxborderw=14",
             str(_lab)], capture_output=True, timeout=60)
        _labs.append(str(_lab) if r.returncode == 0 and _lab.exists() else str(m))
    ins, filt = [], []
    for idx, m in enumerate(_labs):
        ins += ["-i", str(m)]
        filt.append(f"[{idx}]scale=768:1024:force_original_aspect_ratio=decrease,"
                    f"pad=768:1024:(ow-iw)/2:(oh-ih)/2:color=0xE8E8E8[a{idx}]")
    # ponytail: ffmpeg tile takes ONE input in v9 — xstack the grid instead.
    _lay = "|".join(f"{768 * (i % 3)}_{1024 * (i // 3)}" for i in range(len(_labs)))
    filt.append(f"{''.join(f'[a{i}]' for i in range(len(_labs)))}"
                f"xstack=inputs={len(_labs)}:layout={_lay}")
    r = subprocess.run([CONFIG["ffmpeg"], "-y", *ins,
                        "-filter_complex", ",".join(filt), str(out)],
                       capture_output=True, timeout=120)
    return out if r.returncode == 0 and out.exists() else None


def ensure_character_sheets(char_keys):
    """Generate missing sheets for cast. Called once per episode, pre-stills."""
    for k in char_keys or []:
        if should_stop():
            return
        key = (k or "").lower().replace(" ", "_")
        if not key:
            continue
        if not (ROOT / "characters" / "sheets" / f"{key}_sheet.png").exists():
            log(f"  Character sheet: {key}...")
            generate_character_sheet(key)
        build_character_page(key)


def build_character_page(char_key):
    """Single dossier page: sheet + views + bio + prompt tags + voice."""
    import html as _h
    chars = (CHAR_BIBLE.get("characters", {}) or {})
    data = chars.get(char_key, {})
    if not data:
        return None
    pages = ROOT / "characters" / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    out = pages / f"{char_key}.html"

    def _voice_file():
        try:
            ref = str(CONFIG.get("character_voices", {}).get(char_key, ""))
            name = Path(ref).name if ref else ""
            cand = ROOT / "characters" / "voices" / name
            if name and cand.exists():
                return f"../voices/{name}"
        except Exception:
            pass
        return ""

    _skip = {"prompt_tags", "danbooru_tags", "negative_tags"}
    _rows = "".join(
        f"<tr><th>{_h.escape(str(k).replace('_', ' ').title())}</th>"
        f"<td>{_h.escape(str(v))}</td></tr>"
        for k, v in data.items()
        if not k.startswith("_") and k not in _skip and v)
    _views = "".join(
        f'<figure><img loading="lazy" src="../sheets/{char_key}_{v}.png" alt="{v}">'
        f"<figcaption>{v.replace('_', ' ').upper()}</figcaption></figure>"
        for v, _ in SHEET_VIEWS
        if (ROOT / "characters" / "sheets" / f"{char_key}_{v}.png").exists())
    _voice = _voice_file()
    _audio = (f'<audio controls preload="none" src="{_voice}"></audio>' if _voice
              else "<p><i>No voice sample.</i></p>")
    _tags = _h.escape(data.get("prompt_tags", ""))
    _neg = _h.escape(data.get("negative_tags", ""))
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_h.escape(data.get('full_name', char_key))} — Character Dossier</title>
<style>:root{{color-scheme:dark}}body{{background:#141118;color:#e8e2f0;font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:24px}}h1{{margin:0}}h1 small{{color:#9a8fb0;font-weight:400}}.role{{color:#c9a7eb}}img.sheet{{width:100%;border:1px solid #3a3348;border-radius:8px}}.views{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}figure{{margin:0}}figure img{{width:100%;border:1px solid #3a3348;border-radius:6px}}figcaption{{text-align:center;color:#9a8fb0;font-size:13px}}table{{border-collapse:collapse;width:100%;margin:16px 0}}th,td{{border:1px solid #3a3348;padding:8px 10px;text-align:left;vertical-align:top}}th{{width:180px;color:#c9a7eb}}pre{{background:#1e1a28;padding:12px;border-radius:6px;white-space:pre-wrap;word-break:break-word}}button{{background:#5b3f8c;color:#fff;border:0;border-radius:6px;padding:8px 16px;cursor:pointer}}audio{{width:100%;margin:8px 0}}a{{color:#c9a7eb}}</style></head>
<body><p><a href="index.html">← All characters</a></p>
<h1>{_h.escape(data.get('full_name', char_key))} <small>{_h.escape(str(data.get('age', '')))}</small></h1>
<p class="role">{_h.escape(str(data.get('role', '')))}</p>
<h2>Model sheet</h2><img class="sheet" src="../sheets/{char_key}_sheet.png" alt="model sheet">
<h2>Views</h2><div class="views">{_views or '<p><i>Views generating.</i></p>'}</div>
<h2>Voice</h2>{_audio}
<h2>Prompt tags <button onclick="navigator.clipboard.writeText(document.getElementById('pt').innerText)">Copy</button></h2>
<pre id="pt">{_tags}</pre>
<h2>Negative tags</h2><pre>{_neg}</pre>
<h2>Bible</h2><table>{_rows}</table>
<p><a href="index.html">← All characters</a></p></body></html>"""
    out.write_text(page, encoding="utf-8")

    _cards = []
    for ck, cd in chars.items():
        _thumb = (f"../sheets/{ck}_sheet.png"
                  if (ROOT / "characters" / "sheets" / f"{ck}_sheet.png").exists() else "")
        _img = f'<img src="{_thumb}" style="width:100%;border-radius:6px">' if _thumb else ""
        _cards.append(
            f'<a href="{ck}.html" style="text-decoration:none;color:inherit">'
            f"<div style='border:1px solid #3a3348;border-radius:8px;padding:12px'>{_img}"
            f"<h3>{_h.escape(cd.get('full_name', ck))}</h3>"
            f"<p class='role'>{_h.escape(str(cd.get('role', '')))}</p></div></a>")
    (pages / "index.html").write_text(
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Characters</title><style>:root{color-scheme:dark}body{background:#141118;color:#e8e2f0;"
        "font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:24px}"
        ".grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.role{color:#c9a7eb}</style></head>"
        "<body><h1>Sinner's World — Characters</h1><div class='grid'>"
        + "".join(_cards) + "</div></body></html>", encoding="utf-8")
    return out

# --- ComfyUI Paths + H3 Video Generator ----------------------------
def _model_roots():
    """Known ComfyUI model roots (weights live here, not in input staging)."""
    return [Path(_home("AppData", "Local", "Comfy-Desktop", "ComfyUI-Shared", "models")),
            Path(_home("AppData", "Local", "Comfy-Desktop", "ComfyUI-Installs", "Sinner's World", "ComfyUI", "models"))]


def _comfy_dirs(kind):
    """All known ComfyUI input/output roots (backend moves between launches).

    ponytail: explicit list, not probing — ComfyUI exposes no dir-query API.
    """
    seen, out = set(), []
    for key in (f"comfyui_{kind}", f"comfyui_{kind}_fallback"):
        d = CONFIG.get(key)
        if d and d not in seen:
            seen.add(d)
            out.append(Path(d))
    base = Path(_home("AppData", "Local", "Comfy-Desktop"))
    for extra in [base / "ComfyUI-Shared" / kind,
                  base / "ComfyUI-Installs" / "Sinner's World" / "ComfyUI" / kind,
                  base / "ComfyUI-Installs" / "ComfyUI" / "ComfyUI" / kind]:
        if str(extra) not in seen and extra.exists():
            seen.add(str(extra))
            out.append(extra)
    return out


def find_comfy_latent(prefix):
    """Locate a SaveLatent output (ComfyUI appends _00001 counter).

    Copies it into every input dir too — LoadLatent reads inputs while
    SaveLatent writes outputs. Returns the filename or None.
    """
    if not prefix:
        return None
    best = None
    for d in _comfy_dirs("output"):
        try:
            cands = sorted(d.glob(prefix + "*.latent"),
                           key=lambda p: p.stat().st_mtime)
            if cands and (best is None or
                          cands[-1].stat().st_mtime > best.stat().st_mtime):
                best = cands[-1]
        except Exception:
            pass
    if best is None:
        return None
    return stage_comfy_input(best)


def find_comfy_file(filename):
    """Locate a ComfyUI output file across all known output dirs."""
    if not filename:
        return None
    for d in _comfy_dirs("output"):
        p = d / filename
        if p.exists():
            return p
    return None
def stage_comfy_input(src_path):
    src_path = Path(src_path)
    digest = _file_fingerprint(src_path)["sha256"]
    name = f"{src_path.stem}_{digest}{src_path.suffix}"
    inputs = _comfy_dirs("input")
    if not inputs:
        raise RuntimeError("No ComfyUI input directory configured")
    for input_dir in inputs:
        input_dir.mkdir(parents=True, exist_ok=True)
        dst = input_dir / name
        if not dst.is_file() or _file_fingerprint(dst)["sha256"] != digest:
            shutil.copy2(src_path, dst)
        if _file_fingerprint(dst)["sha256"] != digest:
            raise RuntimeError(f"ComfyUI input verification failed: {dst}")
    return name
def is_motion_scene(scene):
    """True when characters are in motion -> deserves real video."""
    chars = scene.get("characters", [])
    text = " ".join([scene.get("narration", ""), scene.get("dialogue", ""),
                     scene.get("animation_hint", ""), scene.get("type", "")]).lower()
    motion_kw = ["walk", "run", "mov", "turn", "open", "close", "fall", "rise",
                 "chase", "fight", "grab", "hold", "take", "look", "watch",
                 "smoke", "flicker", "rain", "flow", "fly", "ride", "enter",
                 "exit", "arriv", "escap", "attack", "nod", "shak", "smil",
                 "laugh", "cry", "shout", "whisper", "hand", "eye", "head",
                 "step", "reach", "push", "pull", "danc", "burn", "chase"]
    return bool(chars) and any(k in text for k in motion_kw)


# --- Video Generator (MiniMax H3 Ref2VA pruned-int8, Tomw852 recipe) --
def h3_dims(quality=None):
    """H3 dims per tier (divisible by 32). Fast 540p draft, final 720p."""
    q = (quality or CONFIG.get("quality", "fast")).lower()
    if q == "final":
        return 1280, 720
    return 960, 544


def _h3_cfg(quality: str) -> dict:
    """Resolve H3 config for quality tier, with fast defaults.

    The engine settings now follow Comfy-Org's `video_minimax_h3_r2v`
    template, which was run unmodified and DID preserve the reference still
    (see _h3_lora_chain). What changed versus the old values: the int8
    video VAE, 20 steps, and the text encoder on the GPU rather than the CPU.

    Resolution is NOT raised: the official template runs at 0.4 MP (864x480),
    SMALLER than the 960x544 this used, and it worked there — so canvas size
    was never the cause.
    """
    q = (quality or "fast").lower()
    if q == "final":
        return {
            "checkpoint": CONFIG.get("h3_final_checkpoint", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
            "text_encoder": CONFIG.get("h3_text_encoder", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
            "vae": CONFIG.get("h3_vae", "minimax_h3_video_vae_int8_convrot.safetensors"),
            "audio_vae": CONFIG.get("h3_audio_vae", "minimax_h3_audio_vae_fp32.safetensors"),
            "steps": int(CONFIG.get("h3_final_steps", 20)),
            "frames": int(CONFIG.get("h3_final_frames", 243)),
            "fps": int(CONFIG.get("h3_final_fps", 24)),
            "width": 1280, "height": 720,
            "sampler": str(CONFIG.get("h3_sampler", "res_multistep")),
            "scheduler": str(CONFIG.get("h3_scheduler", "simple")),
            "encoder_device": str(CONFIG.get("h3_encoder_device", "default")),
            "turbo_lora": CONFIG.get("h3_turbo_lora", ""),
        }
    return {
        "checkpoint": CONFIG.get("h3_checkpoint", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
        "text_encoder": CONFIG.get("h3_text_encoder", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
        "vae": CONFIG.get("h3_vae", "minimax_h3_video_vae_int8_convrot.safetensors"),
        "audio_vae": CONFIG.get("h3_audio_vae", "minimax_h3_audio_vae_fp32.safetensors"),
        "steps": int(CONFIG.get("h3_steps", 20)),
        "frames": int(CONFIG.get("h3_frames", 124)),
        "fps": int(CONFIG.get("h3_fps", 24)),
        "width": 960, "height": 544,
        "sampler": str(CONFIG.get("h3_sampler", "res_multistep")),
        "scheduler": str(CONFIG.get("h3_scheduler", "simple")),
        "encoder_device": str(CONFIG.get("h3_encoder_device", "default")),
        "turbo_lora": CONFIG.get("h3_turbo_lora", ""),
    }


def _h3_lora_chain(workflow, model_ref, clip_ref, start_id=20, tier="fast"):
    """Attach the official Ref2VA turbo LoRA, model-only.

    REPLACED a 3-deep chain (PDD Acc-8Step + a photoreal-skin LoRA + a camera
    LoRA) loaded through `LoraLoader`, which patched the 32B Qwen3-VL text
    encoder as well as the DiT. That chain was measured NOT to preserve the
    reference image: given a correct still of a man before a burning mill it
    produced a mangled doll face in frame 1, and the result was invariant to
    LoRA subsets, LoRA strength, step count, sampler chain, encoder device
    and reference size.

    The official `video_minimax_h3_r2v` template, run unmodified with its own
    weights, followed the same still correctly. The only substantive
    difference left was this LoRA: Comfy-Org ships a 4-step turbo LoRA built
    for reference-to-video specifically (`minimax_h3_ref2v_turbo_4step_*`),
    loaded model-only so the text encoder is never touched.

    ponytail: if the turbo LoRA is absent we run with NO LoRA rather than
    falling back to the old chain — the old chain is what produced broken
    clips, so a silent fallback would reintroduce the bug.
    """
    clip_ref = clip_ref  # model-only: the clip encoder is never patched
    name = CONFIG.get("h3_turbo_lora",
                      "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors")
    weight = float(CONFIG.get("h3_turbo_strength", 1.0))
    if name and any((r / "loras" / name).exists() for r in _model_roots()):
        workflow[str(start_id)] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": name,
                       "strength_model": weight}}
        log(f"  H3 turbo LoRA: {name} @ {weight}", 2)
        return workflow, [str(start_id), 0], clip_ref
    log(f"  [WARN] H3 turbo LoRA missing (loras/{name}) — running without it",
        1)
    return workflow, model_ref, clip_ref


def _extract_last_frame(clip_path, dest):
    """Pull the final frame of a clip to a PNG. Returns dest or None.

    The continuity relay feeds this into the next scene as a second
    reference, so the encoder sees the character as the *previous* shot
    actually rendered her, not just as some approved still.
    """
    dest = Path(dest)
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [CONFIG["ffmpeg"], "-y", "-v", "error", "-sseof", "-0.5",
             "-i", str(clip_path), "-frames:v", "1", "-q:v", "2", str(dest)],
            capture_output=True, timeout=60)
        if proc.returncode == 0 and dest.is_file() and dest.stat().st_size > 0:
            return dest
        dest.unlink(missing_ok=True)
    except Exception as e:
        log(f"  [WARN] last-frame extract failed for {Path(clip_path).name}: "
            f"{str(e)[:80]}", 2)
    return None


def _h3_references(image_path, relay_frame=None):
    """Build the ref_images dict + the per-reference role sentences.

    MiniMax H3's ReferenceToVideo node takes up to 9 reference images in a
    single `ref_images` dict, and the prompt addresses them POSITIONALLY
    (<Picture 1>, <Picture 2>, ...). The node's own guidance is explicit:
    "assign each reference a job — state which reference drives which part
    of the shot. Explicit assignments tend to work much better."

    So the relay is: <Picture 1> is this shot's keyframe (composition +
    identity anchor); <Picture 2> is the previous shot's final frame, whose
    face / hair / wardrobe / lighting must carry forward. Without a job
    description the encoder has no idea which reference means what.
    """
    refs = {"ref_image_1": ["4", 0]}
    roles = ("<Picture 1> is this shot's keyframe: it sets the composition, "
             "costume and identity for the whole clip.")
    if relay_frame:
        # Node "3", NOT "5" — "5" is the KSampler and the workflow.update()
        # below would silently overwrite a LoadImage parked there, leaving
        # ref_image_2 pointing at a sampler output.
        refs["ref_image_2"] = ["3", 0]
        roles += (" <Picture 2> is the final frame of the previous shot — "
                  "continue from it: the same face, hair, wardrobe, lighting "
                  "and environment, no new character.")
    return refs, roles


def _h3_prompt(scene):
    """The ref2v prompt for one shot: scene description FIRST, then motion.

    The ref2v prompt is a FULL video description, not just a motion note.
    With motion words alone the model has no subject to hold and invents
    one: measured on a correct still of a man before a burning mill, a
    motion-only prompt produced an anime woman in a white dress indoors,
    while this prompt (the same motion text prefixed with the scene's own
    image_prompt) produced the man and the mill.

    Comfy-Org's video_minimax_h3_r2v template does the same — it describes
    its subject as well as the motion. This is the single decisive fix for
    clips that ignored their still.
    """
    anim_hint = scene.get("animation_hint", "")
    cam_move = scene.get("camera_move", "")
    move_txt = {"push-in": "slow push in toward subject",
                "pull-out": "slow pull out revealing surroundings",
                "pan-left": "smooth pan left across the scene",
                "pan-right": "smooth pan right across the scene",
                "tracking": "tracking shot following subject movement",
                "handheld": "subtle handheld sway, nervous tension"}.get(
                    cam_move, anim_hint)
    ambient = "hair and clothing sway gently, light flickers subtly, dust drifts"
    if scene.get("lock_face", True):
        still = ("subtle natural motion, gentle breathing, slight head shifts, "
                 "natural blinking, same face, no morphing, ")
    else:
        still = "natural character motion, fluid movement, "
    motion = (f"subject from <Picture 1>, {move_txt}, {ambient}, {still}"
              "smooth controlled motion, natural physics, realistic weight and "
              "momentum, follow-through motion, cloth and hair respond to "
              "movement and air, feet planted when standing, no sliding, "
              f"steady pace, {ANIMATION_STYLES[_animation_style(scene)]['motion']}")
    desc = str(scene.get("image_prompt", "") or "").strip().rstrip(".")
    # Identity has to be named too. The scene sentence alone ("a mill on fire
    # at night, wide establishing shot") says nothing about WHO is in it, so
    # the model invents a person: measured, the man in a dark coat became a
    # girl in a white dress while the mill stayed correct. Reuse the same
    # bible tags the still builder injects so the two agree on the face.
    ident = []
    for char_name in scene.get("characters", []) or []:
        key = str(char_name).lower().replace(" ", "_")
        cd = (CHAR_BIBLE or {}).get("characters", {}).get(key, {})
        tags = cd.get("danbooru_tags") or cd.get("prompt_tags") or ""
        if not tags:
            bits = [cd.get(k, "") for k in
                    ("hair", "eyes", "clothing", "distinguishing_features")]
            tags = ", ".join(b for b in bits if b)
        if tags:
            ident.append(str(tags).strip())
    lead = ", ".join(x for x in [desc] + ident if x)
    prompt = f"{lead}, {motion}" if lead else motion
    return extend_motion_prompt(prompt, scene)


def generate_h3_clip(image_path, scene, chapter_num, width=None, height=None, length=None,
                     seed_offset=0, relay_frame=None):
    """Generate H3 Ref2VA clip with quality tier + OOM fallback."""
    # ponytail: remember whether the caller pinned the dims. The old
    # fallback re-called _try_h3_clip with the SAME width/height, so an OOM
    # at 1280x720 dropped steps and frames but kept the resolution that
    # caused the OOM — the fallback could not actually recover.
    explicit_dims = width is not None and height is not None
    if not explicit_dims:
        width, height = h3_dims()
    quality = CONFIG.get("quality", "fast")
    fallback = CONFIG.get("_yaml_fallback", True)
    try:
        return _try_h3_clip(image_path, scene, chapter_num, quality, width, height,
                            length, seed_offset, relay_frame)
    except (RuntimeError, MemoryError, ConnectionError) as e:
        if fallback and quality == "final":
            fw, fh = (width, height) if explicit_dims else h3_dims("fast")
            log(f"  [H3] OOM/error on final tier: {e} — falling back to fast "
                f"({fw}x{fh})")
            return _try_h3_clip(image_path, scene, chapter_num, "fast", fw, fh,
                                length, seed_offset, relay_frame)
        raise


def _try_h3_clip(image_path, scene, chapter_num, quality, width, height, length,
                 seed_offset=0, relay_frame=None):
    """Internal: try H3 Ref2VA clip. Returns filename or raises.

    Graph: UNETLoader(int8) + turbo LoRA (model-only) ->
    MiniMaxH3ReferenceToVideo(this shot's keyframe as <Picture 1>, plus the
    previous shot's last frame as <Picture 2> when a relay frame is staged) ->
    the official sampler chain (RandomNoise/BasicGuider/KSamplerSelect/
    BasicScheduler/SamplerCustomAdvanced, res_multistep+simple, 20 steps) ->
    VAEDecode + VAEDecodeAudio -> CreateVideo -> SaveVideo. H3 also generates
    audio, but the episode voice is XTTS, so the audio track is not used.
    """
    cfg = _h3_cfg(quality)
    if length is None:
        length = cfg["frames"]
    # ponytail: H3 length grid is 17k+5 (124/243). Snap off-grid values
    # instead of letting ComfyUI reject the prompt mid-render.
    length = 17 * max(1, round((int(length) - 5) / 17)) + 5
    ckpt = cfg["checkpoint"]
    t5 = cfg["text_encoder"]
    vae = cfg["vae"]
    audio_vae = cfg.get("audio_vae") or ""
    h3_steps = int(scene.get("h3_steps", cfg["steps"]))
    h3_fps = cfg["fps"]
    # device: official template runs the 32B Qwen3-VL encoder on the GPU
    # ("default"), not the CPU. On 16GB it fits alongside the int8 DiT.
    enc_device = str(CONFIG.get("h3_encoder_device", "default"))
    for _name, _sub in ((ckpt, "diffusion_models"), (t5, "text_encoders"),
                        (vae, "vae"), (audio_vae, "vae")):
        if _name and not any((r / _sub / _name).exists() for r in _model_roots()):
            raise FileNotFoundError(f"H3 model missing: {_sub}/{_name} — fix config or install file, fallback is parallax")
    scene_num = scene.get("scene_number", 1)
    seed = 9000 + chapter_num * 100 + scene_num + seed_offset
    prefix = f"ch{chapter_num:03d}_h3{scene_num:02d}_{seed}_{uuid.uuid4().hex}"
    # ponytail: the old default "slow cinematic push in" fired on every scene
    # with no animation_hint, and H3 read it literally — the rain-dance test
    # ended on a face close-up instead of a push-in. _h3_prompt defaults to
    # NO camera instruction; an explicit scene["camera_move"] still wins.
    prompt_text = _h3_prompt(scene)

    workflow = {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": ckpt, "weight_dtype": "default"}},
        "0": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": t5, "type": "minimax", "device": enc_device}},
        "7": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "4": {"class_type": "LoadImage", "inputs": {"image": image_path}},
    }
    if audio_vae:
        workflow["8"] = {"class_type": "VAELoader", "inputs": {"vae_name": audio_vae}}
    workflow, _mref, _cref = _h3_lora_chain(workflow, ["1", 0], ["0", 0],
                                            tier=(quality or "fast"))
    # Continuity relay: node "3" loads the previous shot's final frame as
    # <Picture 2>. Only wired when a relay frame was actually staged.
    # ponytail: "3" is the free slot — "5" is the sampler and workflow.update()
    # below would clobber a LoadImage parked there.
    if relay_frame:
        workflow["3"] = {"class_type": "LoadImage",
                         "inputs": {"image": str(relay_frame)}}
    _refs, _roles = _h3_references(image_path, relay_frame)
    _h3_inputs = {"clip": _cref, "vae": ["7", 0],
                  "prompt": f"{_roles} {prompt_text}",
                  "width": width, "height": height, "length": length,
                  # autogrow slot is a dict (ref_images), not a flat
                  # ref_image_1 kwarg (live-verified). "match" is the
                  # official value.
                  "ref_image_size": "match",
                  "ref_images": _refs}
    if audio_vae:
        _h3_inputs["audio_vae"] = ["8", 0]
    workflow["2"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": _h3_inputs}
    # Official sampler chain (RandomNoise -> BasicGuider -> KSamplerSelect ->
    # BasicScheduler -> SamplerCustomAdvanced). PDD/turbo are guidance-free,
    # so the single conditioning output feeds the guider.
    _sampler = str(CONFIG.get("h3_sampler", "res_multistep"))
    _scheduler = str(CONFIG.get("h3_scheduler", "simple"))
    workflow.update({
        "40": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "41": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": _sampler}},
        "42": {"class_type": "BasicScheduler",
               "inputs": {"model": _mref, "scheduler": _scheduler,
                          "steps": h3_steps, "denoise": 1.0}},
        "43": {"class_type": "BasicGuider",
               "inputs": {"model": _mref, "conditioning": ["2", 0]}},
        "44": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["40", 0], "guider": ["43", 0],
                          "sampler": ["41", 0], "sigmas": ["42", 0],
                          "latent_image": ["2", 1]}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["44", 0], "vae": ["7", 0]}},
    })
    if audio_vae:
        workflow["9"] = {"class_type": "VAEDecodeAudio",
                         "inputs": {"samples": ["44", 0], "vae": ["8", 0]}}
    workflow["11"] = {"class_type": "CreateVideo",
                      "inputs": {"images": ["6", 0], "fps": float(h3_fps)}}
    if audio_vae:
        workflow["11"]["inputs"]["audio"] = ["9", 0]
    workflow["12"] = {"class_type": "SaveVideo",
                      "inputs": {"video": ["11", 0], "filename_prefix": prefix,
                                 "format": "mp4", "codec": "h264"}}
    result = http_post_json(f"{CONFIG['comfyui_url']}/prompt",
                            {"prompt": workflow, "client_id": str(uuid.uuid4())}, timeout=30)
    prompt_id = result["prompt_id"]
    return _comfy_output_filename(_comfy_wait(prompt_id, 240, 5, "h3"))


def extend_motion_prompt(base_prompt, scene, still_path=None):
    """P2: LLM motion-prompt extension (motion+camera+env+speed).

    Tries the text LLM when up; falls back to base prompt verbatim.
    Never blocks renders — extension is best-effort, base already 4-part.
    """
    if not bool(CONFIG.get("motion_prompt_extend", False)):
        return base_prompt
    try:
        txt = llm_chat(
            [{"role": "user",
              "content": f"Expand this anime motion prompt with concrete physical detail (weight, cloth/hair response, pace word like slowly/quickly): {base_prompt}"}],
            timeout=60, max_tokens=200).strip()
        return txt if len(txt) > 20 else base_prompt
    except Exception:
        return base_prompt


def _echo_frames(scene):
    return min(5000, max(12, math.ceil(float(scene.get("_dur") or CONFIG["scene_duration"])
                                       * int(CONFIG.get("echo_fps", 24)))))


def _echo_fingerprint(still, audio, scene):
    return {"text": clean_tts_text(scene.get("narration") or scene.get("dialogue") or ""),
            "still": _file_fingerprint(still), "audio": _file_fingerprint(audio),
            "lead": float(scene.get("_lead", 0.2)), "duration": float(scene["_dur"]),
            "config": {"engine": str(CONFIG.get("lipsync_engine", "echo")).lower(),
                       "version": str(CONFIG.get("echo_version", "V1")),
                        "size": int(CONFIG.get("echo_size", 512)),
                        # must track echo_fps — frames_to_clip uses it and a
                        # hardcoded 24 here meant changing echo_fps never
                        # invalidated a cached lip clip.
                        "fps": int(CONFIG.get("echo_fps", 24)),
                       "steps": int(CONFIG.get("echo_steps", 6)),
                       "cfg": float(CONFIG.get("echo_cfg", 2.5)), "frames": _echo_frames(scene),
                       "mode": str(CONFIG.get("echo_infer_mode", "audio_drived_acc")),
                       "vae": CONFIG.get("echo_vae", "sd-vae-ft-mse.safetensors")}}


def _stage_echo_audio(audio, scene):
    temp = ROOT / "_temp"
    temp.mkdir(exist_ok=True)
    padded = temp / f"{Path(audio).stem}.{uuid.uuid4().hex}.echo.wav"
    try:
        lead = float(scene.get("_lead", 0.2))
        dur = float(scene["_dur"])
        proc = subprocess.run(
            [CONFIG["ffmpeg"], "-y", "-v", "error", "-i", str(audio), "-af",
             f"adelay={round(lead * 1000)}:all=1,apad=whole_dur={dur}",
             "-t", str(dur), "-c:a", "pcm_s16le", str(padded)],
            capture_output=True, timeout=60)
        if proc.returncode or not padded.is_file():
            raise RuntimeError(f"Echo audio padding failed: {proc.stderr!r}")
        return stage_comfy_input(padded)
    finally:
        padded.unlink(missing_ok=True)


_ECHO_NODES = ("Echo_LoadModel", "Echo_Predata", "Echo_Sampler")
_echo_node_cache = {}


def _echo_nodes_available():
    """True when the EchoMimic pack is actually installed. Probed once.

    ponytail: the pack was never installed, so every talking-head scene built
    a full workflow and POSTed it only for ComfyUI to answer HTTP 400
    missing_node_type -- 12 wasted round-trips and 12 identical warnings per
    chapter, all of them noise that buried the real warnings. Asking
    /object_info once turns that into a single line at the point it matters,
    and makes the fallback a stated decision instead of a mystery.
    """
    if "ok" in _echo_node_cache:
        return _echo_node_cache["ok"]
    try:
        info = http_get(f"{CONFIG['comfyui_url']}/object_info", timeout=60)
        missing = [n for n in _ECHO_NODES if n not in info]
        ok = not missing
        if not ok:
            log("  [WARN] lip-sync disabled: EchoMimic pack not installed in "
                f"ComfyUI (missing {', '.join(missing)}). Talking-head scenes "
                "will keep the still clip. Install "
                "smthemex/ComfyUI_EchoMimic into custom_nodes to enable it.", 1)
    except Exception as e:
        # NOT cached: a timeout on a multi-MB /object_info while ComfyUI is
        # mid-render is transient. Caching it disabled lip-sync for the rest
        # of the process -- and across chapters inside pipeline_server.
        log(f"  [WARN] lip-sync node probe failed ({str(e)[:70]}) - not "
            f"cached, will re-probe", 1)
        return False
    _echo_node_cache["ok"] = ok
    return ok


def generate_echomimic_clip(still_name, wav_name, scene, chapter_num):
    """Talking-head clip: EchoMimic V1 animates a close-up still with dialogue audio.

    still_name/wav_name are ComfyUI input-dir filenames (see stage_comfy_input).
    Returns the output filename in the ComfyUI output dir (SaveImage sequence),
    or None — every failure returns None so the caller keeps the existing clip.
    """
    if not CONFIG.get("echo_enabled", True):
        return None
    scene_num = scene.get("scene_number", 1)
    size = int(CONFIG.get("echo_size", 512))
    frames = _echo_frames(scene)
    seed = 7000 + chapter_num * 100 + scene_num
    # P1: PID in prefix like H3 — without run isolation find_comfy_file
    # serves stale lips from previous days.
    prefix = f"ch{chapter_num:03d}_echo{scene_num:02d}_{seed}_{uuid.uuid4().hex}"
    mood = scene.get("mood", "neutral")
    shot = _shot_norm(scene) or "close-up"
    prompt_text = (f"Anime {shot} portrait, character speaking with natural "
                   f"lip movement, subtle head motion, {mood} mood")
    negative = ("blurry, low quality, deformed, bad anatomy, photorealistic, "
                "3d render, watermark, text")
    workflow = {
        "1": {"class_type": "LoadImage", "inputs": {"image": still_name}},
        "2": {"class_type": "LoadAudio", "inputs": {"audio": wav_name}},
        "3": {"class_type": "Echo_LoadModel",
              "inputs": {"vae": CONFIG.get("echo_vae", "sd-vae-ft-mse.safetensors"),
                         "lora": "None", "denoising": True,
                         "infer_mode": CONFIG.get("echo_infer_mode", "audio_drived_acc"),
                         "lowvram": True, "teacache_offload": True,
                          "block_offload": True, "use_mmgp": "None",
                          # m6: version from config (was hardcoded V1, default dead).
                          "version": str(CONFIG.get("echo_version", "V1"))}},
        "4": {"class_type": "Echo_Predata",
              "inputs": {"info": ["3", 1], "image": ["1", 0], "audio": ["2", 0],
                         "prompt": prompt_text, "negative_prompt": negative,
                         "pose_dir": "pose_01", "width": size, "height": size,
                          "fps": float(CONFIG.get("echo_fps", 24)), "facemask_ratio": 0.1,
                         "facecrop_ratio": 0.8, "length": frames,
                         "partial_video_length": 33, "draw_mouse": False,
                         "motion_sync_": False}},
        "5": {"class_type": "Echo_Sampler",
              "inputs": {"model": ["3", 0], "emb": ["4", 0], "seed": seed,
                         "cfg": float(CONFIG.get("echo_cfg", 2.5)),
                         "steps": int(CONFIG.get("echo_steps", 6)),
                         "sample_rate": 16000, "context_frames": 12,
                         "context_overlap": 3, "save_video": False}},
        "6": {"class_type": "SaveImage",
              "inputs": {"filename_prefix": prefix, "images": ["5", 0]}},
    }
    try:
        result = http_post_json(f"{CONFIG['comfyui_url']}/prompt",
                                {"prompt": workflow, "client_id": str(uuid.uuid4())}, timeout=30)
        prompt_id = result["prompt_id"]
    except ComfyUIError as e:
        # The pack being absent is now caught up front by
        # _echo_nodes_available(); reaching here means it IS installed and
        # something else is wrong, so say which.
        log(f"  [WARN] EchoMimic rejected ({str(e)[:120]})")
        return None
    try:
        return _comfy_output_filename(_comfy_wait(prompt_id, 120, 5, "echo"))
    except ComfyUIError as e:
        # lipsync is a nice-to-have — the still clip is kept instead.
        log(f"  [WARN] EchoMimic poll failed ({str(e)[:120]})")
        return None


def generate_lipsync_clip(still_name, wav_name, scene, chapter_num):
    """P2 dispatcher: lipsync_engine echo|latentsync|s2v (default echo V1).

    - echo: proven EchoMimic V1 path (face>=25%, echofail markers).
    - latentsync: pilot — needs ComfyUI-LatentSync nodes + 512px model;
      falls back to echo until nodes present (re-dub, no pose input, 4-8GB).
    - s2v: pilot — needs Wan2.2-S2V-14B (~30GB disk, 480p fp8+offload trial,
      Wan-family, NOT staged — pipeline is Wan-free since 2026-09-25);
      falls back to echo until weights present. S2V collapses motion+lips
      into one audio-driven pass when it lands.
    """
    engine = str(CONFIG.get("lipsync_engine", "echo")).lower()
    if engine == "echo" and not _echo_nodes_available():
        return None
    if engine == "latentsync":
        log("  [PILOT] latentsync selected but nodes not wired — falling back to echo V1", 2)
    elif engine == "s2v":
        log("  [PILOT] s2v selected but 14B weights not staged — falling back to echo V1", 2)
    elif engine not in ("echo",):
        log(f"  [WARN] unknown lipsync_engine={engine} — using echo", 2)
    return generate_echomimic_clip(still_name, wav_name, scene, chapter_num)


def _tool_exe(*parts):
    p = ROOT / "_models" / Path(*parts)
    return str(p) if p.exists() else None


def cugan_frames(seqdir, scale=2, jobs=2):
    """Real-CUGAN 2x anime upscale, in place. Skips silently if missing."""
    exe = _tool_exe("realcugan", "realcugan-ncnn-vulkan-20220728-windows",
                    "realcugan-ncnn-vulkan.exe")
    if not exe or not bool(CONFIG.get("cugan_enabled", True)):
        return False
    import concurrent.futures as _cf
    frames = sorted(Path(seqdir).glob("f*.png"))
    if not frames:
        return False
    tmp = Path(seqdir) / "_up"
    tmp.mkdir(exist_ok=True)

    def _one(fr):
        out = tmp / fr.name
        r = subprocess.run([exe, "-i", str(fr), "-o", str(out),
                            "-s", str(scale), "-m", "models-se", "-n", "1"],
                           capture_output=True, timeout=300)
        return r.returncode == 0 and out.exists()

    try:
        with _cf.ThreadPoolExecutor(max_workers=max(1, int(jobs))) as ex:
            done = sum(1 for ok in ex.map(_one, frames) if ok)
    except Exception as e:
        log(f"  [WARN] CUGAN failed ({e}), Lanczos fallback", 2)
        return False
    if done != len(frames):
        log(f"  [WARN] CUGAN {done}/{len(frames)}, Lanczos fallback", 2)
        return False
    for fr in frames:
        (tmp / fr.name).replace(fr)
    shutil.rmtree(tmp, ignore_errors=True)
    return True


def rife_double(seqdir):
    """RIFE 2x interpolation of a PNG sequence, in place. Skips if missing."""
    exe = _tool_exe("rife", "rife-ncnn-vulkan-20221029-windows",
                    "rife-ncnn-vulkan.exe")
    if not exe or not bool(CONFIG.get("rife_enabled", True)):
        return False
    tmp = Path(seqdir) / "_2x"
    tmp.mkdir(exist_ok=True)
    r = subprocess.run([exe, "-i", str(seqdir), "-o", str(tmp),
                        "-m", "rife-anime"], capture_output=True, timeout=900)
    outs = sorted(tmp.glob("*.png"))
    if r.returncode != 0 or not outs:
        log("  [WARN] RIFE failed, frame-double fallback", 2)
        shutil.rmtree(tmp, ignore_errors=True)
        return False
    for fr in Path(seqdir).glob("f*.png"):
        try:
            fr.unlink()
        except Exception:
            pass
    for i, fr in enumerate(outs, 1):
        fr.rename(Path(seqdir) / f"f{i:05d}.png")
    shutil.rmtree(tmp, ignore_errors=True)
    return True


def frames_to_clip(src_file, clip_path, fps=None, max_sec=None):
    """Assemble a SaveImage frame sequence (EchoMimic stills) into an mp4 clip.

    CUGAN 2x sharpens anime lines/faces before encode; RIFE doubles
    sub-20fps sequences to real interpolated frames (not duplicated).
    max_sec trims to the scene slot first so no wasted enhance work.
    """
    from pathlib import Path as _P
    if fps is None:
        fps = int(CONFIG.get("echo_fps", 24))
    frames = clip_frames(_P(src_file))
    if not frames:
        return False
    if max_sec:
        frames = frames[:max(1, int(len(frames) * min(1.0, max_sec / (len(frames) / max(1, fps)))))]
    work = _P(str(clip_path) + "_frames")
    work.mkdir(parents=True, exist_ok=True)
    for i, fr in enumerate(frames, 1):
        try:
            shutil.copy2(fr, work / f"f{i:05d}.png")
        except Exception:
            shutil.rmtree(work, ignore_errors=True)
            return False
    cugan_frames(work)  # ponytail: silent no-op when exe/flag missing
    out_fps = fps
    # The old gate compared fps against the literal 20 — but `fps` is the
    # OUTPUT rate we hand the encoder (echo_fps, 24), so that branch was
    # never true and RIFE never ran once.
    #
    # The honest question for a frame SEQUENCE is: did the engine hand back
    # enough frames to cover the slot at the timeline rate? If it returned
    # fewer than max_sec*fps frames, the sequence really is low-fps and
    # interpolating synthesises new motion rather than duplicating frames.
    # (An earlier version computed a "native_fps" from the already-trimmed
    # list, which was self-referentially always ~fps and never fired.)
    if max_sec and fps > 0:
        needed = max(1, int(round(float(max_sec) * fps)))
        delivered = len(frames)
        if delivered < needed * 0.95 and rife_double(work):
            out_fps = fps
            log(f"  frames_to_clip: engine returned {delivered} frames for a "
                f"{needed}-frame slot — RIFE interpolated to {out_fps}fps", 2)
    cmd = [CONFIG["ffmpeg"], "-y", "-framerate", str(out_fps), "-start_number", "1",
           "-i", str(work / "f%05d.png"),
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
           "-pix_fmt", "yuv420p", str(clip_path)]
    ok = subprocess.run(cmd, capture_output=True, timeout=300).returncode == 0
    shutil.rmtree(work, ignore_errors=True)
    return ok and Path(clip_path).exists()

# --- Clip Grader (VLM-gate proxy: faces + drift + sharpness) --------
_FACE_MODEL = ROOT / "_models" / "face_detection_yunet_2023mar.onnx"
_face_detector = None
_face_detector_lock = threading.Lock()


def _get_face_detector():
    global _face_detector
    if _face_detector is not None:
        return _face_detector
    # ponytail: the construction MUST be inside the lock. It used to sit
    # after the `with` block, so two threads both built a detector.
    with _face_detector_lock:
        if _face_detector is not None:
            return _face_detector
        try:
            import cv2
            if _FACE_MODEL.exists():
                _face_detector = cv2.FaceDetectorYN_create(str(_FACE_MODEL), "", (320, 320))
        except Exception as e:
            log(f"  [WARN] Face detector unavailable: {e}")
        return _face_detector


def _count_faces(img_path):
    det = _get_face_detector()
    if det is None:
        return -1
    try:
        import cv2
        img = cv2.imread(str(img_path))
        if img is None:
            return -1
        h, w = img.shape[:2]
        # FaceDetectorYN carries per-image input size as mutable state, so
        # setInputSize + detect must be atomic against other threads.
        with _face_detector_lock:
            det.setInputSize((w, h))
            _, faces = det.detect(img)
        return 0 if faces is None else len(faces)
    except Exception:
        return -1


def still_drift(clip_frame, still):
    """How far a clip's first frame has drifted from the still it came from.

    1.0 = identical structure, 0.0 = unrelated. This is the check
    grade_clip() structurally cannot do: it compares a clip's first and last
    frames, so a model that invents a DIFFERENT subject and then stays
    consistent with itself scores perfectly. A real ch900 render turned a wide
    night mill into a mangled doll-face close-up and every internal check
    passed.

    ponytail: NOT calibrated as a gate. Measured on 3 real clips the clean
    ones scored 0.084 and the broken one 0.366, so a single spatial threshold
    does not separate them and any number I picked would be fitted to noise.
    Recorded as a receipt fact and escalated by the VLM (which can actually
    judge) instead. Promote to a hard gate once enough real clips exist to
    fit a threshold on.
    """
    try:
        import numpy as _np
        from PIL import Image
        with Image.open(clip_frame) as im:
            a = _np.asarray(im.convert("L").resize((32, 32), Image.BILINEAR),
                            dtype=_np.float32)
        with Image.open(still) as im:
            b = _np.asarray(im.convert("L").resize((32, 32), Image.BILINEAR),
                            dtype=_np.float32)
        if a.std() == 0 or b.std() == 0:
            return 0.0
        return round(float(_np.corrcoef(a.ravel(), b.ravel())[0, 1]), 3)
    except Exception:
        return None


def _vlm_clip_matches_still(clip_frame, still, scene):
    """Ask the vision model whether a clip still shows what the scene asked
    for. Returns (ok, note) or (None, '') when the VLM is down.

    The histogram and face heuristics cannot see a subject swap in a wide
    shot: there is no face to count, and a consistent hallucination keeps its
    own histogram. This is the only check that can.
    """
    if not vlm_available():
        return None, ""
    want = str(scene.get("image_prompt", ""))[:300]
    try:
        import base64 as _b64
        from json_util import oai_chat as _chat, oai_image_part as _part
        with open(clip_frame, "rb") as f:
            cb = _b64.b64encode(f.read()).decode()
        with open(still, "rb") as f:
            sb = _b64.b64encode(f.read()).decode()
        txt = _chat(_llm_base(), [{
            "role": "user",
            "content": [
                {"type": "text", "text":
                    f"The first image is the STILL the clip was animated from. "
                    f"The second image is the first frame of the clip itself. "
                    f"The clip should depict: {want!r}\n"
                    "Reply ONLY valid JSON: "
                    '{"matches": true|false, "subject": "short", '
                    '"deformed": true|false, "note": "short"}. '
                    "Report matches=false if the clip's subject, framing or "
                    "scene changed into something else, or if the first "
                    "frame is a different character or place than the still. "
                    "deformed=true if the face or anatomy is malformed "
                    "(blown-out eyes, melted features, asymmetric skull)."},
                _part(sb), _part(cb)]}],
            # Two 1024-token images is heavy vision prefill on a partial
            # offload; 120s timed out on a 5080. Runs once per clip and only
            # warns, so the wait is worth it.
            timeout=420, max_tokens=180)
        m = re.search(r"\{.*\}", txt or "", flags=re.DOTALL)
        if not m:
            return None, "unparseable"
        d = json.loads(m.group(0))
        return bool(d.get("matches", True)), str(d.get("note", ""))[:80]
    except Exception as e:
        return None, str(e)[:60]


def grade_clip(frames):
    """Grade a clip for hallucinated faces, subject jumps and blur collapse.

    Returns (passed: bool, reasons: list).

    ponytail: this compared ONLY the first and last frame. The last frame is
    the worst possible sample in a generated clip -- motion blur, a face
    turning away, the shot settling -- so a good take failed on
    "faces 1->0 (subject lost)", burned both retries, and was discarded for a
    still-pan anyway. That is ch001 scene 9: two full H3 generations, ~11
    minutes, zero output. Frames are already sampled at 1fps (~5 per clip),
    so grade against the MEDIAN of all of them: one odd frame out of five no
    longer convicts a clip, while a genuinely drifting take still fails.
    """
    reasons = []
    try:
        import cv2
        from statistics import median
        if isinstance(frames, (str, Path)):
            frames = [frames]
        frames = [Path(f) for f in frames][:8]
        imgs = [(f, cv2.imread(str(f))) for f in frames]
        imgs = [(f, im) for f, im in imgs if im is not None]
        if len(imgs) < 2:
            return False, ["unreadable frames"]

        def _sh(im):
            return cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
                                 cv2.CV_64F).var()

        # ponytail: pick the REFERENCE frame by median sharpness, not by
        # position. Both surviving gates compare everything back to one frame,
        # and frame 0 is exactly as untrustworthy as the last one -- a fade-in
        # or near-black first frame silently disarms them: a degenerate
        # reference histogram makes OpenCV's HISTCMP_CORREL return 1.0 (always
        # passes) and a near-zero Laplacian variance makes every ratio huge
        # (blur gate never fires). That is a silent pass on a bad clip, which
        # is the failure this function exists to catch.
        _sharps = [_sh(im) for _, im in imgs]
        _ref_i = sorted(range(len(imgs)), key=lambda i: _sharps[i])[len(imgs) // 2]
        ref_path, first = imgs[_ref_i]
        rest = [im for i, (_, im) in enumerate(imgs) if i != _ref_i]
        rest_paths = [f for i, (f, _) in enumerate(imgs) if i != _ref_i]

        # 1. Face-count drift -- RECORDED, NOT a gate.
        # ponytail: this used to fail the clip, and it is not a usable signal
        # here. Measured on the real ch001 clips: _count_faces returns 0 on
        # 4 of 5 frames of clips that are perfectly good (h301, h311), and 1
        # on frame 0 of h302 with 0 afterwards. So one spurious detection
        # decides the verdict -- a coin flip, not a measurement. The codebase
        # already documents why: "No local detector can judge anime faces
        # (YuNet scores 0)", which is exactly why framing is gated on the VLM.
        # It rejected ch001 scene 9 and cost two H3 generations (~11 min) for
        # a clip that was fine. Kept as an observation for the receipt; the
        # histogram and sharpness checks below measure real pixels.
        _face_note = ""
        fa = _count_faces(ref_path)
        counts = [_count_faces(f) for f in rest_paths]
        counts = [c for c in counts if c >= 0]
        if fa >= 0 and counts:
            fm = median(counts)
            if fm > fa:
                _face_note = f"faces {fa}->{fm:.0f} (hallucinated?)"
            elif fa > 0 and fm == 0:
                _face_note = f"faces {fa}->0 (detector unreliable on anime)"
        if _face_note:
            log(f"  [clip-grade] {_face_note} (not a gate)", 2)

        # 2. Histogram correlation (subject/scene continuity).
        # Majority rule, NOT a median: one odd frame must not convict a clip
        # (that was ch001 scene 9, ~11 min wasted), but a clip whose frames
        # mostly disagree with each other must still fail. Taking the median
        # of the values was tried and was too lenient once the reference is
        # self-selected -- a drifting clip kept passing.
        def _h(im):
            return cv2.calcHist([cv2.cvtColor(im, cv2.COLOR_BGR2HSV)], [0, 1],
                                None, [32, 32], [0, 180, 0, 256])
        ha = _h(first)
        corrs = [cv2.compareHist(ha, _h(im), cv2.HISTCMP_CORREL)
                 for im in rest]
        n_bad = sum(1 for c in corrs if c < 0.45)
        if n_bad * 2 > len(corrs):
            reasons.append(f"hist corr {median(corrs):.2f} "
                           f"({n_bad}/{len(corrs)} frames disagree)")

        # 3. Sharpness collapse. Two rules, because the two failure shapes are
        # different: gradual blur is a majority property (so a single dark
        # tail frame must not convict), but a frame with essentially NO
        # structure is a visible blank-frame defect on its own and must not be
        # outvoted by four good ones.
        sa = _sh(first)
        if sa > 0:
            ratios = [_sh(im) / sa for im in rest]
            blank = sum(1 for r in ratios if r < 0.02)
            if median(ratios) < 0.35:
                reasons.append(f"sharpness x{median(ratios):.2f} "
                               f"({sum(1 for r in ratios if r < 0.35)}"
                               f"/{len(ratios)} frames blurred)")
            elif blank:
                reasons.append(f"{blank} blank frame(s) (no image structure)")
    except Exception as e:
        return False, [f"grader error: {e}"]
    return (len(reasons) == 0), reasons

def clip_frames(src_file):
    """List all frames of a SaveImage sequence."""
    from pathlib import Path as _P
    src_file = _P(src_file)
    base = re.sub(r"_\d+_\.png$", "", src_file.name)
    return sorted(src_file.parent.glob(base + "_*.png"))

# --- TTS Engine (Qwen3-TTS clone server, single engine) -----------
def check_tts_server():
    try:
        tts_url = CONFIG.get("tts_url", "http://localhost:5003")
        result = http_get(f"{tts_url}/health", timeout=5)
        # ponytail: XTTS /health returns its single REF_WAV path, not ref.json —
        # server loads exactly one reference, so loaded=True implies the right one.
        return bool(result and result.get("status") == "ok"
                    and result.get("loaded", False))
    except Exception:
        return False


def _stop_tts_server():
    """Stop the TTS clone server to release its VRAM. Returns True if it is
    down afterwards.

    ponytail: H3 peaks at ~13.1GB of 16.3GB, and the Qwen3-TTS clone server
    holds ~3GB for the whole render while being needed only in Phase 5. With
    both resident, comfy-aimdo aborts on the failed allocation and the whole
    clip phase degrades to still-pans. Only the process that owns the
    configured TTS port is touched — never a bare "kill python".
    """
    url = str(CONFIG.get("tts_url", "http://localhost:5003")).strip()
    port = url.rsplit(":", 1)[-1].split("/")[0] if ":" in url else "5003"
    if not port.isdigit():
        return True
    try:
        p = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                     f"$c=Get-NetTCPConnection -State Listen -LocalPort "
                     f"{int(port)} -ErrorAction SilentlyContinue; if($c){{"
                     f" Stop-Process -Id $c.OwningProcess -Force -ErrorAction "
                     f"SilentlyContinue }}"],
                    capture_output=True, timeout=60)
    except Exception as e:
        log(f"  [MEM] TTS stop failed: {str(e)[:60]}", 2)
        return False
    for _ in range(20):
        if not check_tts_server():
            return True
        time.sleep(1)
    return not check_tts_server()


def _file_fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest()}


def _tts_fingerprint(text, speed):
    ref_path = Path(CONFIG.get("tts_ref_file", ROOT / "cosy-server" / "ref.json"))
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    wav = Path(ref["wav"])
    if not wav.is_absolute():
        wav = ref_path.parent / wav
    # Weights live in the HF hub cache, not a local dir, so there is no
    # model_files walk. `tts_model` is the cache-invalidation key: bumping it
    # is what retires every cached wav when the engine changes.
    # ponytail: x_vector_only_mode MUST be in the fingerprint. It is set in
    # cosy-server/server.py, not in config.json, so editing the server left
    # every cached wav "valid" and the pipeline kept shipping the pre-fix
    # audio — which had the reference lyric ("was meant to be") prefixed to
    # every scene. A cache key that omits a generation parameter is worse
    # than no cache: it looks correct and serves stale output.
    return {"text": text, "speed": speed, "reference": _file_fingerprint(ref_path),
              "wav": _file_fingerprint(wav),
              "model_id": CONFIG.get("tts_model", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
              "x_vector_only": True,  # cosy-server pins this; see its _get()
              # ponytail: the trim used to be part of the GENERATED audio, not
              # the key. Head-only trimming then produced different bytes from
              # identical inputs and every cached wav stayed "valid" -- the old
              # destructive tail trim had already shipped "Ope" for "He opened
              # it." Bump when the filter chain changes.
              "trim": "head-only-silenceremove-v1",
              "url": CONFIG.get("tts_url", "http://localhost:5003")}


def _cache_matches(path, fingerprint):
    try:
        return Path(path).is_file() and json.loads(
            Path(path).with_suffix(".cache.json").read_text(encoding="utf-8")) == fingerprint
    except (OSError, ValueError):
        return False


_SENT_END = re.compile(r"(?<=[.!?…])\s+|\n+")


def split_for_tts(text, max_chars=220, min_words=4):
    """Split narration at sentence boundaries for chunked synthesis.

    Autoregressive TTS (Qwen3-TTS) drifts on one long request and the
    speaker embedding weakens as context grows. The engines' own guidance is
    to split on sentence boundaries and stitch with a short gap. A whole
    scene used to go to /cosy in a single POST.

    Fragments under min_words merge forward so no request is a stub. The
    threshold is a WORD count, not a char count — a 40-char floor glued
    "First sentence here." onto the next one, which defeats the whole point
    of splitting at sentence boundaries.

    Returns a non-empty list, or [] for empty input. A single unbreakable
    run longer than max_chars is returned whole: the engine handles it, and
    chopping mid-word would be worse.
    """
    text = (text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in _SENT_END.split(text) if p.strip()]
    if not parts:
        return [text]
    # merge stub fragments forward (e.g. "A." "B." "Okay.")
    merged = []
    for part in parts:
        if merged and len(merged[-1].split()) < min_words:
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    # hard-split anything still over budget, preferring a comma
    out = []
    for part in merged:
        while len(part) > max_chars:
            cut = part.rfind(", ", 0, max_chars)
            if cut < max_chars // 2:
                cut = part.rfind(" ", 0, max_chars)
            if cut < max_chars // 2:
                break  # one unbreakable run; let the engine have it
            out.append(part[:cut + 1].strip())
            part = part[cut + 1:].strip()
        if part:
            out.append(part)
    return out or [text]


def _concat_wavs(parts, dest, gap_s=0.12, sr=None):
    """Concatenate WAVs with a short silence gap. Returns dest or None.

    The sample rate is read off the FIRST segment, not hardcoded. The TTS
    server is XTTS v2, whose native output is 24000 Hz — a hardcoded 44100
    made `_concat_wavs` raise on every real segment, so 100% of chunked
    synths failed and the render aborted on the voiceless-scene gate.
    Resampling is unnecessary: the segments come from one engine and are
    already uniform, so the only thing to verify is that they AGREE.
    """
    import numpy as _np
    try:
        chunks = []
        for p in parts:
            with wave.open(str(p), "rb") as w:
                if w.getnchannels() != 1 or w.getsampwidth() != 2:
                    raise ValueError(f"unexpected wav format "
                                     f"({w.getnchannels()}ch/"
                                     f"{w.getsampwidth() * 8}bit): {p}")
                rate = w.getframerate()
                if sr is None:
                    sr = rate
                elif rate != sr:
                    raise ValueError(
                        f"mixed sample rates ({rate} vs {sr}): {p}")
                chunks.append(_np.frombuffer(w.readframes(w.getnframes()),
                                            dtype="<i2"))
        if not chunks or not sr:
            return None
        gap = _np.zeros(int(gap_s * sr), dtype="<i2")
        joined = chunks[0]
        for c in chunks[1:]:
            joined = _np.concatenate([joined, gap, c])
        peak = int(_np.abs(joined.astype(_np.int32)).max()) if joined.size else 0
        if peak > 32767:
            joined = (joined.astype(_np.float32) * (32767.0 / peak)).astype("<i2")
        with wave.open(str(dest), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(joined.tobytes())
        return dest
    except Exception as e:
        log(f"  [WARN] TTS stitch failed ({str(e)[:90]})", 2)
        return None


def generate_tts(text, output_path, is_narration=True, character_name=None):
    """Generate TTS with the user's cloned voice (Qwen3-TTS, single engine).

    One narrator voice for everything. Sidecar cache decides freshness.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    text = clean_tts_text(text)
    if not text:
        return False
    _ck = (character_name or "").lower().replace(" ", "_")
    _sp = float((CONFIG.get("voice_speeds", {}) or {}).get(_ck, CONFIG.get("voice_speed", 1.0))) or 1.0
    if not math.isfinite(_sp) or _sp <= 0:
        raise ValueError("voice speed must be positive and finite")
    if _sp != 1.0:
        log(f"  [WARN] voice speed {_sp:g} applied once by synthesis; assembly uses natural WAV timing", 2)
    fingerprint = _tts_fingerprint(text, _sp)
    if _cache_matches(output_path, fingerprint):
        try:
            if output_path.with_suffix(".txt").read_text(encoding="utf-8") == text:
                return True
        except OSError:
            pass
    if not check_tts_server():
        log("  [ERROR] Qwen3-TTS server not running or stale reference loaded")
        return False

    tts_url = CONFIG.get("tts_url", "http://localhost:5003")
    output_path.with_suffix(".cache.json").unlink(missing_ok=True)
    log("  Generating TTS with user-voice clone...")

    # ponytail: `prior` is read by the except handler, so bind it BEFORE
    # the try. Inside, a missing `requests` made the handler itself raise
    # UnboundLocalError and kill the render with the wrong error.
    prior = output_path.read_bytes() if output_path.is_file() else None
    try:
        import requests
        _floor = max(0.5, len(text) / 30.0)
        # Chunked synthesis. Autoregressive TTS (XTTS, Qwen3-TTS) drifts on one
        # long request and the speaker embedding weakens as context grows, so
        # split on sentence boundaries, synthesize each with the same
        # reference, and stitch with a short breath. The server builds its
        # clone prompt once at startup and reuses it, so every segment is
        # anchored to the identical reference. A whole scene used to be a
        # single POST.
        _segs = split_for_tts(text)
        _chunked = len(_segs) > 1
        for _attempt in range(1, 4):
            if not _chunked:
                response = requests.post(f"{tts_url}/cosy",
                                         json={"text": text, "speed": _sp}, timeout=300)
                if response.status_code in (502, 503) and _attempt < 3:
                    time.sleep(5)
                    continue
                if response.status_code != 200:
                    log(f"  [ERROR] CosyVoice server returned {response.status_code}")
                    if _attempt < 3:
                        time.sleep(3)
                        continue
                    return False
                with open(output_path, "wb") as f:
                    f.write(response.content)
                if (_attempt < 3 and audio_duration(str(output_path)) < _floor
                        and len(text) > 40):
                    log(f"  [WARN] collapsed line ({len(text)} chars), "
                        f"retrying ({_attempt}/3)...", 2)
                    time.sleep(3)
                    continue
                break

            _parts, _failed = [], None
            for _i, _seg in enumerate(_segs):
                _seg_wav = output_path.with_name(
                    f"{output_path.stem}.seg{_i:02d}.wav")
                _ok = False
                for _try in (1, 2):
                    try:
                        r = requests.post(f"{tts_url}/cosy",
                                          json={"text": _seg, "speed": _sp},
                                          timeout=300)
                    except Exception as e:
                        _failed = f"segment {_i + 1} request failed: {e}"
                        break
                    if r.status_code == 200 and r.content:
                        _seg_wav.write_bytes(r.content)
                        _ok = audio_duration(str(_seg_wav)) > 0.1
                        if not _ok:
                            _failed = f"segment {_i + 1} came back silent"
                        break
                    _failed = f"segment {_i + 1} HTTP {r.status_code}"
                    time.sleep(2)
                if not _ok:
                    if _seg_wav.exists():
                        _seg_wav.unlink()
                    break
                _parts.append(_seg_wav)
            if len(_parts) == len(_segs):
                if _concat_wavs(_parts, output_path) is not None:
                    # clean the segments here too: the success path used to
                    # break out and leave .segNN.wav littering voice/
                    for _p in _parts:
                        _p.unlink(missing_ok=True)
                    break
                _failed = "stitch failed"
            for _p in _parts:
                _p.unlink(missing_ok=True)
            log(f"  [WARN] chunked TTS failed ({_failed or 'unknown'}), "
                f"retrying ({_attempt}/3)...", 2)
            if _attempt < 3:
                time.sleep(3)
                continue
            log(f"  [ERROR] CosyVoice failed after 3 attempts: {_failed}")
            return False
        if _chunked:
            log(f"  TTS generated from {len(_segs)} sentence segments "
                f"(one voice anchor reused per segment)")
        try:
            import numpy as np
            with wave.open(str(output_path), "rb") as w:
                sr, frames = w.getframerate(), w.getnframes()
                pcm = w.readframes(frames)
            dur = frames / sr
            energy = float(np.frombuffer(pcm, dtype="<i2").astype(np.float32).max())
            if dur < max(0.3, _floor * 0.9) or energy < 500:
                raise RuntimeError(f"unusable TTS audio (duration {dur:.2f}s, peak {energy:.0f})")
        except (wave.Error, OSError) as e:
            raise RuntimeError(f"unusable TTS audio: {e}")
        # Trim dead air + headroom (engine-agnostic): clean slot edges.
        #
        # ponytail 2026-09-30: the previous chain ran
        #   silenceremove(...-50dB) , areverse , silenceremove(...-50dB) , areverse
        # and it was DELETING SPOKEN AUDIO, not silence. silenceremove gates on
        # LEVEL, so the decaying tail of a word and any inter-word pause fall
        # under the threshold and get removed. Measured on real output, scene
        # "He opened it." lost 1.02s of 1.68s — 61% — and became "Ope". Whisper
        # on the same wav before the trim heard the whole sentence; after it,
        # "open." The bug was invisible because the file still "looked fine"
        # and still measured loud.
        #
        # Fix: head trim only, gated on a true-silence level (-60dB) with a
        # short min duration. The TAIL is left alone on purpose: the
        # assembler's scene durations already come from the narration length
        # (compute_scene_durations), so trailing dead air costs nothing there,
        # whereas trimming it costs the last syllable.
        try:
            trimmed = output_path.with_suffix(".trim.wav")
            trim = subprocess.run(
                [CONFIG["ffmpeg"], "-y", "-i", str(output_path),
                 "-af", "silenceremove=start_periods=1:start_duration=0.1:"
                        "start_threshold=-60dB,"
                        "apad=pad_dur=0.25,volume=-3dB",
                 "-ar", "24000", "-ac", "1", str(trimmed)],
                capture_output=True, timeout=60)
            if trim.returncode == 0 and trimmed.exists() and trimmed.stat().st_size > 0:
                trimmed.replace(output_path)
            elif trimmed.exists():
                trimmed.unlink()
        except Exception:
            pass
        log("  TTS generated with user-voice clone")
        output_path.with_suffix(".txt").write_text(text, encoding="utf-8")
        output_path.with_suffix(".cache.json").write_text(
            json.dumps(fingerprint), encoding="utf-8")
        return True
    except Exception as e:
        if prior is not None:
            try:
                output_path.write_bytes(prior)
            except OSError:
                pass
        log(f"  [ERROR] CosyVoice failed: {str(e)}")
        return False

# --- Hook Generator ------------------------------------------------
def create_hook_clip(scenes, chapter_num, output_path):
    """Create a viral hook clip for the first 1.5 seconds - FAST."""
    first_scene = scenes[0] if scenes else {}
    hook_text = first_scene.get("text_overlay", "YOU WON'T BELIEVE WHAT HAPPENS NEXT")
    hook_type = first_scene.get("hook_type", "shock")

    hook_styles = {
        "shock": {"color": "0xFF0000", "bg": "0x000000", "duration": 1.5},
        "mystery": {"color": "0xFFFFFF", "bg": "0x0A0A0A", "duration": 1.5},
        "emotion": {"color": "0xFFFF00", "bg": "0x1A0A00", "duration": 1.5},
        "cliffhanger": {"color": "0xFF4444", "bg": "0x0A0000", "duration": 1.5},
        "tension": {"color": "0xFFFFFF", "bg": "0x00000A", "duration": 1.5},
    }
    style = hook_styles.get(hook_type, hook_styles["shock"])
    out_w, out_h = get_output_dims()
    hook_fs = 96 if out_h > out_w else 80
    # Escape all ffmpeg drawtext-special chars
    hook_text_esc = re.sub(r"([\\':;\[\]%])", r"\\\1", hook_text)
    # ponytail: font NAME needs fontconfig (broken in this build). Absolute path only.
    _ff = "C\\:/Windows/Fonts/impact.ttf" if Path("C:/Windows/Fonts/impact.ttf").exists() else "C\\:/Windows/Fonts/arial.ttf"

    cmd = [
        CONFIG["ffmpeg"], "-y",
        "-f", "lavfi", "-i", f"color=c={style['bg']}:s={out_w}x{out_h}:d={style['duration']}",
        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
        "-vf", (
            f"scale={out_w}:{out_h},zoompan=z='min(1.15,1.0+0.15*on/36)':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=36:fps=24:s={out_w}x{out_h},"
            f"drawtext=text='{hook_text_esc}':"
            f"fontcolor={style['color']}:fontsize={hook_fs}:"
            f"x=(w-tw)/2:y=(h-th)/2:"
            f"alpha='if(lt(t,0.15),t/0.15,if(gt(t,{style['duration']-0.15}),"
            f"(({style['duration']}-t)/0.15),1))':"
            f"fontfile='{_ff}':borderw=4:bordercolor=black"
        ),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-c:a", "aac", "-b:a", "128k",
        "-pix_fmt", "yuv420p",
        "-t", str(style["duration"]),
        str(output_path),
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=30)
    if r.returncode != 0 or not output_path.exists():
        log(f"  [ERROR] Hook build failed: {r.stderr.decode('utf-8', 'replace')[-200:] if r.stderr else ''}", 1)
        return False
    return True
# --- Subtitle Generator (kinetic captions) -------------------------
def _ass_ts(seconds):
    seconds = max(0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _ass_sec(ts):
    """Reverse of _ass_ts (H:MM:SS.cc) for srt export."""
    try:
        h, m, s = str(ts).split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    except Exception:
        return 0.0


def speech_bounds(audio_path):
    """(first_speech, last_speech) seconds in a wav via silence detection."""
    # ponytail: threshold matches the TTS trim stage (-50dB). Trim already
    # removed sub--50dB heads/tails, so detecting at -40dB dated speech
    # starts late and QA/captions flagged soft consonants as silence.
    try:
        out = subprocess.run(
            [CONFIG["ffmpeg"], "-i", str(audio_path),
             "-af", "silencedetect=noise=-50dB:d=0.25", "-f", "null", "-"],
            capture_output=True, text=True, timeout=60)
        starts, ends = [], []
        for line in out.stderr.splitlines():
            m = re.search(r"silence_start:\s*([\d.]+)", line)
            if m:
                starts.append(float(m.group(1)))
            m = re.search(r"silence_end:\s*([\d.]+)", line)
            if m:
                ends.append(float(m.group(1)))
        dur = audio_duration(audio_path)
        first = ends[0] if starts and ends and starts[0] <= 0.01 else 0.0
        last = starts[-1] if starts and (len(starts) > len(ends) or ends[-1] >= dur - 0.01) else dur
        if last <= first:
            return 0.0, dur
        return first, last
    except Exception:
        return 0.0, audio_duration(audio_path)


def create_ass_subtitles(scenes, output_path, dialogue_audios=None):
    """Kinetic captions synced to actual speech (overlap- and speed-aware)."""
    out_w, out_h = get_output_dims()
    vertical = out_h > out_w
    font_size = 72 if vertical else 48
    margin_v = int(CONFIG.get("caption_safe_margin_v", 320 if vertical else 60))
    chunk_n = max(1, int(CONFIG.get("caption_chunk_words", 3)))
    kinetic = bool(CONFIG.get("kinetic_captions", False))
    hook_dur = 1.5 if bool(CONFIG.get("hook_enabled", False)) else 0.0

    header = f"""[Script Info]
Title: Anime Series
ScriptType: v4.00+
PlayResX: {out_w}
PlayResY: {out_h}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,30,30,{margin_v},1
Style: Pop,Arial,{font_size + 8},&H0000FFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,30,30,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    default_dur = float(CONFIG.get("scene_duration", 5))
    # P3 ops: assembly is hard-cut (bridge_len=0.0) — captions must match,
    # never re-derive bridges from crossfade config (latent divergence).
    bridge_len = 0.0
    hook_dur_eff = hook_dur if hook_dur else 0.0
    current_time = hook_dur_eff + (bridge_len if scenes else 0.0)

    for i, scene in enumerate(scenes):
        # Prefer the assembly-shared timeline when present
        if "_cap_start" in scene:
            current_time = float(scene["_cap_start"])
            scene_dur = float(scene.get("_cap_dur", scene.get("_dur", default_dur)))
        else:
            scene_dur = float(scene.get("_dur", default_dur))
        narration = scene.get("narration") or scene.get("dialogue") or ""
        text = narration.strip('"').strip("'").strip()
        if text:
            words = text.split()
            chunks = [" ".join(words[i:i + chunk_n]) for i in range(0, len(words), chunk_n)] or [text]
            # Sync to real speech: map chunks across the speech-active window
            aud = dialogue_audios[i] if dialogue_audios and i < len(dialogue_audios) else None
            if aud and Path(aud).exists():
                sp_start, sp_end = speech_bounds(aud)
                _lead = float(scene.get("_lead", 0.2))
                win_start = current_time + _lead + sp_start
                win_end = current_time + _lead + sp_end
            else:
                win_start, win_end = current_time, current_time + scene_dur - 0.2
            win_end = min(current_time + scene_dur - 0.01, win_end)
            win_start = max(current_time, win_start)
            if win_end - win_start < 0.01:
                current_time += scene_dur
                continue
            if (win_end - win_start) / len(chunks) < 0.02:
                chunks = [text]
            weights = [max(1, len(c.split())) for c in chunks]
            total_w = sum(weights)
            cursor = win_start
            for ci, chunk in enumerate(chunks):
                span = (win_end - win_start) * weights[ci] / total_w
                s = cursor
                e = win_start + (win_end - win_start) if ci == len(chunks) - 1 else cursor + span
                e = min(current_time + scene_dur - 0.1, e)
                if round(e, 2) <= round(s, 2):
                    cursor += span
                    continue
                if kinetic:
                    events.append(
                        f"Dialogue: 0,{_ass_ts(s)},{_ass_ts(e)},Pop,,0,0,0,,"
                        f"{{\\fad(80,80)\\fscx110\\fscy110}}{chunk}"
                    )
                else:
                    events.append(
                        f"Dialogue: 0,{_ass_ts(s)},{_ass_ts(e)},Default,,0,0,0,,"
                        f"{{\\fad(300,300)}}{chunk}"
                    )
                cursor += span
        current_time += scene_dur + bridge_len

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8-sig") as f:
        f.write(header)
        f.write("\n".join(events))
    # P3: .srt sidecar for YT upload + discoverability (same timings, CPS-safe).
    try:
        def _srt_ts(sec):
            # m1: round (not truncate) — float 3723.45 formats as .44999… w/o this.
            total_ms = int(round(max(0.0, float(sec)) * 1000))
            h, rem = divmod(total_ms, 3600000)
            m, rem = divmod(rem, 60000)
            s, ms = divmod(rem, 1000)
            return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
        import re as _re
        srt_lines, _n = [], 1
        for ev in events:
            parts = ev.split(",", 9)
            if len(parts) < 10:
                continue
            srt_lines += [str(_n), f"{_srt_ts(_ass_sec(parts[1]))} --> {_srt_ts(_ass_sec(parts[2]))}",
                          _re.sub(r"\{[^}]*\}", "", parts[9]).strip(), ""]
            _n += 1
        output_path.with_suffix(".srt").write_text("\n".join(srt_lines), encoding="utf-8")
    except Exception as e:
        log(f"  [WARN] srt export skipped ({e})", 2)
    return output_path


def build_shorts_cut(source_mp4, chapter_num, scenes=None):
    """P3: vertical 9:16 cutdown (scale-to-cover + center-crop) for Shorts/TikTok.

    Returns path or None. Audio copied, video single re-encode (crf 20).
    Thumbnails: pick_thumbnail() below selects sharpest A-still.
    """
    try:
        src = Path(source_mp4)
        if not src.exists():
            return None
        out = src.parent / f"ch{chapter_num:03d}_shorts.mp4"
        # M2: shipped source is 1920x1080 landscape — direct 1080x1920 crop
        # has negative offsets and fails. Scale-to-cover first, then crop.
        r = subprocess.run(
            [CONFIG["ffmpeg"], "-y", "-i", str(src), "-vf",
             "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920",
             "-c:v", "libx264", "-preset", "fast", "-crf", "20",
             "-pix_fmt", "yuv420p", "-c:a", "copy", str(out)],
            capture_output=True, timeout=600)
        return out if (r.returncode == 0 and out.exists()) else None
    except Exception:
        return None


def pick_thumbnail(images_dir, chapter_num, scenes=None):
    """P3: thumbnail = sharpest A-still (excludes b_/c_ companions)."""
    import re as _re2
    try:
        rx = _re2.compile(r"_s(\d{2})([bc])?_")
        cands = [p for p in Path(images_dir).glob(f"ch{chapter_num:03d}_s*.png")
                 if not ((m := rx.search(p.name)) and m.group(2))] if scenes else []
        if not cands:
            cands = sorted(Path(images_dir).glob(f"ch{chapter_num:03d}_*.png"))
        if not cands:
            return None
        # sharpest by _image_metrics, alphabetical fallback
        try:
            best = max(cands, key=lambda p: _image_metrics(p).get("sharpness", 0))
            return str(best)
        except Exception:
            return _newest(cands)
    except Exception:
        return None


def qa_sheet_file(path):
    """Usable model sheet: exists, non-trivial size, decodable dims >= 256px.
    Existence gates pass 0-byte/corrupt sheets into stills — this doesn't."""
    try:
        p = Path(path)
        if not p.exists() or p.stat().st_size < 8192:
            return False
        pr = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                             "stream=width,height", "-of", "csv=p=0", str(p)],
                            capture_output=True, text=True, timeout=30)
        w, h = (pr.stdout.strip().split(",") + ["0", "0"])[:2]
        return pr.returncode == 0 and min(int(w), int(h)) >= 256
    except Exception:
        return False


def qa_clip_file(path):
    """Watchable clip: exists, probeable video stream, sane duration/dims,
    not (near-)all black. Returns (ok, reason)."""
    try:
        p = Path(path)
        if not p.exists() or p.stat().st_size < 10240:
            return False, "missing/tiny"
        pr = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                             "stream=width,height,duration", "-of", "csv=p=0", str(p)],
                            capture_output=True, text=True, timeout=30)
        parts = (pr.stdout or "").strip().splitlines()
        if pr.returncode or not parts:
            return False, "unprobeable"
        w, h, d = (parts[0].split(",") + ["0", "0", "0"])[:3]
        dur = float(d)
        if min(int(float(w)), int(float(h))) < 240 or dur < 0.5:
            return False, f"bad dims/duration ({w}x{h} {d}s)"
        bd = subprocess.run([CONFIG["ffmpeg"], "-v", "info", "-i", str(p),
                             "-vf", "blackdetect=d=0.5:pix_th=0.10",
                             "-an", "-f", "null", "-"],
                            capture_output=True, text=True, timeout=120)
        blacks = [float(b) for b in re.findall(r"black_duration:([0-9.]+)", bd.stderr or "")]
        if blacks and sum(blacks) >= 0.9 * dur:
            return False, f"near-all black ({sum(blacks):.1f}s of {dur:.1f}s)"
        return True, "ok"
    except Exception as e:
        return False, str(e)[:80]


def qa_auto_editor(output_path, scenes, dialogue_audios):
    """Editor QA: auto-editor silence-cuts the final mix; every scene's
    speech window must survive. Warn-only (heuristic), returns violations.
    """
    import xml.etree.ElementTree as _ET
    if not shutil.which("auto-editor"):
        return None
    if not bool(CONFIG.get("qa_auto_editor", True)):
        return None
    tmp = Path(str(output_path) + ".qa.xml")
    try:
        r = subprocess.run(["auto-editor", str(output_path), "--edit", "audio:threshold=0.04",
                            "--margin", "0.1sec", "-ex", "premiere", "-o", str(tmp)],
                           capture_output=True, timeout=600)
        if r.returncode != 0 or not tmp.exists():
            return None
        root = _ET.parse(str(tmp)).getroot()
        try:
            tb = float(root.findtext("./sequence/rate/timebase") or 30)
        except Exception:
            tb = 30.0
        kept = []  # source-time ranges that survived, seconds
        for ci in root.iter("clipitem"):
            try:
                kept.append((float(ci.findtext("in")) / tb, float(ci.findtext("out")) / tb))
            except Exception:
                pass
        if not kept:
            return None
        bad = []
        for i, scene in enumerate(scenes):
            aud = dialogue_audios[i] if i < len(dialogue_audios) else None
            if not (aud and Path(aud).exists() and "_cap_start" in scene):
                continue
            sp0, sp1 = speech_bounds(aud)
            # P1: honor _lead-centered truth like captions/sync/master do.
            _lead = float(scene.get("_lead", 0.2))
            a = float(scene["_cap_start"]) + _lead + sp0
            b = float(scene["_cap_start"]) + _lead + sp1
            cut = (b - a) - sum(max(0.0, min(b, k1) - max(a, k0)) for k0, k1 in kept)
            if cut > 0.15:
                bad.append((scene.get("scene_number", i + 1), round(cut, 2)))
        try:
            tmp.unlink()
        except Exception:
            pass
        if bad:
            log(f"  [QA] auto-editor: speech cut in scenes {bad}", 1)
        else:
            log("  [QA] auto-editor: all speech survives", 1)
        return bad
    except Exception as e:
        log(f"  [WARN] auto-editor QA skipped ({e})", 2)
        return None


def qa_av_sync(output_path, scenes, dialogue_audios, hook_dur=0.0):
    import numpy as np
    result = {"passed": False, "violations": [], "skipped": [], "errors": [],
              "checked": [], "total": len(scenes), "scope": "audio-only"}
    sr = 16000

    def decode(path):
        proc = subprocess.run(
            [CONFIG["ffmpeg"], "-v", "error", "-i", str(path),
             "-map", "0:a:0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
            capture_output=True, timeout=300)
        if proc.returncode:
            raise RuntimeError(f"Audio decode failed: {path}: {proc.stderr!r}")
        samples = np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float64)
        if not len(samples) or not np.isfinite(samples).all():
            raise RuntimeError(f"Empty/non-finite decoded audio: {path}")
        return samples

    try:
        mix = decode(output_path)
        for i, scene in enumerate(scenes):
            num = scene.get("scene_number", i + 1)
            aud = dialogue_audios[i] if i < len(dialogue_audios) else None
            try:
                if not aud:
                    result["skipped"].append({"scene": num, "reason": "no audio template"})
                    continue
                if "_cap_start" not in scene:
                    raise ValueError("missing assembly timeline")
                start = float(scene["_cap_start"])
                # ponytail: _cap_* are 2-dp rounded (assembly ~L3853); a
                # rounded end can exceed mix length by a few ms with zero
                # A/V error. Prefer full-precision _dur + real tolerance.
                dur = float(scene.get("_dur") or scene.get("_cap_dur") or 0)
                lead = float(scene.get("_lead", 0.2))
                if not all(math.isfinite(x) for x in (start, dur, lead)) or min(start, lead) < 0 or dur <= 0:
                    raise ValueError("invalid scene window")
                w = decode(aud)
                tol = 0.05  # covers 2-dp rounding + int(dur*sr) truncation
                if start + dur > len(mix) / sr + tol or lead + len(w) / sr > dur + tol:
                    result["violations"].append({
                        "scene": num,
                        "reason": (f"incomplete scene head/tail coverage "
                                   f"(end={start + dur:.3f}s mix={len(mix) / sr:.3f}s "
                                   f"lead+voice={lead + len(w) / sr:.3f}s slot={dur:.3f}s)")})
                windows = []
                for offset in range(0, len(w), sr):
                    end = min(offset + sr, len(w))
                    begin = max(0, end - sr)
                    tpl = w[begin:end] - w[begin:end].mean()
                    energy = float(np.dot(tpl, tpl))
                    if energy / len(tpl) < 1e-8:
                        continue
                    expected = start + lead + begin / sr
                    lo = max(0, round((expected - 0.75) * sr))
                    hi = min(len(mix), round((expected + 0.75) * sr) + len(tpl))
                    seg = mix[lo:hi]
                    if len(seg) < len(tpl):
                        result["violations"].append({"scene": num, "reason": "short audio window", "at": begin / sr})
                        continue
                    n = len(tpl)
                    size = 1 << (len(seg) + n - 2).bit_length()
                    cc = np.fft.irfft(np.fft.rfft(seg, size) * np.fft.rfft(tpl[::-1], size), size)[n - 1:len(seg)]
                    sums = np.concatenate(([0.0], np.cumsum(seg)))
                    squares = np.concatenate(([0.0], np.cumsum(seg * seg)))
                    variance = np.maximum(0, squares[n:] - squares[:-n] - (sums[n:] - sums[:-n]) ** 2 / n)
                    confidence = cc / np.sqrt(np.maximum(variance * energy, 1e-20))
                    peak = int(np.argmax(confidence))
                    score = float(np.clip(confidence[peak], -1, 1))
                    error = (lo + peak) / sr - expected
                    windows.append({"start": begin / sr, "end": end / sr,
                                    "confidence": round(score, 4), "offset": round(error, 4)})
                    if (score < 0.5 and abs(error) > 0.05) or abs(error) > 0.25:
                        result["violations"].append({"scene": num, "at": begin / sr,
                                                     "confidence": round(score, 4), "offset": round(error, 4)})
                if windows:
                    result["checked"].append({"scene": num, "start": start, "end": start + dur, "windows": windows})
                else:
                    result["skipped"].append({"scene": num, "reason": "no correlatable audio"})
            except Exception as e:
                result["errors"].append({"scene": num, "error": str(e)})
    except Exception as e:
        result["errors"].append({"error": str(e)})
    result["passed"] = bool(result["checked"] and not result["violations"] and not result["errors"]
                            and len(result["skipped"]) <= len(scenes) / 2)
    log(f"  [QA] audio sync: {'PASS' if result['passed'] else 'FAIL'}; "
        f"checked={len(result['checked'])}, skipped={result['skipped']}, "
        f"violations={result['violations']}, errors={result['errors']}", 1)
    return result


def qa_true_peak(output_path):
    proc = subprocess.run(
        [CONFIG["ffmpeg"], "-hide_banner", "-nostats", "-i", str(output_path),
         "-map", "0:a:0", "-af",
         f"loudnorm=I={float(CONFIG.get('lufs_target', -14))}:TP={_TP_LIMIT}:LRA=11:print_format=json",
         "-f", "null", "-"], capture_output=True, text=True, timeout=300)
    if proc.returncode:
        raise RuntimeError(f"True-peak measurement failed: {proc.stderr}")
    blocks = re.findall(r'\{[^{}]*"input_tp"[^{}]*\}', proc.stderr or "", re.DOTALL)
    if not blocks:
        raise RuntimeError("True-peak measurement missing input_tp")
    peak = float(json.loads(blocks[-1])["input_tp"])
    if not math.isfinite(peak):
        raise RuntimeError(f"Invalid measured true peak: {peak}")
    # ponytail: the alimiter lands ON the limit, so a bare `<= _TP_LIMIT`
    # failed its own output by float error. EBU Tech 3341 allows +/-0.3 dB
    # measurement tolerance; 0.1 is well inside that and still catches a
    # real overshoot.
    return {"passed": peak <= _TP_LIMIT + _TP_TOL, "peak_dbtp": peak,
            "limit_dbtp": _TP_LIMIT + _TP_TOL}


def validate_media(path, scenes):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60)
    if probe.returncode:
        raise RuntimeError(f"Media probe failed: {probe.stderr}")
    streams = json.loads(probe.stdout)["streams"]
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not video or not audio:
        raise RuntimeError("Media requires video and audio streams")
    expected = max(float(s.get("_cap_start", 0)) + float(s["_dur"]) for s in scenes)
    # ffprobe reports "0/0" for a variable-frame-rate stream; dividing by
    # that raised ZeroDivisionError before the isfinite guard below could
    # report it as a media problem.
    num, _, den = str(video.get("avg_frame_rate", "0/0")).partition("/")
    fps = (float(num) / float(den)) if float(den or 0) else 0.0
    duration = float(video.get("duration", 0))
    audio_dur = float(audio.get("duration", 0))
    width, height = get_output_dims()
    want_fps = float(CONFIG.get("fps", 24))
    if (not all(math.isfinite(v) for v in (fps, duration, audio_dur, expected))
            or abs(fps - want_fps) > 0.01 or abs(duration - expected) > 0.1
            or abs(audio_dur - expected) > 0.1
            or (video.get("width"), video.get("height")) != (width, height)
            or audio.get("channels") != 2):
        raise RuntimeError(f"Invalid media streams: video={duration}s {fps}fps, "
                           f"audio={audio_dur}s; expected {expected}s {width}x{height} stereo")
    return {"video_duration": duration, "audio_duration": audio_dur,
            "fps": fps, "width": width, "height": height, "channels": 2}


def _promote_media(final_clip, output, scenes, dialogue_audios):
    final_clip, output = Path(final_clip), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    private = ROOT / "_temp"
    private.mkdir(exist_ok=True)
    if private.resolve().is_relative_to(Path(CONFIG["output_dir"]).resolve()):
        raise RuntimeError("Candidate directory must be outside the public videos directory")
    candidate = private / f"{output.stem}.{uuid.uuid4().hex}.candidate.mp4"
    try:
        if should_stop():
            raise RuntimeError("Cancelled before publication")
        shutil.copy2(final_clip, candidate)
        _LAST_ASSEMBLY["streams"] = validate_media(candidate, scenes)
        # EBU R128: the true-peak gate existed but integrated loudness was
        # measured and never asserted, so a failed loudnorm pass published a
        # master at whatever level it happened to land on. Gate the NARRATION
        # against the speech target, with room for the music bed the mix adds
        # on top (EBU R128 s4 anchor-based normalisation).
        loud = measure_loudness(candidate)
        if loud is None:
            raise RuntimeError("Loudness measurement failed — cannot verify the mix")
        _LAST_ASSEMBLY["loudness"] = loud
        # Programme = speech anchor + bed, so the ceiling is the target plus
        # the bed's contribution (EBU R128 s4 anchor-based normalisation).
        # The floor is deliberately wide: the BED pushes measured LUFS DOWN,
        # and a 1.0 LU floor false-failed normal mixes. The ceiling is the
        # part that catches real problems (an un-normalised master is far
        # LOUDER, not quieter).
        _hi = float(CONFIG.get("lufs_target", -14)) + 3.0
        _lo = float(CONFIG.get("lufs_target", -14)) - 3.0
        if not (_lo <= loud["lufs"] <= _hi):
            raise RuntimeError(
                f"Loudness gate failed: {loud['lufs']:.1f} LUFS outside "
                f"[{_lo:.0f}, {_hi:.0f}] (target {CONFIG.get('lufs_target')}, "
                f"speech anchor + music bed)")
        # LRA is a WARNING, never a block. Measured on this project's own
        # music beds at the default music_volume, LRA lands at 10.6-17.3 LU —
        # so a hard threshold at 14 aborted renders deterministically on two
        # of three tracks, and which track you get is a mood-hash coin flip.
        # loudnorm's LRA is also a 3-second-window estimate, not a
        # broadcast-grade meter, so it is not trustworthy enough to abort on.
        _LAST_ASSEMBLY["lra"] = loud["lra"]
        _lra_max = float(CONFIG.get("lra_max", 14.0))
        if loud["lra"] > _lra_max:
            log(f"  [WARN] mix is wide (LRA {loud['lra']:.1f} LU > "
                f"{_lra_max:g}) — narration may pump against the bed. "
                f"RAISING music_volume compresses it; lowering it does not.",
                1)
        peak = qa_true_peak(candidate)
        _LAST_ASSEMBLY.update({"true_peak": peak, "tp_peak_db": peak["peak_dbtp"]})
        if not peak["passed"]:
            raise RuntimeError(f"True-peak gate failed: {peak}")
        av = qa_av_sync(candidate, scenes, dialogue_audios)
        _LAST_ASSEMBLY["qa_av_sync"] = av
        if (not isinstance(av, dict) or not av.get("passed") or av.get("errors")
                or av.get("violations") or not av.get("checked")
                or len(av.get("skipped", [])) > len(scenes) / 2):
            raise RuntimeError(f"A/V sync gate failed: {av}")
        if should_stop():
            raise RuntimeError("Cancelled before optional QA")
        # ponytail: someone watches the finished file — code fails loud on
        # black renders, VLM grades frames warn-only. No unwatched publish.
        _LAST_ASSEMBLY["qa_final_black_s"] = qa_final_black(candidate)
        _LAST_ASSEMBLY["qa_final_frames"] = qa_final_frames(candidate, private) or "skipped"
        findings = qa_auto_editor(candidate, scenes, dialogue_audios)
        _LAST_ASSEMBLY["qa_auto_editor"] = "skipped" if findings is None else findings
        if should_stop():
            raise RuntimeError("Cancelled before version rotation")
        rotate_versions(output, preserve_current=True)
        if should_stop():
            raise RuntimeError("Cancelled before atomic publication")
        try:
            candidate.replace(output)
        except OSError as e:
            # Path.replace() is a rename, which fails with EXDEV when
            # _temp and output_dir are on different volumes. All the GPU
            # work is done at this point — copy across, then swap. Narrow
            # to EXDEV: a PermissionError (output open in a player) is a
            # different problem and must not be mislabelled "cross-volume".
            if getattr(e, "errno", None) != errno.EXDEV:
                raise
            log("  [WARN] cross-volume promote — copying instead of renaming", 1)
            staged = output.with_name(output.name + f".{uuid.uuid4().hex}.incoming")
            try:
                shutil.copy2(candidate, staged)
                os.replace(staged, output)
            finally:
                staged.unlink(missing_ok=True)
        _LAST_ASSEMBLY["promoted"] = True
        return output
    except Exception as e:
        _LAST_ASSEMBLY.update({"promoted": False, "error": str(e)})
        final_clip.unlink(missing_ok=True)
        raise
    finally:
        candidate.unlink(missing_ok=True)

# --- Video Assembler v2 (audio-master-first) -------------------------
def pick_music_track(tracks, scenes=None):
    """P3: mood rotation instead of first-alphabetical (deterministic).

    Dominant scene mood hashes to a track index; no scenes = track 0.
    Same script + same music dir = same bed. Quarantine rips never pass here.
    """
    import hashlib as _hl
    tracks = sorted(tracks)
    if not tracks:
        return None
    if not scenes:
        return tracks[0]
    moods = [str(s.get("mood", "") or "").lower() for s in scenes]
    dom = max(sorted(set(moods)), key=moods.count) if moods else ""
    # M1: hash(str) is salted per process — md5 keeps it deterministic.
    idx = int(_hl.md5(dom.encode("utf-8")).hexdigest(), 16) % len(tracks)
    return tracks[idx]


def _sub_font_args():
    """P3 ops: absolute fontfile (fontconfig BROKEN in ffmpeg 9 — hook lesson).

    Returns (fontsdir_prefix, force_style_font) for the subtitles filter.
    Dormant until subtitles:true; enabling without this segfaults like hooks did.
    """
    for cand in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/impact.ttf"):
        if Path(cand).exists():
            d = str(Path(cand).parent).replace("\\", "/").replace(":", "\\:")
            name = Path(cand).stem
            return f"fontsdir='{d}':", f"FontName={name},"
    return "", ""


# ponytail: last-assembly receipt (per-scene clip/slot/loops + mix/mux rcs +
# music presence + TP check). export_edl persists it; _produce_inner adds QA
# outputs. Read-only for dashboards; overwritten every assembly.
_LAST_ASSEMBLY = {}
# Keys the CLIPS phase owns. Assembly used to start with
# _LAST_ASSEMBLY.clear(), which silently threw these away — so a still-pan
# downgrade or a fast-tier episode was invisible in the final receipt, which
# is exactly when someone reads the receipt.
_CLIP_PHASE_KEYS = ("cinematic_fallbacks", "video_clips", "parallax_clips",
                    "h3_tiers", "duplicate_stills", "relay_used", "colour_grade",
                    "clip_still_drift", "clip_still_vlm_flags")


def _clear_assembly_keys():
    """Drop only the previous assembly's keys, keeping clip-phase facts."""
    for k in [k for k in _LAST_ASSEMBLY if k not in _CLIP_PHASE_KEYS]:
        _LAST_ASSEMBLY.pop(k, None)

# One source of truth for the true-peak ceiling shared by the assembler
# limiter and the QA gate. They drifted apart before, which made the gate
# measure a different target than the mix was normalised to.
_TP_LIMIT = -2.0
_TP_TOL = 0.1
# The limiter works on SAMPLE peak; the gate measures TRUE peak. Inter-sample
# overshoot from the resample/convert runs ~0.15 dB above sample peak, so a
# limiter set exactly at the ceiling publishes a file the gate then rejects.
# A real ch900 render measured -1.85 dBTP against a -1.9 limit and refused to
# promote: 0.05 dB over, on a chain whose margin was zero by construction.
# Give the limiter headroom so the ceiling is met, and keep the gate tight.
_TP_LIMIT_HEADROOM = 0.3


def _limit_only(src_wav, dst_wav, sr=44100, timeout=300):
    """Peak-limit without touching integrated loudness.

    Used for the post-music mix. The old code ran loudnorm TWICE — once on
    the voice to `lufs_target`, then again on voice+bed to the SAME target.
    The second pass can only attenuate everything back down by whatever the
    bed added, which makes the narration level a function of whichever music
    track the mood-hash happened to pick, and it changes discontinuously when
    a chapter has no music at all.

    EBU R128 s4 covers this case: for content with speech as the main
    component, normalise on the SPEECH anchor and apply peak limiting to the
    programme, rather than re-normalising the programme to a target that
    would drag the dialogue around. Narration level is now fixed by the
    voice pass alone.
    """
    try:
        filt = (f"alimiter=limit={_TP_LIMIT - _TP_LIMIT_HEADROOM:.2f}dB"
                f":level=disabled:attack=5:release=50")
        p = subprocess.run(
            [CONFIG["ffmpeg"], "-y", "-v", "error", "-i", str(src_wav),
             "-af", filt, "-c:a", "pcm_s16le", "-ar", str(sr), str(dst_wav)],
            capture_output=True, timeout=timeout)
        return p.returncode == 0 and Path(dst_wav).exists()
    except Exception:
        return False


def measure_loudness(path, lufs_target=None):
    """Integrated loudness (LUFS) + true peak of a file, per EBU R128.

    `input_i` is the gated integrated loudness from ffmpeg's loudnorm
    measurement pass. Returns None if it cannot be measured.
    """
    target = float(lufs_target if lufs_target is not None
                   else CONFIG.get("lufs_target", -14))
    try:
        proc = subprocess.run(
            [CONFIG["ffmpeg"], "-hide_banner", "-nostats", "-i", str(path),
             "-map", "0:a:0", "-af",
             f"loudnorm=I={target}:TP={_TP_LIMIT}:LRA=11:print_format=json",
             "-f", "null", "-"], capture_output=True, text=True, timeout=300)
        blocks = re.findall(r'\{[^{}]*"input_i"[^{}]*\}', proc.stderr or "", re.DOTALL)
        if not blocks:
            return None
        m = json.loads(blocks[-1])
        return {"lufs": float(m["input_i"]),
                "true_peak": float(m["input_tp"]),
                "lra": float(m["input_lra"])}
    except Exception:
        return None


def _loudnorm_dual(src_wav, dst_wav, lufs, sr=44100, timeout=300):
    """Two-pass loudnorm: measure, then apply with measured values + linear.
    Single-pass loudnorm overshoots TP by ~0.3dB on hot mixes (measured
    -1.7dBFS vs -2.0 target) and trips the QA true-peak gate. Returns bool.

    ponytail: the LRA target is raised to the MEASURED input LRA when the
    source is wider than our 11 LU target. ffmpeg reverts linear=true to
    dynamic mode unless "target LRA >= source LRA" (ffmpeg loudnorm docs),
    and a dynamic fallback pumps the narration against the bed — silently,
    because the alimiter downstream still holds true peak, so every gate
    stays green. Narration currently measures LRA ~5.3 so this is a no-op
    today; it is here so a wide-dynamic delivery (a shouted line over a
    whisper) cannot silently lose linear gain later.
    """
    try:
        filt = f"loudnorm=I={lufs}:TP={_TP_LIMIT}:LRA=11:print_format=json"
        # ponytail: no -v error here — loudnorm JSON is INFO-level; error
        # loglevel swallowed it and every run fell back to un-normed master.
        p1 = subprocess.run(
            [CONFIG["ffmpeg"], "-y", "-hide_banner", "-nostats", "-i", str(src_wav),
             "-map", "0:a:0", "-af", filt, "-f", "null", "-"],
            capture_output=True, text=True, timeout=timeout)
        blocks = re.findall(r"\{[^{}]*\"input_tp\"[^{}]*\}", p1.stderr or "", re.DOTALL)
        if p1.returncode or not blocks:
            return False
        m = json.loads(blocks[-1])
        # Every value that reaches the filter string must be finite AND inside
        # ffmpeg's accepted range, or ffmpeg rejects the whole filter and
        # this function returns False — which downgrades the publish to an
        # un-normalized master. Probed against the installed ffmpeg 9.0.1
        # (accepted / rejected):
        #   LRA              1 .. 50      /  0.5, 51, -inf, nan
        #   measured_I      -99 .. 0      /  -100, inf, -inf, nan
        #   measured_TP     -99 .. 99     /  +/-100
        #   measured_LRA      0 .. 99     /  100, 999, -inf, nan
        #   measured_thresh -99 .. 0      /  1, +/-1e9, -inf, nan
        #   offset          -99 .. 99     /  100, +/-1e9, inf, -inf, nan
        # A silent master measures input_i=-inf and target_offset=inf, which
        # is the case that used to reach ffmpeg verbatim.
        _RANGES = {                      # key: (lo, hi, default)
            "input_i": (-99.0, 0.0, None),
            "input_tp": (-99.0, 99.0, _TP_LIMIT),
            "input_lra": (0.0, 99.0, 11.0),
            "input_thresh": (-99.0, 0.0, -70.0),
            "target_offset": (-99.0, 99.0, 0.0),
        }

        def _num(key):
            lo, hi, dflt = _RANGES[key]
            if dflt is None:
                dflt = float(lufs)      # input_i: the value we are targeting
            try:
                v = float(m.get(key, dflt))
            except (TypeError, ValueError):
                return float(dflt)
            if v != v or v in (float("inf"), float("-inf")):
                return float(dflt)       # NaN and +/-inf both reject the filter
            return max(lo, min(hi, v))

        lra_src = _num("input_lra")
        lra_target = max(1.0, min(50.0, lra_src))
        if lra_target <= 11.0:
            lra_target = 11.0  # keep the shipped target when the source is narrower
        apply = (f"loudnorm=I={lufs}:TP={_TP_LIMIT}:LRA={lra_target:g}:"
                 f"measured_I={_num('input_i'):g}:"
                 f"measured_TP={_num('input_tp'):g}:"
                 f"measured_LRA={lra_src:g}:"
                 f"measured_thresh={_num('input_thresh'):g}:"
                 f"offset={_num('target_offset'):g}:linear=true,"
                 f"alimiter=limit={_TP_LIMIT}dB:level=disabled:attack=5:release=50")
        p2 = subprocess.run(
            [CONFIG["ffmpeg"], "-y", "-v", "error", "-i", str(src_wav),
             "-filter:a", apply, "-c:a", "pcm_s16le", "-ar", str(sr), str(dst_wav)],
            capture_output=True, timeout=timeout)
        return p2.returncode == 0 and Path(dst_wav).exists()
    except Exception:
        return False


def assemble_video_v2(scene_clips, scenes, dialogue_audios, chapter_num, subtitles_path):
    """Audio-master-first assembly. The v1 chain encoded voice 4-5x (mixed
    AAC -> concat AAC -> subs AAC -> loudnorm AAC): every generation costs
    quality plus ~20-50ms padding, and concat joints click every 2.5s.
    v2 builds ONE sample-exact narration wav in numpy, concats video via
    demuxer stream-copy, and encodes AAC exactly once.
    """
    import numpy as _np
    _clear_assembly_keys()   # not clear(): keeps the clip-phase facts
    if should_stop():
        raise RuntimeError("Cancelled before assembly")
    temp = ROOT / "_temp"
    temp.mkdir(exist_ok=True)
    sr = 44100
    fps = int(CONFIG.get("fps", 24))
    out_w, out_h = get_output_dims()
    if len(scene_clips) != len(scenes) or not scenes:
        raise RuntimeError("Assembly requires one clip per scene")
    for scene in scenes:
        scene["_dur"] = math.ceil(float(scene.get("_dur", CONFIG["scene_duration"])) * fps) / fps
    hook_on = bool(CONFIG.get("hook_enabled", False))
    hook_clip = temp / "hook.mp4"
    if hook_on:
        try:
            hook_clip.unlink()
        except Exception:
            pass
        # ponytail: audio AND video must agree on the hook card. If the card
        # fails to build, disable hook for the whole assembly — no silent
        # 1.5s picture/voice drift either direction.
        hook_on = bool(create_hook_clip(scenes, chapter_num, hook_clip))

    def _read_wav(path):
        p = subprocess.run(
            [CONFIG["ffmpeg"], "-y", "-v", "error", "-i", str(path),
             "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
            capture_output=True, timeout=120).stdout
        return _np.frombuffer(p, dtype=_np.float32)

    # 1. Master narration: lead + voice + tail per scene, sample-exact.
    # ponytail: STEREO master. The old mono master collapsed stereo beds
    # and forced a mono ship; 69s stereo f32 is ~24MB — negligible.
    master = [_np.zeros((0, 2), dtype=_np.float32)]
    t = 0.0
    starts = []
    for i, scene in enumerate(scenes):
        dur = float(scene.get("_dur", CONFIG["scene_duration"]))
        aud = dialogue_audios[i] if i < len(dialogue_audios) else None
        lead = float(scene.get("_lead", 0.2))
        seg = _np.zeros((int(dur * sr), 2), dtype=_np.float32)
        if aud and Path(aud).exists():
            w = _read_wav(aud)
            n = min(len(seg) - int(lead * sr), len(w))
            if n < len(w):
                log(f"  [WARN] Scene {scene.get('scene_number', i + 1)} voice "
                    f"truncated by {len(w) - n} samples", 2)
            if n > 0:
                seg[int(lead * sr):int(lead * sr) + n, 0] = w[:n]
                seg[int(lead * sr):int(lead * sr) + n, 1] = w[:n]
        # ponytail: codex 0.05s fades (assembly.md). v2's numpy concat
        # shipped hard boundaries (clicks); v1 had fades. Silence-heavy
        # slots are unaffected; edge-hugging voice loses the click.
        _fl = int(0.05 * sr)
        if len(seg) > 2 * _fl:
            _ramp = _np.linspace(0, 1, _fl, dtype=_np.float32)[:, None]
            seg[:_fl] *= _ramp
            seg[-_fl:] *= _ramp[::-1]
        master.append(seg)
        starts.append(t)
        t += dur
    if hook_on:
        hook_sil = _np.zeros((int(1.5 * sr), 2), dtype=_np.float32)
        master.insert(1, hook_sil)
        starts = [s + 1.5 for s in starts]
        total = 1.5 + t
    else:
        total = t
    for i, s in enumerate(scenes):
        s["_cap_start"] = round(starts[i], 2)
        s["_cap_dur"] = round(float(s.get("_dur", CONFIG["scene_duration"])), 2)
    subtitles_path = create_ass_subtitles(scenes, temp / "subtitles.ass", dialogue_audios)
    master_wav = temp / "master_voice.wav"
    _np.concatenate(master).astype(_np.float32).tofile(str(master_wav))
    # wav header via ffmpeg (raw -> wav), then loudnorm once (still lossless)
    subprocess.run([CONFIG["ffmpeg"], "-y", "-v", "error", "-f", "f32le",
                    "-ar", str(sr), "-ac", "2", "-i", str(master_wav),
                    "-c:a", "pcm_s16le", str(master_wav.with_suffix(".pcm.wav"))],
                   capture_output=True, timeout=120)
    master_wav = master_wav.with_suffix(".pcm.wav")
    norm_wav = temp / "master_norm.wav"
    lufs = float(CONFIG.get("lufs_target", -14))
    _norm_ok = _loudnorm_dual(master_wav, norm_wav, lufs, sr)
    if not _norm_ok:
        # ponytail: loudnorm failure used to flow silently into a vague
        # "v2 mux failed". Fall back to the un-normed master, loudly.
        log("  [WARN] voice loudnorm failed, using un-normed master", 1)
        norm_wav = master_wav

    # 2. Video: normalize (as v1) then demuxer concat, stream copy, no re-encode.
    fit = vertical_fit_filter(out_w, out_h)
    # ponytail: hook card is a real video segment in v2 (v1 had it, v2
    # silently skipped it and shipped 1.5s of picture/voice drift).
    clip_items = []
    if hook_on and hook_clip.exists():
        clip_items.append((hook_clip, 1.5))
    clip_items += [(clip, float(scene.get("_dur", CONFIG["scene_duration"])))
                   for clip, scene in zip(scene_clips, scenes)]
    normed = []
    _receipt = []  # per-scene assembly receipt (src clip dur/slot/loops/seams)
    for idx, (clip, dur) in enumerate(clip_items):
        norm = temp / f"v2norm_{idx:02d}.mp4"
        # ponytail: computed loops, not fixed -stream_loop 3. Short talking
        # heads used to restart 2-3x per scene (lip seams at every restart);
        # long clips decoded 4x for nothing. loops=0 (flag omitted)
        # when the clip already covers the slot.
        import math as _math
        _cdur = 0.0
        try:
            _pr = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "csv=p=0", str(clip)],
                capture_output=True, text=True, timeout=30)
            _cdur = max(0.0, float((_pr.stdout or "").strip().splitlines()[0]))
        except Exception:
            _cdur = 0.0
        _loops = max(0, int(_math.ceil(dur / _cdur)) - 1) if _cdur > 0 else 3
        _seams = [round(_cdur * k, 2) for k in range(1, _loops + 1)] if _loops else []
        _receipt.append({"clip": Path(clip).name, "clip_dur": round(_cdur, 2),
                         "slot": dur, "loops": _loops, "seams": _seams})
        _loop_args = ["-stream_loop", str(_loops)] if _loops > 0 else []
        cmd = [CONFIG["ffmpeg"], "-y", *_loop_args, "-i", str(clip),
               "-vf", f"{fit},fps={fps}",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
               "-pix_fmt", "yuv420p", "-an", "-t", str(dur), str(norm)]
        _nrc = subprocess.run(cmd, capture_output=True, timeout=120).returncode
        _receipt[-1].update({"norm_rc": _nrc, "norm_ok": bool(_nrc == 0 and norm.exists())})
        if _nrc == 0 and norm.exists():
            normed.append(norm)
        else:
            # ponytail: fail loud, never silent-fallback. A raw heterogeneous
            # clip in a -c copy demuxer concat risks timebase/codec mismatch
            # in the shipped file; the clip name tells exactly which scene.
            log(f"  [FAIL] scene norm failed ({Path(clip).name}) — aborting, no raw fallback", 1)
            _clear_assembly_keys()
            _LAST_ASSEMBLY.update({"chapter": chapter_num, "failed_at": f"norm:{Path(clip).name}"})
            return None
    lst = temp / "v2list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in normed), encoding="utf-8")
    vcat = temp / "v2cat.mp4"
    vcopy = subprocess.run(
        [CONFIG["ffmpeg"], "-y", "-v", "error", "-f", "concat", "-safe", "0",
         "-i", str(lst), "-c", "copy", str(vcat)],
        capture_output=True, timeout=300).returncode == 0 and vcat.exists()

    # 3. Mux once: single AAC encode. Optional one-pass music duck.
    music_dir = Path(CONFIG.get("music_dir", ""))
    mus = sorted(list(music_dir.glob("*.mp3")) + list(music_dir.glob("*.wav"))) if music_dir.exists() else []
    muxed = temp / "v2mux.mp4"
    _bed = pick_music_track(mus, scenes)
    _mix_rc, _fnorm_rc, _bed_name = None, None, None
    if _bed and vcopy:
        _bed_name = Path(_bed).name
        vol = float(CONFIG.get("music_volume", 0.15))
        # ponytail: ducked + normalize=0 + stereo, mirroring the v1 chain.
        # Plain amix defaults normalize=1 (voice dipped ~6dB, no makeup);
        # mono voice collapsed stereo beds. Ducking honors audio_ducking.
        if bool(CONFIG.get("audio_ducking", True)):
            fc = (f"[1:a]volume={vol},afade=t=in:st=0:d=2,"
                  f"afade=t=out:st={max(0, total - 3)}:d=3,aformat=channel_layouts=stereo[music];"
                  f"[0:a]aformat=channel_layouts=stereo[voice];"
                  f"[music][voice]sidechaincompress=threshold=0.02:ratio=8:"
                  f"attack=20:release=400:makeup=1[ducked];"
                  f"[ducked][voice]amix=inputs=2:duration=first:normalize=0[aout]")
        else:
            fc = (f"[1:a]volume={vol},afade=t=in:st=0:d=2,"
                  f"afade=t=out:st={max(0, total - 3)}:d=3,aformat=channel_layouts=stereo[music];"
                  f"[0:a]aformat=channel_layouts=stereo[voice];"
                  f"[music][voice]amix=inputs=2:duration=first:normalize=0[aout]")
        mix_wav = temp / "v2voice_mix.wav"
        _mix_rc = subprocess.run(
            [CONFIG["ffmpeg"], "-y", "-i", str(norm_wav), "-stream_loop", "-1",
             "-i", str(_bed), "-filter_complex", fc,
             "-map", "[aout]", "-c:a", "pcm_s16le", "-ar", "44100", "-t", str(total),
             str(mix_wav)],
            capture_output=True, timeout=300).returncode
        ok = _mix_rc == 0 and mix_wav.exists()
        if ok:
            # ponytail: post-MUSIC pass is a LIMIT, not a second loudnorm.
            # Re-normalising the mix to the same target the voice already
            # met made the narration level depend on the music track's
            # loudness, and jumped when a chapter had no bed at all. EBU
            # R128 s4 (anchor-based normalisation) is the right shape here:
            # fix the speech level, cap the programme peaks.
            final_voice = temp / "v2voice_final.wav"
            ok2 = _limit_only(mix_wav, final_voice, sr)
            if not ok2:
                log("  [WARN] mix peak-limit failed, using un-limited mix", 1)
            _fnorm_rc = bool(ok2)
            voice_track = str(final_voice) if ok2 else str(mix_wav)
            _LAST_ASSEMBLY["music_bed"] = _bed_name
        else:
            voice_track = str(norm_wav)
    else:
        # Load-bearing, do not "simplify" away. With no music bed there is no
        # second pass at all — but that is correct, because `_loudnorm_dual`
        # already appends its own alimiter, so the narration is both at
        # target and peak-safe without a separate limit stage.
        voice_track = str(norm_wav)
    _mux_rc, _tp_peak = None, None
    if vcopy:
        _mux_rc = subprocess.run(
            [CONFIG["ffmpeg"], "-y", "-i", str(vcat), "-i", str(voice_track),
             "-map", "0:v", "-map", "1:a:0", "-c:v", "copy",
             "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
             "-t", str(total), str(muxed)],
            capture_output=True, timeout=300).returncode
        ok = _mux_rc == 0 and muxed.exists()
        if ok:
            # ponytail: codex binds assembly — shipped audio is stereo, always
            # (mono master collapsed beds; v2 master is stereo by construction).
            try:
                _ch = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "a:0",
                     "-show_entries", "stream=channels", "-of", "csv=p=0",
                     str(muxed)],
                    capture_output=True, text=True, timeout=60)
                _chans = _ch.stdout.strip().splitlines()
                if _ch.returncode == 0 and _chans and int(_chans[0]) != 2:
                    log(f"  [FAIL] shipped audio is not stereo (channels={_chans[0]}) — aborting", 1)
                    return None
            except Exception as e:
                log(f"  [WARN] stereo assert skipped ({e})", 2)
    else:
        ok = False
    if not ok:
        log("  [WARN] v2 mux failed", 1)
        _clear_assembly_keys()
        _LAST_ASSEMBLY.update({"chapter": chapter_num, "failed_at": "mux", "mux_rc": _mux_rc})
        return None
    final_clip = muxed

    # 4. Captions burn (the single video re-encode after norm).
    if (CONFIG.get("subtitles", False) and subtitles_path
            and Path(subtitles_path).exists() and final_clip.exists()):
        sub_clip = temp / "v2subs.mp4"
        sub_esc = str(subtitles_path).replace("\\", "/").replace(":", "\\:")
        cap_fs = 64 if out_h > out_w else 28
        cap_mv = int(CONFIG.get("caption_safe_margin_v", 320 if out_h > out_w else 60))
        _fd, _fn = _sub_font_args()
        cmd = [CONFIG["ffmpeg"], "-y", "-i", str(final_clip),
               "-vf", f"subtitles='{sub_esc}':{_fd}force_style='{_fn}FontSize={cap_fs},Outline=3,Shadow=1,MarginV={cap_mv}'",
               "-c:v", "libx264", "-preset", "fast", "-crf", "20",
               "-pix_fmt", "yuv420p", "-c:a", "copy", str(sub_clip)]
        if subprocess.run(cmd, capture_output=True, timeout=300).returncode == 0:
            final_clip = sub_clip

    platform = str(CONFIG.get("platform", "youtube")).lower()
    output = Path(CONFIG["output_dir"]) / f"ch{chapter_num:03d}_{platform}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    # ponytail: assembly receipt — per-scene clip/slot/loops, mix/mux rcs,
    # music presence, TP check. export_edl persists it; _produce_inner adds
    # QA outputs. No receipt = the R3 observability gap that hid the 9-16
    # music/qa state.
    #
    # Merge, do NOT clear: the clips phase already recorded cinematic_fallbacks,
    # video_clips and h3_tiers here, and clear() silently threw them away —
    # which is why a still-pan downgrade and a fast-tier episode were both
    # invisible in the receipt.
    _LAST_ASSEMBLY.update({
        "chapter": chapter_num, "total": round(total, 2), "hook_duration": 1.5 if hook_on else 0.0,
        "scenes": _receipt, "music_bed": _bed_name,
        "voice_track": Path(voice_track).name,
        "mix_rc": _mix_rc, "final_limit_rc": _fnorm_rc,
        "vcopy": bool(vcopy), "mux_rc": _mux_rc, "tp_peak_db": _tp_peak,
        "lufs_target": lufs,
        "output_mb": round(final_clip.stat().st_size / 1048576, 1)
        if final_clip.exists() else 0.0,
    })
    try:
        promoted = _promote_media(final_clip, output, scenes, dialogue_audios)
        srt = Path(subtitles_path).with_suffix(".srt")
        if srt.is_file():
            srt.replace(output.with_suffix(".srt"))
        return promoted
    finally:
        if not os.environ.get("KEEP_TEMP"):
            shutil.rmtree(temp, ignore_errors=True)


# --- Video Assembler (legacy path) ---------------------------------
def add_social_audio(video_path, output_path, total_dur, scenes=None):
    """Mix background music under voice with ducking, whoosh, loudnorm."""
    music_dir = Path(CONFIG.get("music_dir", ""))
    music_files = []
    if music_dir.exists():
        music_files = list(music_dir.glob("*.mp3")) + list(music_dir.glob("*.wav"))
    if not music_files:
        return False
    # M4: legacy path gets the same mood rotation (v1 default = single bed anyway).
    music = pick_music_track(music_files, scenes) or sorted(music_files)[0]
    vol = float(CONFIG.get("music_volume", 0.15))
    duck = bool(CONFIG.get("audio_ducking", True))
    whoosh = bool(CONFIG.get("sfx_whoosh", True)) and bool(CONFIG.get("hook_enabled", False))
    output_path = Path(output_path)

    if duck:
        fc = (
            f"[1:a]volume={vol},afade=t=in:st=0:d=2,"
            f"afade=t=out:st={max(0, total_dur - 3)}:d=3,apad[music];"
            "[0:a]aformat=sample_fmts=fltp:channel_layouts=stereo[voice];"
            "[music][voice]sidechaincompress=threshold=0.02:ratio=8:"
            "attack=20:release=400:makeup=1[ducked];"
            "[ducked][voice]amix=inputs=2:duration=first:dropout_transition=0[aout]"
        )
    else:
        fc = (
            f"[1:a]volume={vol},afade=t=in:st=0:d=2,"
            f"afade=t=out:st={max(0, total_dur - 3)}:d=3[music];"
            "[0:a]volume=1.0[voice];[music][voice]amix=inputs=2:duration=first[aout]"
        )
    cmd = [
        CONFIG["ffmpeg"], "-y", "-i", str(video_path),
        "-stream_loop", "-1", "-i", str(music),
        "-filter_complex", fc, "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
        "-shortest", str(output_path),
    ]
    if subprocess.run(cmd, capture_output=True, timeout=300).returncode != 0:
        fc_simple = (
            f"[1:a]volume={vol},afade=t=in:st=0:d=2,"
            f"afade=t=out:st={max(0, total_dur - 3)}:d=3[music];"
            "[0:a]volume=1.0[voice];[music][voice]amix=inputs=2:duration=first[aout]"
        )
        cmd_simple = cmd[:]
        cmd_simple[cmd_simple.index(fc)] = fc_simple
        if subprocess.run(cmd_simple, capture_output=True, timeout=300).returncode != 0:
            return False

    work = output_path
    if whoosh:
        whoosh_out = work.parent / "with_whoosh.mp4"
        hook_at = 1.3
        wc = (
            "sine=frequency=900:beep_factor=3:duration=0.4:sample_rate=44100,"
            f"volume=0.25,afade=t=out:st=0.25:d=0.15,adelay={int(hook_at * 1000)}|{int(hook_at * 1000)}[fx];"
            "[0:a][fx]amix=inputs=2:duration=first[aout]"
        )
        cmd = [CONFIG["ffmpeg"], "-y", "-i", str(work), "-filter_complex", wc,
               "-map", "0:v", "-map", "[aout]", "-c:v", "copy",
               "-c:a", "aac", "-b:a", "128k", str(whoosh_out)]
        if subprocess.run(cmd, capture_output=True, timeout=120).returncode == 0:
            work = whoosh_out

    # SFX library: drop tagged sounds at hook + midpoint if present
    sfx_dir = Path(CONFIG.get("sfx_dir", str(ROOT / "sfx")))
    if sfx_dir.exists():
        sfx_files = sorted(list(sfx_dir.glob("*.mp3")) + list(sfx_dir.glob("*.wav")))[:2]
        marks = [1.3, total_dur * 0.6]
        for sfx, at in zip(sfx_files, marks):
            sfx_out = work.parent / f"sfx_{int(at)}.mp4"
            ms = int(at * 1000)
            cmd = [CONFIG["ffmpeg"], "-y", "-i", str(work), "-i", str(sfx),
                   "-filter_complex",
                   f"[1:a]volume=0.5,adelay={ms}|{ms}[fx];[0:a][fx]amix=inputs=2:duration=first[aout]",
                   "-map", "0:v", "-map", "[aout]",
                   "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", str(sfx_out)]
            if subprocess.run(cmd, capture_output=True, timeout=120).returncode == 0:
                work = sfx_out

    # ponytail: loudness moved out — it must run even with no music,
    # or quiet mixes ship and players boost the noise floor.
    if work != output_path:
        shutil.copy2(work, output_path)
    return output_path.exists()


def make_bridge(a_path, b_path, out_path, dur_a, temp, out_w, out_h, bridge_len):
    """Generated connector shot between two clips. Per-step errors logged."""
    def _fail(step, proc=None):
        err = ""
        if proc is not None:
            err = (proc.stderr[-250:] if isinstance(proc.stderr, str)
                   else proc.stderr.decode("utf-8", errors="replace")[-250:])
        log(f"  [WARN] Bridge {step} failed: {err}", 2)
        return False

    fa = temp / (out_path.stem + "_fa.png")
    fb = temp / (out_path.stem + "_fb.png")
    seg_a = temp / (out_path.stem + "_sa.mp4")
    seg_b = temp / (out_path.stem + "_sb.mp4")
    half = round(bridge_len / 2 + 0.15, 2)
    fps = int(CONFIG.get("fps", 24))
    fr = max(1, int(half * fps))
    p = subprocess.run(
        [CONFIG["ffmpeg"], "-y", "-sseof", "-0.5", "-i", str(a_path),
         "-vframes", "1", str(fa)], capture_output=True, text=True, timeout=60)
    if p.returncode != 0 or not fa.exists():
        return _fail("frame-A", p)
    p = subprocess.run(
        [CONFIG["ffmpeg"], "-y", "-i", str(b_path),
         "-vframes", "1", str(fb)], capture_output=True, text=True, timeout=60)
    if p.returncode != 0 or not fb.exists():
        return _fail("frame-B", p)
    za = [CONFIG["ffmpeg"], "-y", "-loop", "1", "-i", str(fa),
          "-vf", f"scale={out_w}:{out_h},zoompan=z='min(1.12,1.0+0.12*on/{fr})':"
                 f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={fr}:fps={fps}:s={out_w}x{out_h}",
          "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
          "-pix_fmt", "yuv420p", "-t", str(half), str(seg_a)]
    zb = [CONFIG["ffmpeg"], "-y", "-loop", "1", "-i", str(fb),
          "-vf", f"scale={out_w}:{out_h},zoompan=z='max(1.0,1.12-0.12*on/{fr})':"
                 f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={fr}:fps={fps}:s={out_w}x{out_h}",
          "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
          "-pix_fmt", "yuv420p", "-t", str(half), str(seg_b)]
    p = subprocess.run(za, capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        return _fail("zoom-A", p)
    p = subprocess.run(zb, capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        return _fail("zoom-B", p)
    aa = temp / (out_path.stem + "_aa.wav")
    ab = temp / (out_path.stem + "_ab.wav")
    p = subprocess.run(
        [CONFIG["ffmpeg"], "-y", "-ss", str(max(0.0, dur_a - half)), "-t", str(half),
         "-i", str(a_path), "-c:a", "pcm_s16le", str(aa)],
        capture_output=True, text=True, timeout=60)
    if p.returncode != 0 or not aa.exists():
        # ponytail: source may be video-only; silent pad keeps bridge alive
        p2 = subprocess.run(
            [CONFIG["ffmpeg"], "-y", "-f", "lavfi",
             "-i", f"anullsrc=r=44100:cl=stereo:d={half}",
             "-c:a", "pcm_s16le", str(aa)],
            capture_output=True, text=True, timeout=60)
        if p2.returncode != 0 or not aa.exists():
            return _fail("audio-A", p)
    p = subprocess.run(
        [CONFIG["ffmpeg"], "-y", "-t", str(half),
         "-i", str(b_path), "-c:a", "pcm_s16le", str(ab)],
        capture_output=True, text=True, timeout=60)
    if p.returncode != 0 or not ab.exists():
        # ponytail: source may be video-only; silent pad keeps bridge alive
        p2 = subprocess.run(
            [CONFIG["ffmpeg"], "-y", "-f", "lavfi",
             "-i", f"anullsrc=r=44100:cl=stereo:d={half}",
             "-c:a", "pcm_s16le", str(ab)],
            capture_output=True, text=True, timeout=60)
        if p2.returncode != 0 or not ab.exists():
            return _fail("audio-B", p)
    cmd = [CONFIG["ffmpeg"], "-y", "-i", str(seg_a), "-i", str(seg_b),
           "-i", str(aa), "-i", str(ab),
           "-filter_complex",
           f"[0:v][1:v]xfade=transition=fade:duration=0.25:offset={half - 0.25}[vout];"
           f"[2:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[ba];"
           f"[3:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[bb];"
           f"[ba][bb]concat=n=2:v=0:a=1[aout]",
           "-map", "[vout]", "-map", "[aout]",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-c:a", "aac", "-b:a", "128k", "-pix_fmt", "yuv420p",
           "-t", str(bridge_len), str(out_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    ok = proc.returncode == 0
    if not ok:
        log(f"  [WARN] Bridge mux failed: {proc.stderr[-300:]}", 2)
    for q in (fa, fb, seg_a, seg_b, aa, ab):
        try:
            q.unlink()
        except Exception:
            pass
    return ok and out_path.exists()

# --- Video Assembler with Hooks (legacy v1 removed) ----------------

# --- Main Pipeline -------------------------------------------------
def _chapter_pins(chapter_num):
    try:
        data = json.loads((ROOT / "pinned.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    pins = data.get(f"ch{chapter_num:03d}", {})
    if not isinstance(pins, dict) or any(not isinstance(v, dict) for v in pins.values()):
        raise ValueError("Invalid pinned.json; refusing cache cleanup")
    return {int(k): v for k, v in pins.items()}


def _pinned_still(chapter_num, scene_num, pin):
    images = Path(CONFIG["images_dir"])
    requested = pin.get("still", "")
    if requested:
        path = Path(requested)
        if not path.is_absolute():
            path = images / path
        if not path.is_file():
            raise ValueError(f"Pinned still missing for scene {scene_num}: {path}")
        return path
    candidates = list(images.glob(f"ch{chapter_num:03d}_s{scene_num:02d}_*.png"))
    candidates += list(images.glob(f"ch{chapter_num:03d}_wc{scene_num:02d}_*.png"))
    if not candidates:
        raise ValueError(f"Pinned scene {scene_num} has no still; unpin before rendering")
    return Path(_newest(candidates))


def _artifact_scene(path, chapter_num):
    match = re.match(rf"ch{chapter_num:03d}_(?:s|wc|h3|ltx|wan|echofail|echo)(\d+)(?=[bc_.]|$)", path.name)
    if match:
        return int(match[1])
    match = re.match(r"(scene|norm|v2norm|mixed)_(\d+)(?=[_.]|$)", path.name)
    if match:
        return int(match[2]) + (match[1] in ("norm", "v2norm"))
    return None


def clean_chapter(chapter_num, pins=None, scene_num=None, keep_valid=False, scenes_cache=None):
    pins = _chapter_pins(chapter_num) if pins is None else pins
    # A pin whose still is already gone protects nothing, so it must not
    # abort the purge — a stale pinned.json entry used to kill the render
    # before any work. The still surfaces as a hard error later at 4604.
    protected = set()
    for n, pin in pins.items():
        try:
            protected.add(_pinned_still(chapter_num, n, pin).resolve())
        except (ValueError, OSError) as e:
            log(f"  [WARN] pin for ch{chapter_num:03d} scene {n} unresolvable ({e}) — purging anyway")
    scenes_cache = scenes_cache or []
    doomed = list(Path(CONFIG["images_dir"]).glob(f"ch{chapter_num:03d}_*"))
    doomed += list((ROOT / "voice").glob(f"ch{chapter_num:03d}_*"))
    doomed += list((ROOT / "_temp").glob(f"ch{chapter_num:03d}_*.mp4"))
    doomed += list((ROOT / "_temp").glob(f"ch{chapter_num:03d}_*.ass"))
    n = 0
    for path in doomed:
        number = _artifact_scene(path, chapter_num)
        if number in pins or path.resolve() in protected:
            continue
        if scene_num is not None and number != scene_num:
            continue
        # ponytail: keep work that is still valid.
        #   .png -> content-addressed sidecar must validate. A still with no
        #            parseable sidecar is still purged.
        #   .mp4 -> H3 raw clip cache. There is no sidecar for these, and the
        #            clip phase re-probes fps itself (regenerating sub-20fps
        #            pre-enhance clips), so mere existence is enough to justify
        #            keeping ~3h of GPU work that a late-phase failure would
        #            otherwise throw away.
        if keep_valid:
            ext = path.suffix.lower()
            if ext == ".mp4":
                # A clip killed mid-write is a few KB of moov-less mp4. It
                # must not survive a purge, because the fps guard cannot catch
                # it either: ffprobe fails (rc != 0), which the guard reads as
                # "not stale", so it would be copied straight into the 24fps
                # timeline.
                try:
                    if path.stat().st_size > 1024:
                        continue
                except OSError:
                    pass
            if ext == ".png":
                sc = None
                for s in scenes_cache:
                    if s.get("scene_number") == number:
                        sc = s
                        break
                if sc is not None and _still_cache_valid(path, sc):
                    continue
        if path.is_file():
            path.unlink()
            n += 1
    log(f"Purged {n} cached files for ch{chapter_num:03d}")


def _invalidate_scene(chapter_num, scene_num, scenes, pins):
    if scene_num not in {s["scene_number"] for s in scenes}:
        raise ValueError(f"Scene {scene_num} does not exist")
    if scene_num in pins:
        raise ValueError(f"Scene {scene_num} is pinned; unpin it before redo")
    clean_chapter(chapter_num, pins=pins, scene_num=scene_num)


@contextmanager
def _render_ownership():
    if not _RENDER_LOCK.acquire(blocking=False):
        raise RuntimeError("Another render is already running")
    f = None
    locked = False
    owned = False
    try:
        f = open(ROOT / "render.lock", "a+b")
        if os.name == "nt":
            import msvcrt
            f.seek(64)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked = True
        f.seek(0)
        f.truncate()
        f.write(str(os.getpid()).encode("ascii"))
        f.flush()
        owned = True
        yield
    finally:
        try:
            if f is not None:
                try:
                    if owned:
                        f.seek(0)
                        f.truncate()
                        f.flush()
                finally:
                    try:
                        if locked:
                            if os.name == "nt":
                                f.seek(64)
                                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                            else:
                                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                    finally:
                        f.close()
        finally:
            _RENDER_LOCK.release()


def _run_lock_held():
    try:
        with _render_ownership():
            return False
    except (OSError, ValueError, RuntimeError):
        return True


def produce_episode(chapter_num, preserve=False, redo_scene_num=None, *,
                    prepare_services=False, reset_stop=False, requested_at=None,
                    hook_enabled=None):
    global _PROGRESS_OWNER
    requested_at = time.time() if requested_at is None else float(requested_at)
    if not math.isfinite(requested_at) or requested_at > time.time():
        raise ValueError("requested_at must be a finite past Unix timestamp")
    with _render_ownership():
        _PROGRESS_OWNER = (os.getpid(), threading.get_ident())
        _RUN_T0["t"] = time.time()
        _PHASE_T0.clear()
        _LAST_ASSEMBLY.clear()
        old_hook = CONFIG.get("hook_enabled", False)
        try:
            if hook_enabled is not None:
                CONFIG["hook_enabled"] = bool(hook_enabled)
            if reset_stop:
                try:
                    if STOP_FILE.stat().st_mtime < requested_at:
                        STOP_FILE.unlink()
                except FileNotFoundError:
                    pass
            if should_stop():
                set_progress("stopped", detail="Stop requested before start")
                return None
            _write_pid()
            _keep_awake_on()
            (ROOT / "render_chapter").write_text(str(chapter_num))
            require_phase("ops", [("services up", ensure_services(auto_start=prepare_services)[0])])
            if should_stop():
                return None
            result = _produce_inner(chapter_num, preserve=preserve, redo_scene_num=redo_scene_num)
            if result is None:
                set_progress("stopped" if should_stop() else "error", detail="Render ended without output")
            return result
        except Exception:
            set_progress("error", detail="Render failed; see task error or render_crash.log")
            raise
        finally:
            try:
                if should_stop():
                    set_progress("stopped", detail="Stopped by user")
                _keep_awake_off()
                _clear_pid()
            finally:
                CONFIG["hook_enabled"] = old_hook
                _PROGRESS_OWNER = None
                _RUN_T0["t"] = 0.0
                _PHASE_T0.clear()


def gate_script_review(scenes, chapter_num):
    """Automatic script-review gate: block on structural errors, warn-only on
    viral/retention notes (taste never fails a render). Returns review score."""
    from pipeline.script_reviewer import review_script as _review_script
    rev = _review_script(scenes, chapter_num)
    for iss in rev.issues:
        if iss.field in ("hook", "retention", "pacing", "readability", "language"):
            log(f"  [VIRAL] s{iss.scene}: {iss.message}", 1)
    if not rev.valid:
        errs = "; ".join(i.message for i in rev.issues if i.severity == "error")
        raise RuntimeError(f"script review failed: {errs}")
    # ponytail: the one structural failure warnings can't express — a
    # list-shaped script with zero voice lines would render a silent film.
    if isinstance(scenes, list) and scenes and not any(
            (s.get("narration") or s.get("dialogue")) if isinstance(s, dict) else False
            for s in scenes):
        raise RuntimeError("script review failed: no scene has narration or dialogue")
    log(f"  Script review: score {rev.score}/100 ({len(rev.issues)} notes)", 1)
    return rev.score


def _produce_inner(chapter_num, preserve=False, redo_scene_num=None):
    try:
        LIVE_PROGRESS.unlink()
    except Exception:
        pass
    set_progress("starting", 0, 1, f"Chapter {chapter_num}")
    log(f"\n{'=' * 50}")
    log(f"  PRODUCING CHAPTER {chapter_num}")
    log(f"{'=' * 50}")
    log(f"  Studio rules {RULES_VERSION} loaded ({len(RULES)} areas)")

    chapters_dir = Path(CONFIG["chapters_dir"])
    chapter_path = None
    for cand in sorted(chapters_dir.glob("*.txt"), key=lambda x: x.name):
        m = re.search(r"(\d+)", cand.stem)
        if m and int(m.group(1)) == chapter_num:
            chapter_path = cand
            break
    if chapter_path is None:
        log(f"Chapter {chapter_num} not found in {chapters_dir}")
        return None
    log(f"Source: {chapter_path.name}")

    # Phase 0: Preflight (failure catalog) + purge stale artifacts
    note_phase("0")
    log("\nPhase 0: Preflight + purge...")
    if should_stop():
        return None
    if not preflight(chapter_num):
        log("Preflight failed, aborting before GPU spend.")
        return None

    # Phase 1: Script Generation (LLM server owns VRAM here)
    note_phase("1")
    set_progress("script", 0, 1, "Breaking chapter into scenes")
    log("\nPhase 1: Generating script...")
    if not ensure_llm():
        log("LLM server required for new scripts. Aborting.")
        return None
    dp = None  # director's package (Phase 1.5)
    scenes_file = Path(CONFIG["scenes_dir"]) / f"ch{chapter_num:03d}.json"
    if scenes_file.exists():
        scenes = _load_cached_scenes(scenes_file)
        # ponytail: codex binds CACHED scripts too — shot diversity applies
        # to file-loaded scripts, not just fresh gens (25x-static ch001
        # shipped because the cache path skipped it). Deterministic rotation.
        scenes = _enforce_shot_diversity(scenes)
        log(f"  Using existing {len(scenes)} scenes", 1)
    else:
        with open(chapter_path, "r", encoding="utf-8") as f:
            chapter_text = f.read().strip()
        scenes = break_into_scenes(chapter_text, chapter_num)
        log(f"  Generated {len(scenes)} scenes", 1)

    # Phase 1.5: Director's package (creative bridge between novel and scenes)
    if _PIPELINE_UPGRADE:
        note_phase("1.5")
        log("\nPhase 1.5: Director's package...")
        dp = load_director_package(Path(CONFIG["scenes_dir"]), chapter_num)
        if dp and dp.get("version") != "placeholder":
            log(f"  Using existing director's package (version {dp.get('version', '?')})", 1)
        else:
            try:
                chapter_text_for_dp = ""
                if chapter_path:
                    with open(chapter_path, "r", encoding="utf-8") as f:
                        chapter_text_for_dp = f.read().strip()
                dp, dp_errors = _gen_dp(chapter_text_for_dp, chapter_num, scenes,
                                        llm_chat_fn=llm_chat, char_bible=CHAR_BIBLE)
                if dp_errors:
                    log(f"  [WARN] Director package validation issues: {dp_errors}", 1)
                if dp:
                    save_director_package(dp, Path(CONFIG["scenes_dir"]), chapter_num, force=True)
                    log(f"  Director's package generated", 1)
                else:
                    log(f"  [WARN] Director package generation failed, continuing without", 1)
            except Exception as e:
                log(f"  [WARN] Director package skipped: {e}", 1)

    # Phase 1b: Character sheets — new cast gets a 6-view model sheet
    # now (all angles captured once); stills reuse it all episode.
    # P2: shot-plan + canon snapshot before any GPU spend.
    scenes = shot_plan_pass(scenes)
    write_canon_snapshot(chapter_num, scenes)
    llm_narrative_check(scenes)
    if should_stop():
        log("Stopped by user.")
        return None
    _cast = sorted({c for s in scenes for c in s.get("characters", [])})
    _tgt = scene_target_count(len(open(chapter_path, encoding="utf-8").read())) if chapter_path else len(scenes)
    _bad = _validate_scenes(scenes, _tgt)
    # ponytail: codex binds the script — diversity is enforced on BOTH fresh
    # and cached loads above, so this gate measures rather than hopes.
    _moves = [str(s.get("camera_move", "")) for s in scenes]
    _top = max([_moves.count(m) for m in set(_moves)] or [0])
    require_phase("script", [
        ("script valid", _bad is None),
        (f"shots diversified (top move {_top}/{len(scenes)})",
         len(scenes) < 3 or _top / max(1, len(scenes)) <= 0.4),
    ])
    # ponytail: automatic review gate — structural errors fail loud before
    # any GPU spend; viral score only ever warns (see gate_script_review).
    try:
        gate_script_review(scenes, chapter_num)
    except RuntimeError:
        raise
    except Exception as e:
        log(f"  [WARN] script review skipped ({e})", 1)
    if redo_scene_num is not None:
        _invalidate_scene(chapter_num, redo_scene_num, scenes,
                          _chapter_pins(chapter_num))
        log(f"Redo scene {redo_scene_num}: invalidated its cache", 1)
    elif not preserve:
        # ponytail: a full purge made every retry re-run the whole render.
        # clean_chapter() deleted all cached stills BEFORE checking them, so a
        # chapter that failed at the clips phase (2h in) lost 90 minutes of
        # finished image work and had to regenerate it. Stills are content-
        # addressed with a sidecar fingerprint; drop only the ones that no
        # longer validate, and keep the rest. `preserve=True` still forces a
        # clean run.
        clean_chapter(chapter_num, keep_valid=True, scenes_cache=scenes)
    # P0: sheets use Comfy — the LLM server must be stopped BEFORE any Comfy work
    # (16GB ceiling: Qwen14B 9GB + Qwen-Image-2.1 GGUF can never co-reside).
    unload_llm()
    ensure_character_sheets(_cast)
    require_phase("sheets", [(f"sheet: {c}", qa_sheet_file(ROOT / "characters" / "sheets" /
                             f"{c.lower().replace(' ', '_')}_sheet.png")) for c in _cast])
    rules_adherence(scenes)

    # Phase 2: Reference images (ComfyUI owns VRAM now)
    note_phase("2")
    log("\nPhase 2: Generating reference images...")
    unload_llm()
    if not ensure_comfyui():
        log("ComfyUI required for images. Aborting.")
        return None
    require_phase("images", [("comfyui up", True)])
    ensure_vlm()
    note_visual_review()
    images_dir = Path(CONFIG["images_dir"])
    images_dir.mkdir(exist_ok=True)
    # ponytail: fixed-size + None placeholders — append-only lists shifted
    # every later scene when one still failed. Index == position, always.
    scene_images = [None] * len(scenes)

    pins = _chapter_pins(chapter_num)
    for si, scene in enumerate(scenes):
        # m5: positional index (was scenes.index(scene) — O(n^2), wrong on dupes).
        scene_num = scene.get("scene_number", si + 1)
        if scene_num in pins:
            try:
                pinned = _pinned_still(chapter_num, scene_num, pins[scene_num])
                scene_images[si] = pinned
                log(f"  Scene {scene_num}: pinned still {pinned.name}", 2)
                continue
            except Exception as e:
                raise RuntimeError(f"Pinned scene {scene_num} unavailable: {e}")
        if should_stop():
            log("Stopped by user."); _clear_pid(); return None
        set_progress("images", si, len(scenes), f"Scene {scene_num}")
        gpu_heat_guard()
        # A-images only (exclude beat-2 "b" and companion "c" images)
        existing = [p for p in images_dir.glob(f"ch{chapter_num:03d}_s{scene_num:02d}_*.png")
                    if f"s{scene_num:02d}b_" not in p.name and f"s{scene_num:02d}c_" not in p.name]
        if not existing:
            existing = list(images_dir.glob(f"ch{chapter_num:03d}_wc{scene_num:02d}_*.png"))
        if existing and all(_still_cache_valid(p, scene) for p in existing):
            # ponytail: a single cached still needs no selector. Asking a VLM to
            # choose between one option cost ~3 min per scene on every resume —
            # 75 min to re-pick index 0 of 1 — and could not change the answer:
            # its own failure path returns this same file. Real selection still
            # runs whenever regeneration left 2+ candidates to choose between.
            if len(existing) == 1:
                scene_images[si] = existing[0]
                log(f"  Scene {scene_num}: reference picked (1/1, single cached "
                    f"still, no re-grade)", 2)
            # C1 — the selectors were wired to the TEXT model
            # (CONFIG["llm_model"]) while the LLM server is stopped for VRAM, so
            # they could raise or hang 120s per still. Only run when a real
            # VL model is present; otherwise keep the newest A-still.
            elif vlm_available():
                try:
                    sel = _reference_selector()
                    scene_desc = scene.get("image_prompt", "") or scene.get("narration", "")
                    ref_texts = [f"Scene {scene_num} reference {i}" for i in range(len(existing))]
                    idx, _ = sel.select(
                        frame_description=scene_desc,
                        ref_image_paths=[str(p) for p in existing],
                        ref_texts=ref_texts,
                        candidate_paths=[str(p) for p in existing],
                        candidate_texts=ref_texts,
                    )
                    scene_images[si] = existing[idx]
                    log(f"  Scene {scene_num}: reference picked ({idx+1}/{len(existing)})", 2)
                except Exception as e:
                    log(f"  [WARN] reference select unavailable ({str(e)[:80]}), "
                        f"using newest still", 2)
                    scene_images[si] = _newest(existing)
            else:
                scene_images[si] = _newest(existing)
            # Record provenance for whichever candidate was chosen, in every
            # branch. Doing it only in the 1-candidate path left the VLM-
            # selected still unrecorded, so the next resume took the 2+
            # branch again and paid the selector a second time.
            if scene_images[si] is not None:
                _still_cache_valid(scene_images[si], scene, adopt=True)
            # M1: cached stills skip the reframe retry (no GPU spend on hits),
            # but still get a warn-only face flag for QA visibility.
            if scene.get("characters"):
                _cok, _cwhy = face_visibility_check(scene_images[si], scene_num)
                if not _cok:
                    scene["_face_flag"] = f"cached: {_cwhy}"
                    log(f"  Scene {scene_num}: cached still head-flagged ({_cwhy}) — kept, flagged", 2)
        else:
            log(f"  Scene {scene_num}: generating reference...", 2)
            img = generate_image(scene, scene_num, chapter_num)
            # One retry on a different seed. A single ComfyUI hiccup used to
            # leave scene_images[si] = None, which then failed the
            # "stills complete on disk" gate and threw away every other
            # scene's GPU work. Same pattern as the H3 clip and TTS retries.
            if not img:
                log(f"  Scene {scene_num}: still failed, retrying once with a new seed", 2)
                gpu_heat_guard()
                img = generate_image(scene, scene_num, chapter_num, seed_offset=4001)
            if img:
                src = find_comfy_file(img)
                if src is not None:
                    dst = images_dir / img
                    shutil.copy2(src, dst)
                    try:
                        dst.with_suffix(".cache.json").write_text(
                            json.dumps(_visual_fingerprint(scene, still_path=dst)), encoding="utf-8")
                    except OSError:
                        pass
                    # Best-image selector: validate consistency
                    # against the scene description via vision LLM
                    # (C1: only when a real VL model is present — the
                    # text model + stopped LLM server made this dead weight)
                    if vlm_available():
                        try:
                            bis = _best_image_selector()
                            best_idx, _, _ = bis.select(
                                ref_image_path=str(dst),
                                ref_text=scene.get("image_prompt", ""),
                                frame_description=scene.get("narration", ""),
                                candidate_paths=[str(dst)],
                                candidate_texts=[scene.get("image_prompt", "")],
                            )
                            # best_idx == 0 means our single candidate won
                            log(f"  Scene {scene_num}: best-image check ok ({best_idx})", 2)
                        except Exception:
                            pass
                    # Head-inside-frame gate: one reframed retry when the VLM
                    # flags a cut/missing head (cast scenes only, A-stills only).
                    # C2/C3/M3: best-available always wins — a flagged still beats
                    # a gap, and the original is deleted ONLY after the reframe
                    # lands. Whole retry is guarded; errors keep the original.
                    # M6: episode-wide reframe budget (default 4), then warn-only.
                    _fok, _why = (face_visibility_check(dst, scene_num)
                                  if scene.get("characters") else (True, "no-cast"))
                    _framed_dst = dst
                    try:
                        _roff = int(CONFIG.get("face_check_retry_offset", 50000))
                    except Exception:
                        _roff = 50000
                    _budget = int(CONFIG.get("face_check_max_reframes", 4))
                    _used = sum(1 for s in scenes if s.get("_reframed"))
                    if not _fok and _used < _budget:
                        log(f"  Scene {scene_num}: headless still ({_why}), reframing once...", 2)
                        try:
                            img2 = generate_image(
                                scene, scene_num, chapter_num,
                                focus_text="head fully inside frame, face clearly visible, generous headroom",
                                seed_offset=_roff)
                            src2 = find_comfy_file(img2) if img2 else None
                            if src2 is not None:
                                _cand = images_dir / img2
                                shutil.copy2(src2, _cand)
                                try:
                                    _cand.with_suffix(".cache.json").write_text(
                                        json.dumps(_visual_fingerprint(scene, still_path=_cand)), encoding="utf-8")
                                except OSError:
                                    pass
                                _fok2, _why2 = face_visibility_check(_cand, scene_num)
                                _framed_dst = _cand
                                for _old in (dst, dst.with_suffix(".cache.json")):
                                    try:
                                        _old.unlink()
                                    except Exception:
                                        pass
                                scene["_reframed"] = True
                                log(f"  Scene {scene_num}: reframe "
                                    f"{'ok' if _fok2 else f'still headless ({_why2}), kept (best-available)'}", 2)
                            else:
                                log(f"  Scene {scene_num}: reframe produced nothing, keeping original", 2)
                        except Exception as e:
                            log(f"  Scene {scene_num}: reframe error ({str(e)[:100]}), keeping original", 2)
                    elif not _fok:
                        scene["_face_flag"] = _why
                        log(f"  Scene {scene_num}: headless still ({_why}), budget spent — kept + flagged", 2)
                    scene_images[si] = _framed_dst
                    if _framed_dst is not None:
                        log(f"  Scene {scene_num}: done", 2)

        # Second beat image for multi-sentence narration (mid-scene change)
        beats = narration_beats(scene.get("narration") or scene.get("dialogue") or "")
        scene["_beats"] = beats
        if len(beats) >= 2:
            existing_b = list(images_dir.glob(f"ch{chapter_num:03d}_s{scene_num:02d}b_*.png"))
            if existing_b:
                scene["_img_b"] = _newest(existing_b)
            else:
                log(f"  Scene {scene_num}: generating beat-2 image...", 2)
                focus = " ".join(beats[1].split()[:14])
                img_b = generate_image(scene, scene_num, chapter_num,
                                       focus_text=focus, suffix="b", seed_offset=500)
                if img_b:
                    src_b = find_comfy_file(img_b)
                    if src_b is not None:
                        dst_b = images_dir / img_b
                        shutil.copy2(src_b, dst_b)
                        scene["_img_b"] = str(dst_b)
                        log(f"  Scene {scene_num}: beat-2 done", 2)

        # Companion close-up for lip-sync (cast + lip-sync shots only).
        # Fullbody stills starve EchoMimic of face pixels; the "c" still feeds it.
        if (scene.get("characters")
                and _shot_norm(scene) in {_shot_norm({"shot_size": s})
                                          for s in CONFIG.get("echo_shots", ["close-up", "medium"])}
                and not list(images_dir.glob(f"ch{chapter_num:03d}_s{scene_num:02d}c_*.png"))):
            log(f"  Scene {scene_num}: companion close-up...", 2)
            csc = dict(scene)
            csc["shot_size"] = "close-up"
            csc["image_prompt"] = (scene.get("image_prompt", "")
                                   + ", close-up face portrait, face clearly visible")
            cimg = generate_image(csc, scene_num, chapter_num,
                                  suffix="c", seed_offset=700, framing=True)
            if cimg:
                csrc = find_comfy_file(cimg)
                if csrc is not None:
                    shutil.copy2(csrc, images_dir / cimg)
                    log(f"  Scene {scene_num}: companion done", 2)

    if not any(scene_images):
        log("No reference images generated")
        return None
    # ponytail: codex binds images — every scene must hold an A-still FILE,
    # not just a non-None slot (a deleted cache between phases once left a
    # slot pointing at nothing).
    require_phase("images", [
        ("stills complete on disk",
         all(x is not None and Path(x).exists() for x in scene_images)
         and len(scene_images) == len(scenes)),
    ])

    # A file that EXISTS is not a file with PICTURE in it. A real ch900 render
    # produced 3 near-black stills (mean luma 0.09/0.36/2.70) that sailed past
    # the check above, and H3 animated scene 1 out of a pure black frame into a
    # hallucinated face. Fail closed: regen the black ones on a fresh seed.
    _black = find_black_stills(scene_images)
    if _black:
        _bad = ", ".join(f"s{n}={l:.2f}" for n, l in _black)
        log(f"  [FAIL] black still(s): {_bad} — regenerating on a new seed", 1)
        for n, _l in _black:
            si = n - 1
            if not (0 <= si < len(scene_images)):
                continue
            # seed_offset, not force: the point is a different seed, which is
            # what the arg exists for. A black frame is usually one bad roll.
            try:
                _fresh = generate_image(scenes[si], n, chapter_num,
                                        seed_offset=1000 + si)
            except Exception as e:
                log(f"  [WARN] black-still regen failed for scene {n} ({e})", 1)
                continue
            if _fresh:
                scene_images[si] = _fresh
        _still_black = find_black_stills(scene_images)
        require_phase("images", [
            ("stills not black",
             not _still_black or
             f"still black after retry: "
             f"{', '.join(f's{n}' for n, _ in _still_black)} — "
             f"delete them or fix the model"),
        ])

    # Perceptual duplicate gate. sha256 fingerprints cannot detect the case
    # that actually bites: two different prompts collapsing to the SAME
    # picture (the "25x static" incident). Prompt-level shot diversity
    # heuristics cannot see it either, because the prompts really do differ.
    _dupes = find_duplicate_stills(scene_images)
    # ponytail: re-roll before gating, exactly like the black-still retry above.
    # The collapse is a SEED basin, not the prompt and not the tag soup. On
    # ch001, scenes 7/8/9/10/12 drew consecutive seeds (3007..3012) and all five
    # landed on the same character-card portrait at pHash distance 0-2, while
    # the IDENTICAL prompt at seed 10007 came back correct, on-model and
    # varied (distance 27). So a fresh seed is the whole fix — blocking a
    # two-hour render on a seed roll is not.
    if _dupes:
        _hit = sorted({n for a, b, _ in _dupes for n in (a, b)})
        log(f"  [FIX] {len(_hit)} still(s) in a collapse basin {_hit} — "
            f"re-rolling on fresh seeds", 1)
        _reroll = int(CONFIG.get("face_check_retry_offset", 50000))
        for n in _hit:
            si = n - 1
            if not (0 <= si < len(scene_images)):
                continue
            try:
                _fresh = generate_image(scenes[si], n, chapter_num,
                                        seed_offset=_reroll + si)
            except Exception as e:
                log(f"  [WARN] dupe re-roll failed for scene {n} ({e})", 1)
                continue
            if _fresh:
                scene_images[si] = _fresh
        _dupes = find_duplicate_stills(scene_images)
    _LAST_ASSEMBLY["duplicate_stills"] = [
        {"scene_a": a, "scene_b": b, "distance": d} for a, b, d in _dupes]
    if _dupes:
        _worst = max(d for _, _, d in _dupes)
        _msg = (f"{len(_dupes)} near-identical still pair(s) in this episode "
                f"(closest distance {_worst} of 64) — the model is "
                f"collapsing: {_dupes[:5]}")
        if len(_dupes) > max(2, len(scenes) // 4):
            log(f"  [BLOCKER] {_msg}", 1)
            raise RuntimeError(_msg)
        log(f"  [WARN] {_msg}", 1)

    # Phase 3: Clips (real video for motion + majority fill, cinematic rest)
    note_phase("3")
    stop_vlm()
    require_phase("clips", [("stills complete", all(x is not None for x in scene_images))])
    # ponytail: release the stills' models BEFORE loading H3. On a 25-scene
    # chapter the image phase keeps Qwen-Image + the 32B text encoder resident
    # for ~90 min; ComfyUI then OOM-crashed the moment H3 loaded and every
    # remaining scene fell back to a still-pan. Cost is ~10s to reload a still
    # model; the alternative is losing the whole clip phase.
    free_comfyui_vram()
    # ponytail: /free left 4761 MiB resident across 3 attempts, because it
    # only flags the prompt queue and a custom node still holds models. Order
    # matters: evict TTS FIRST (that is 3GB we control), then measure, then
    # escalate to a real restart only if the residue would actually starve H3.
    # A restart costs ~40s and is the only release that is guaranteed.
    try:
        _tts_before_clips = check_tts_server()
        if _tts_before_clips:
            log("  [MEM] evicting TTS server for the clip phase (~3GB)", 1)
            _stop_tts_server()
    except Exception as _e:
        log(f"  [MEM] TTS evict skipped: {str(_e)[:60]}", 2)
    # H3 peaks at ~13.1GB of 16.3GB. If what is still resident would leave
    # less headroom than that, /free is not good enough and the clip phase
    # dies in comfy-aimdo. Restart instead: ~40s against losing the phase.
    _resident = _comfy_vram_mib()
    if _resident is None:
        _resident = _gpu_used_mib()
    if _resident is not None and _resident > _H3_HEADROOM_MIN_MIB:
        log(f"  [MEM] {_resident} MiB still held by ComfyUI - restarting for a "
            f"clean allocator", 1)
        # Fail loudly. The measurement says H3 will not fit, and proceeding
        # walks straight into comfy-aimdo, which aborts the process and
        # downgrades every remaining scene. That is the 14/25 still-pan run.
        if not restart_comfyui(why="clip phase VRAM"):
            raise RuntimeError(
                f"clip phase cannot fit H3: {_resident} MiB held by ComfyUI "
                f"after TTS evict and a failed ComfyUI restart "
                f"(need <= {_H3_HEADROOM_MIN_MIB} MiB)")
    log("\nPhase 3: Generating clips...")
    temp = ROOT / "_temp"
    temp.mkdir(exist_ok=True)
    scene_clips = [None] * len(scenes)
    video_count = 0
    filler_count = 0
    parallax_count = 0

    # ponytail: H3 Ref2VA only (2026-09-25). Wide/
    # establishing + is_motion_scene get real video (face-locked 0.5,
    # subtle motion on character shots); rest stay sharp stills
    # (5c talking heads + parallax cover them).
    # type=action excluded: the model labels all 25 scenes action.
    #
    # Shard-routing by shot type (identity-critical vs motion-heavy) is the
    # published best practice. It lived in pipeline/motion_detect.py, which
    # was unreachable dead code and is deleted (2026-09-29). With one engine
    # (h3) and one fallback (cinematic still-pan) every branch returned the
    # same answer, so wiring it would add indirection with no behaviour
    # change. YAGNI until a second model exists; revisit when one is added
    # rather than speculating now.
    _wide_idx = {i for i, s in enumerate(scenes)
                 if _shot_norm(s) in ("wide", "extreme-wide")
                 or s.get("type") in ("establishing",)}
    motion_idx = _wide_idx | {i for i, s in enumerate(scenes)
                              if is_motion_scene(s)}
    log(f"  Motion scenes: {sorted(n + 1 for n in motion_idx)}", 1)

    # ponytail: continuity relay. H3's ReferenceToVideo node takes up to 9
    # reference images addressed positionally (<Picture 1>, <Picture 2>, ...)
    # and the shipped graph filled exactly ONE slot — so identity was locked
    # per-clip against a still, with nothing carrying across a cut. Track the
    # last rendered clip of the PREVIOUS scene and feed its final frame in as
    # <Picture 2>, so the encoder continues from what was actually on screen.
    # Disabled by config: an extra reference costs encoder time and the
    # benefit is visual, so it stays a deliberate switch, not a silent change.
    _relay_on = bool(CONFIG.get("h3_continuity_relay", True))
    _relay_dir = temp / "relay"
    _prev_relay = None
    _tier_used = set()
    relay_count = 0
    # Clip-vs-still fidelity receipt. grade_clip() only compares a clip's own
    # first and last frames, which cannot see a subject swap; these record how
    # far each clip drifted from the still it was made from.
    _drift_log = {}
    _clip_vlm_flags = []
    _clip_checks = []
    # Frames for the deferred vision check. Kept on disk (not in _temp) so a
    # crash does not lose them, and cleaned up after Phase 8.
    _clip_check_dir = temp / "clipcheck"
    _clip_check_dir.mkdir(parents=True, exist_ok=True)
    # Colour continuity. The reference is the episode MEDIAN look, built as
    # clips are graded. Measured on the 19 real H3 clips of ch001: luma
    # ranged 18.3..114.4 (spread 96/255) and r-b ranged -40..+70. Every clip
    # was the same mood, so mood cannot be the grouping key — and some of
    # that spread is deliberate (a fire scene SHOULD be brighter than a dark
    # alley), which is why the correction is capped rather than absolute.
    _ref_stats = []
    _grade_on = bool(CONFIG.get("clip_colour_grade", False))
    grade_applied = 0
    grade_rejected = 0

    def _relay_for(index):
        """Staged last frame of the previous scene's clip, or None."""
        if not _relay_on or index <= 0:
            return None
        return _prev_relay

    def _remember(clip):
        nonlocal _prev_relay
        if not _relay_on or not clip or not Path(clip).exists():
            return
        _prev_relay = _extract_last_frame(
            clip, _relay_dir / f"prev{Path(clip).stem}.png")
    for i, scene in enumerate(scenes):
        scene_num = scene.get("scene_number", i + 1)
        if should_stop():
            log("Stopped by user."); _clear_pid(); return None
        set_progress("clips", i, len(scenes), f"Scene {scene_num}")
        gpu_heat_guard()
        if should_stop():
            return None
        clip_path = temp / f"scene_{scene_num:02d}.mp4"

        # ponytail: faceless wide/establishing shots unlock full motion
        # (nothing to morph); character shots keep the face lockdown.
        if (_shot_norm(scene) in ("wide", "extreme-wide")
                and not scene.get("characters")
                and "lock_face" not in scene):
            scene["lock_face"] = False
            log(f"  Scene {scene_num}: wide establishing, face-lock off", 2)

        # ponytail: H3 only (2026-09-25). Reuse prior H3-tagged caches.
        _eng = "h3"
        existing_video = list(images_dir.glob(f"ch{chapter_num:03d}_{_eng}{scene_num:02d}.mp4"))
        if existing_video:
            _ev = _newest(existing_video)
            # ponytail: stale raw clips (pre-enhance era, e.g. 12fps LTX)
            # poison the 24fps timeline with judder. Heal once: drop the raw
            # and regenerate through the enhance path instead of reusing.
            _ev_raw = False
            try:
                _pr = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0",
                     "-show_entries", "stream=avg_frame_rate",
                     "-of", "csv=p=0", str(_ev)],
                    capture_output=True, text=True, timeout=30)
                # ponytail: only a SUCCESSFUL probe reading <20fps condemns
                # the cache. "0/0"/empty (transient blip) must keep it —
                # the old test deleted good cache on unparseable output.
                _num, _, _den = (_pr.stdout.strip().partition("/"))
                _ev_raw = (_pr.returncode == 0 and float(_num or 0) > 0
                           and float(_num) / max(1.0, float(_den or 1)) < 20)
            except Exception:
                _ev_raw = False
            if _ev_raw:
                log(f"  Scene {scene_num}: stale raw clip ({_ev.name}), regenerating...", 2)
                try:
                    _ev.unlink()
                except Exception:
                    pass
            else:
                shutil.copy2(_ev, clip_path)
                scene_clips[i] = clip_path
                # ponytail: a reused clip is still a generated clip. It `continue`d
                # before video_count was touched, so a resumed render reported
                # "0 video clips" next to 14 clips sitting on disk.
                video_count += 1
                _remember(clip_path)
                log(f"  Scene {scene_num}: video exists", 2)
                continue

        # Motion-gated: H3 for motion set, cinematic otherwise.
        # ponytail: over budget = single-pass H3 (no chain), not cinematic —
        # keeps motion at decent speed instead of killing it.
        if i not in motion_idx:
            img_b = scene.get("_img_b")
            if scene_images[i] is not None:
                if img_b and Path(img_b).exists():
                    log(f"  Scene {scene_num}: cinematic dual shot...", 2)
                    ok = create_dual_shot_clip(scene_images[i], img_b, clip_path, duration=6.0)
                else:
                    log(f"  Scene {scene_num}: cinematic shot...", 2)
                    # ponytail: parallax first (face-anchored drift = video,
                    # not just zoom); falls back to move-aware zoompan internally.
                    ok = create_parallax_clip(scene_images[i], clip_path, duration=6.0, scene=scene)
                if ok:
                    scene_clips[i] = clip_path
                    # A parallax clip moves its foreground against a zooming
                    # background, so it is NOT a degraded still-pan. Counting it
                    # as one blocked the render at 11/25 for clips that all had
                    # real motion in them.
                    if ok == "parallax":
                        parallax_count += 1
                    else:
                        filler_count += 1
                    _remember(clip_path)
                    log(f"  Scene {scene_num}: done ({ok})", 2)
                    continue
        else:
            log(f"  Scene {scene_num}: generating video...", 2)
            if scene_images[i] is not None:
                staged = stage_comfy_input(scene_images[i])
                relay = _relay_for(i)
                if relay:
                    relay_count += 1
                    log(f"  Scene {scene_num}: continuity relay from scene "
                        f"{i} (last frame as <Picture 2>)", 2)
                # ponytail: H3 Ref2VA single pass (4-15s native, no chaining).
                # Grade BEFORE caching — bad motion retries, not assembly.
                h3_src = None
                try:
                    for attempt in (0, 1):
                        h3_name = generate_h3_clip(staged, scene, chapter_num,
                                                  seed_offset=attempt * 977,
                                                  relay_frame=relay)
                        cand = find_comfy_file(h3_name) if h3_name else None
                        if cand is None:
                            continue
                        # ponytail: grade sampled frames of the mp4 (1fps).
                        _hg = temp / f"h3grade_{scene_num:02d}"
                        # Wipe first: ffmpeg's g%02d.png only overwrites from
                        # index 0, so an attempt killed mid-write leaves a
                        # longer tail behind and the next attempt grades
                        # frames from two different takes.
                        shutil.rmtree(_hg, ignore_errors=True)
                        _hg.mkdir(parents=True, exist_ok=True)
                        try:
                            subprocess.run(
                                [CONFIG["ffmpeg"], "-y", "-i", str(cand),
                                 "-vf", "fps=1", str(_hg / "g%02d.png")],
                                capture_output=True, timeout=120)
                            _hframes = sorted(_hg.glob("g*.png"))
                            if len(_hframes) >= 2:
                                passed, why = grade_clip(_hframes)
                                # Grade against the SOURCE STILL too. Internal
                                # frame-to-frame consistency only proves the
                                # model stayed consistent with its own mistake:
                                # ch900 s1 became a doll-face close-up from a
                                # wide mill and passed every internal check.
                                _still = scene_images[i]
                                if _still and Path(_still).exists():
                                    _drift = still_drift(_hframes[0], _still)
                                    if _drift is not None:
                                        _drift_log.setdefault(scene_num, []).append(_drift)
                                    # QUEUE the vision check, do not run it here.
                                    # It was timing out because it ran mid-render
                                    # with ComfyUI holding the VRAM; two 1024-token
                                    # images on a shared GPU will not finish.
                                    # Phase 8 runs it with the GPU free.
                                    _keep = _clip_check_dir / f"c{scene_num:02d}.png"
                                    try:
                                        shutil.copy2(_hframes[0], _keep)
                                        _clip_checks.append(
                                            {"scene": scene_num, "frame": str(_keep),
                                             "still": str(_still), "drift": _drift})
                                    except Exception as e:
                                        log(f"  Scene {scene_num}: clip-check "
                                            f"frame copy failed ({e})", 2)
                                if not passed:
                                    log(f"  Scene {scene_num}: clip failed grade "
                                        f"({'; '.join(why)}), retry {attempt + 1}/2", 2)
                                    continue
                            h3_src = cand
                            break
                        finally:
                            shutil.rmtree(_hg, ignore_errors=True)
                except (ComfyUIError, Exception) as e:
                    # ponytail: ComfyUI dying is RECOVERABLE, not a reason to
                    # degrade the shot. comfy-aimdo aborts the whole process on
                    # a failed CUDA allocation (cudaErrorMemoryAllocation) rather
                    # than returning an OOM, which surfaces here as connection
                    # refused. The old code logged and fell straight to a
                    # still-pan, so one crashed process silently downgraded
                    # EVERY remaining scene — that is how a 25-scene chapter
                    # lost its whole clip phase. Restart and retry instead.
                    _dead = ("unreachable" in str(e).lower()
                             or "10061" in str(e))
                    if _dead and not _sibling_render_live():
                        log(f"  Scene {scene_num}: ComfyUI is down "
                            f"({str(e)[:80]}) - restarting it", 1)
                        # ponytail: was ensure_comfyui() here, which only
                        # PROBES. Nothing ever launched ComfyUI, so this
                        # branch logged "restarting it" then "would not come
                        # back" and degraded the shot anyway -- one aimdo
                        # abort still killed the rest of the chapter.
                        if restart_comfyui(why=f"scene {scene_num}"):
                            log(f"  Scene {scene_num}: ComfyUI back, "
                                f"retrying clip", 1)
                            try:
                                  # ponytail: call the WRAPPER, not the inner
                                  # worker. _try_h3_clip submits width/height
                                  # verbatim, so passing None here built a
                                  # prompt ComfyUI rejects with 400 -- the
                                  # recovery path failed in silence and fell
                                  # back to the very still-pan it was added to
                                  # prevent. generate_h3_clip resolves the
                                  # quality tier, the dims and the OOM
                                  # fallback, exactly like the first attempt.
                                  h3_src = generate_h3_clip(
                                  staged, scene, chapter_num,
                                  seed_offset=attempt * 977,
                                  relay_frame=relay)
                            except Exception as e2:
                                log(f"  Scene {scene_num}: retry failed "
                                f"({str(e2)[:90]})", 2)
                                h3_src = None
                        else:
                            log(f"  Scene {scene_num}: ComfyUI would not "
                                f"come back", 1)
                            h3_src = None
                    if h3_src is None:
                        log(f"  Scene {scene_num}: H3 error "
                            f"({str(e)[:150]}), fallback...", 2)
                if h3_src is not None:
                    out_w, out_h = get_output_dims()
                    tmp_grade = clip_path.with_name(
                        f"{clip_path.stem}.grade.mp4")
                    # Cross-clip colour/exposure continuity: pull each clip
                    # toward the episode's median look with a capped nudge, so
                    # cuts stop jumping without flattening deliberate lighting.
                    # Free — this replaces the plain scale+encode that was
                    # already here.
                    _cur = clip_rgb_stats(h3_src)
                    if _cur:
                        _ref_stats.append(_cur)
                    # The reference is the episode's MEDIAN look, computed
                    # from every clip graded so far. Anchoring on clip #1 was
                    # wrong on real output: across the 19 H3 clips of ch001
                    # the luma range was 18..114, and scene 1 happened to be
                    # a mid-dark corridor, so clip #1 would have dragged the
                    # fire scene down to corridor level.
                    _ref = grade_reference_from(_ref_stats)
                    _ok_g = _apply_clip_grade(
                        h3_src, clip_path, "", out_w, out_h,
                        target_fps=int(CONFIG.get("fps", 24)))
                    _used, _passes, _resid = "", 0, 0.0
                    # Off by default: see the clip_colour_grade note in the
                    # defaults table. Measured to invert the episode's
                    # lighting on real output, so it must be an explicit
                    # choice, not the default.
                    if (_ok_g and _grade_on and _ref and _cur
                            and len(_ref_stats) > 1):
                        # second pass: now that a median exists, nudge toward it
                        _ok2, _used, _passes, _resid = grade_clip_to_reference(
                            clip_path, tmp_grade, _ref, out_w, out_h,
                            target_fps=int(CONFIG.get("fps", 24)))
                        if _ok2:
                            shutil.move(str(tmp_grade), str(clip_path))
                            _ok_g = True
                        else:
                            _used, _passes, _resid = "", 0, 0.0
                    if not _ok_g:
                        # ffmpeg leaves a PARTIAL file behind on failure. The
                        # old code logged "using ungraded clip" and then
                        # shipped those bytes, which died at validate_media
                        # after all the GPU work. Drop it and fall through to
                        # the cinematic fallback.
                        log(f"  Scene {scene_num}: grade pass failed, "
                            f"discarding partial clip", 2)
                        clip_path.unlink(missing_ok=True)
                        grade_rejected += 1
                    elif _used:
                        grade_applied += 1
                        log(f"  Scene {scene_num}: colour-graded toward the "
                            f"episode median ({_passes} pass"
                            f"{'es' if _passes != 1 else ''}, residual "
                            f"{_resid:.1f}/255)", 2)
                    if clip_path.exists():
                        try:
                            shutil.copy2(clip_path, images_dir /
                                         f"ch{chapter_num:03d}_h3{scene_num:02d}.mp4")
                        except Exception:
                            pass
                        scene_clips[i] = clip_path
                        video_count += 1
                        _remember(clip_path)
                        _tier_used.add(str(CONFIG.get("quality", "fast")))
                        log(f"  Scene {scene_num}: done (H3 video)", 2)
                        continue
                log(f"  Scene {scene_num}: H3 failed, cinematic fallback...", 2)
                if create_cinematic_shot(scene_images[i], clip_path, duration=6.0):
                    scene_clips[i] = clip_path
                    filler_count += 1
                    _remember(clip_path)
                continue
        if scene_images[i] is not None and not clip_path.exists():
            log(f"  Scene {scene_num}: fallback to cinematic shot...", 2)
            if create_cinematic_shot(scene_images[i], clip_path, duration=6.0):
                scene_clips[i] = clip_path
                filler_count += 1
                _remember(clip_path)

    log(f"\n  Summary: {video_count} video clips + {parallax_count} parallax "
        f"+ {filler_count} still-pan fallbacks")

    # ponytail: make a tier downgrade VISIBLE. `_yaml_fallback` silently drops
    # any final-tier OOM to fast, so an episode can ship fast-tier clips with
    # no marker anywhere — in the receipt, the report, or the dashboard.
    _LAST_ASSEMBLY["h3_tiers"] = sorted(_tier_used)
    _LAST_ASSEMBLY["colour_grade"] = {
        "enabled": _grade_on,
        "applied": grade_applied, "rejected": grade_rejected,
        "deflicker": bool(CONFIG.get("clip_deflicker", True)),
        "clips_measured": len(_ref_stats),
        "reference_median_luma": (grade_reference_from(_ref_stats) or {}).get("luma")}
    # Did the continuity relay actually fire? A silently-off relay looks
    # identical to "relay is on and the identity holds".
    _LAST_ASSEMBLY["relay_used"] = {"enabled": _relay_on,
                                    "clips_with_relay": relay_count,
                                    "clips_total": video_count + parallax_count + filler_count}
    # Clip-vs-still fidelity. The drift is recorded here; the vision flags are
    # deferred to Phase 8 (see run_clip_still_checks) because the check needs
    # the GPU and ComfyUI has it during this phase.
    _LAST_ASSEMBLY["clip_still_drift"] = {
        str(k): v for k, v in sorted(_drift_log.items())}
    if _clip_checks:
        log(f"  {len(_clip_checks)} clip/still check(s) queued for the vision "
            f"pass in Phase 8", 2)
    if len(_tier_used) > 1 or (CONFIG.get("quality") == "final" and _tier_used == {"fast"}):
        log(f"  [WARN] H3 quality tier fell back: rendered at "
            f"{sorted(_tier_used)} (requested {CONFIG.get('quality')})", 1)

    # ponytail: a cinematic fallback is a Ken Burns pan over the still, not
    # the generated clip. filler_count was only ever logged, so a ComfyUI
    # outage produced a full-length episode of panning stills and published
    # it as normal — the _clipless gate below cannot see it because the
    # slot is not None. Record it in the receipt AND fail loud: a few
    # fallbacks are survivable, a majority means the render is not the thing
    # the owner asked for.
    _LAST_ASSEMBLY["cinematic_fallbacks"] = filler_count
    _LAST_ASSEMBLY["video_clips"] = video_count
    _LAST_ASSEMBLY["parallax_clips"] = parallax_count
    if filler_count:
        # ponytail: say what actually happened. The old text declared
        # "episode is NOT the requested render" for EVERY degraded scene and
        # then let it through, so one run logged that sentence and the
        # release gate reported PASS -- two verdicts, one of them
        # meaningless. A tolerated budget is stated as a budget; exceeding it
        # still aborts.
        _budget = max(1, len(scenes) // 4)
        _msg = (f"{filler_count}/{len(scenes)} scenes degraded to a "
                f"still-pan (ComfyUI video generation failed); budget is "
                f"{_budget}")
        if filler_count > _budget:
            log(f"  [BLOCKER] {_msg} - over budget, episode is NOT the "
                f"requested render", 1)
            raise RuntimeError(_msg)
        log(f"  [WARN] {_msg} - within budget, continuing", 1)

    if not any(scene_clips):
        log("No clips created")
        return None
    # ponytail: codex binds clips — every scene keyed to a clip FILE before
    # voice/assembly spend a minute. Gaps abort here, not at the mux.
    require_phase("clips", [
        ("clips complete on disk",
         all(c is not None and Path(c).exists() for c in scene_clips)
         and len(scene_clips) == len(scenes)),
    ])

    # Phase 5: TTS (voice engine owns VRAM now, ComfyUI evicted)
    note_phase("5")
    # ponytail: START it, then gate. Phase 3 kills TTS to free ~3GB for H3, so
    # by here it is genuinely down and no watchdog/supervisor revives it during
    # a render. Calling the PROBE (ensure_tts) instead of a launcher is what
    # killed two renders at this gate; start_tts_server() relaunches it.
    free_comfyui_vram()
    require_phase("voice", [("TTS server up", start_tts_server())])
    log("\nPhase 5: Generating voice narration...")
    # The gate above already raised unless TTS is serving, so this is belt and
    # braces -- never ship silence (P3 ops: the old path warned "continuing
    # SILENT" and then aborted at the voice-fail check a few lines later).
    if check_tts_server():
        voice_dir = ROOT / "voice"
        voice_dir.mkdir(exist_ok=True)
        narration_only = bool(CONFIG.get("narration_only", True))
        dialogue_audios = []

        for i, scene in enumerate(scenes):
            scene_num = scene.get("scene_number", i + 1)
            if should_stop():
                log("Stopped by user."); _clear_pid(); return None
            set_progress("voice", i, len(scenes), f"Scene {scene_num}")
            narration = scene.get("narration", "")
            dialogue = scene.get("dialogue", "")

            if narration_only:
                text_to_speak = narration or dialogue
            else:
                characters_in_scene = scene.get("characters", [])
                is_dialogue_scene = bool(dialogue) and not narration
                text_to_speak = dialogue if is_dialogue_scene else narration
            if not text_to_speak:
                dialogue_audios.append(None)
                continue

            audio_path = voice_dir / f"ch{chapter_num:03d}_s{scene_num:02d}.wav"
            text_clean = clean_tts_text(text_to_speak)
            if not text_clean:
                dialogue_audios.append(None)
                continue
            log(f"  Scene {scene_num}: TTS...", 2)

            if narration_only:
                # ponytail: character-as-narrator. On-screen character speaks
                # the narration (voice matches the lips EchoMimic animates).
                # Faceless shots keep the single narrator voice.
                chars = scene.get("characters", [])
                if chars:
                    ok = generate_tts(text_clean, audio_path,
                                      is_narration=False, character_name=chars[0])
                else:
                    ok = generate_tts(text_clean, audio_path,
                                      is_narration=True, character_name=None)
            elif is_dialogue_scene and characters_in_scene:
                character_name = characters_in_scene[0]
                ok = generate_tts(text_clean, audio_path,
                                  is_narration=False, character_name=character_name)
            else:
                ok = generate_tts(text_clean, audio_path,
                                  is_narration=True, character_name=None)
            dialogue_audios.append(audio_path if ok else None)

    # ponytail: voice-fail assert BEFORE assembly (a dead TTS once shipped
    # 125s of silence). Every scene voiced or abort — never ship silence.
    _voiceless = [scenes[i].get("scene_number", i + 1) for i, a in enumerate(dialogue_audios) if a is None]
    if _voiceless:
        log(f"[FAIL] Voiceless scenes {_voiceless} — aborting (never ship silence)")
        _clear_pid()
        return None
    # ponytail: codex binds voice — every wav carries a sidecar holding the
    # EXACT sent text (voice.md). A wav without a non-empty sidecar is
    # untrusted cache: abort instead of shipping mystery audio.
    _untrusted = []
    for i, a in enumerate(dialogue_audios):
        if a is None:
            continue
        try:
            _txt = Path(str(a)).with_suffix(".txt")
            if not (_txt.exists() and _txt.read_text(encoding="utf-8").strip()):
                _untrusted.append(scenes[i].get("scene_number", i + 1))
        except Exception:
            _untrusted.append(scenes[i].get("scene_number", i + 1))
    require_phase("voice", [(f"voice sidecars fresh ({_untrusted or 'all'})",
                             not _untrusted)])

    # Phase 5b: Scene durations from narration (kills dead air)
    note_phase("5b")
    log("\nPhase 5b: Timing scenes to narration...")
    durs = compute_scene_durations(scenes, dialogue_audios)
    _hd = 1.5 if bool(CONFIG.get("hook_enabled", False)) else 0.0
    log(f"  Total narration-driven runtime: {_hd + sum(durs):.1f}s", 1)

    # Audio plan per scene
    if _PIPELINE_UPGRADE:
        try:
            audio_plan = generate_audio_plan(scenes, chapter_num,
                                            CONFIG.get("music_dir"),
                                            CONFIG.get("sfx_dir"))
            save_audio_plan(audio_plan, chapter_num, Path(CONFIG["scenes_dir"]))
            log(f"  Audio plan generated ({len(audio_plan)} scenes)", 1)
        except Exception as e:
            log(f"  [WARN] Audio plan skipped: {e}", 1)

    # Phase 5c: Talking heads — character-as-narrator. Only scenes WITH
    # an on-screen character get lip-sync (voice already matches lips
    # from Phase 5). Faceless/establishing shots keep Phase 3 clips.
    # Failures keep the old clip.)
    note_phase("5c")  # ponytail: own phase, else 55min of lips lands on "5b" in perf
    require_phase("lips", [("echo engine path", str(CONFIG.get("lipsync_engine", "echo")).lower() in ("echo", "latentsync", "s2v"))])
    log("\nPhase 5c: Talking-head close-ups...")
    echo_count = 0
    echo_shots = {_shot_norm({"shot_size": s})
                  for s in CONFIG.get("echo_shots", ["close-up", "medium"])}
    if CONFIG.get("echo_enabled", True) and ensure_comfyui():
        for i, scene in enumerate(scenes):
            scene_num = scene.get("scene_number", i + 1)
            if should_stop():
                log("Stopped by user.")
                return None
            if not scene.get("characters"):
                continue
            has_voice = bool(scene.get("narration") or scene.get("dialogue"))
            if not has_voice:
                continue
            if _shot_norm(scene) not in echo_shots:
                continue
            if scene_clips[i] is None or scene_images[i] is None:
                continue
            aud = dialogue_audios[i] if i < len(dialogue_audios) else None
            if not aud or not Path(aud).exists():
                continue
            clip_path = temp / f"scene_{scene_num:02d}.mp4"
            # _newest() returns a single path, NOT a list — indexing it with
            # [-1] took the last CHARACTER ("g" of .png) and crashed the
            # render after every still and clip had been paid for.
            _comp = _newest(images_dir.glob(
                f"ch{chapter_num:03d}_s{scene_num:02d}c_*.png"))
            _echo_fp = _echo_fingerprint(_comp or scene_images[i], aud, scene)
            cached = _newest(images_dir.glob(f"ch{chapter_num:03d}_echo{scene_num:02d}.mp4"))
            if cached and _cache_matches(cached, _echo_fp):
                shutil.copy2(cached, clip_path)
                scene_clips[i] = clip_path
                log(f"  Scene {scene_num}: talking head exists", 2)
                continue
            set_progress("talking", i, len(scenes), f"Scene {scene_num}")
            gpu_heat_guard()
            if should_stop():
                return None
            try:
                staged_still = stage_comfy_input(_echo_fp["still"]["path"])
                staged_wav = _stage_echo_audio(aud, scene)
                log(f"  Scene {scene_num}: talking head...", 2)
                echo_src = generate_lipsync_clip(staged_still, staged_wav, scene, chapter_num)
            except Exception as e:
                log(f"  Scene {scene_num}: EchoMimic error ({str(e)[:150]}), keeping clip", 2)
                echo_src = None
            if echo_src:
                cand = find_comfy_file(echo_src)
            else:
                cand = None
            if cand is None:
                continue
            if frames_to_clip(cand, clip_path, fps=int(CONFIG.get("echo_fps", 24)),
                                   max_sec=float(scenes[i].get("_dur", 0) or 0) or None):
                shutil.copy2(clip_path, images_dir /
                             f"ch{chapter_num:03d}_echo{scene_num:02d}.mp4")
                Path(images_dir / f"ch{chapter_num:03d}_echo{scene_num:02d}.mp4")\
                    .with_suffix(".cache.json").write_text(json.dumps(_echo_fp), encoding="utf-8")
                scene_clips[i] = clip_path
                echo_count += 1
                log(f"  Scene {scene_num}: done (talking head)", 2)
    log(f"  Talking heads: {echo_count}", 1)

    # ponytail: fail loud on gaps — zip() in assembly silently truncates,
    # which once shipped a short episode as "complete".
    _clipless = [s.get("scene_number", i + 1) for i, s in enumerate(scenes) if scene_clips[i] is None]
    if _clipless:
        log(f"[FAIL] Missing clips for scenes {_clipless} — aborting (no silent truncation)")
        _clear_pid()
        return None

    # ponytail: watch every clip — existence checks pass 0-byte/corrupt/
    # all-black clips straight into assembly. Fail loud per scene.
    _badclips = []
    for i, (clip, scene) in enumerate(zip(scene_clips, scenes)):
        _ok, _why = qa_clip_file(clip)
        if not _ok:
            _badclips.append(f"s{scene.get('scene_number', i + 1)}:{_why}")
    if _badclips:
        log(f"[FAIL] Unusable clips ({'; '.join(_badclips)}) — aborting")
        _clear_pid()
        return None

    # Phase 6: Subtitles
    note_phase("6")
    log("\nPhase 6: Creating subtitles...")
    sub_path = temp / "subtitles.ass"
    srt_path, vtt_path = None, None
    if _PIPELINE_UPGRADE:
        try:
            srt_path, vtt_path = generate_subtitles(
                scenes, chapter_num, Path(CONFIG["output_dir"]),
                dialogue_audios)
            log(f"  Subtitles: {srt_path.name}, {vtt_path.name}", 1)
        except Exception as e:
            log(f"  [WARN] Subtitle generation failed: {e}", 1)

    # Phase 7: Assembly with viral hooks
    note_phase("7")
    require_phase("assembly", [
        ("clips present", all(c is not None and Path(c).exists() for c in scene_clips)),
        ("voice present", all(a is not None and Path(a).exists() for a in dialogue_audios)),
    ])
    if should_stop():
        log("Stopped by user.")
        return None
    set_progress("assembly", 0, 1, "Mixing, captions, bridges, music")
    log("\nPhase 7: Assembling video...")
    ver = str(CONFIG.get("assembly_version", "v2")).lower()
    if ver == "v1":
        log("  [WARN] assembly v1 retired — routing to v2 (single encode, transactional QA)")
        ver = "v2"
    output = assemble_video_v2(scene_clips, scenes, dialogue_audios, chapter_num, sub_path)

    if output and output.exists():
        size_mb = output.stat().st_size / (1024 * 1024)
        log(f"\n  DONE: {output.name} ({size_mb:.1f} MB)")
        log(f"  Location: {output}")
        # Phase 8: Rate + evolve (self-improving quality loop)
        # ponytail: codex binds QA — the gate receipt and the assembly
        # receipt must exist before rating. Keyed off the assembly version
        # ACTUALLY used (`ver`), not a re-read of CONFIG: setting
        # assembly_version="v1" in config.json used to switch off the QA
        # receipt gate while v2 still ran, because this re-read CONFIG
        # instead of using the resolved value.
        _is_v2 = ver == "v2"
        require_phase("qa", [
            ("av-sync receipt present", (not _is_v2) or "qa_av_sync" in _LAST_ASSEMBLY),
            ("assembly receipt present", (not _is_v2) or bool(_LAST_ASSEMBLY.get("scenes"))),
        ])
        log("\nPhase 8: Rating episode...")
        free_comfyui_vram()
        ensure_vlm()
        # The clip-vs-still vision check, deferred out of the clip phase so it
        # has the GPU to itself. Populates the same receipt key.
        try:
            _clip_vlm_flags = run_clip_still_checks(_clip_checks, scenes, chapter_num)
            if _clip_vlm_flags:
                _LAST_ASSEMBLY["clip_still_vlm_flags"] = _clip_vlm_flags
            else:
                _LAST_ASSEMBLY.pop("clip_still_vlm_flags", None)
        except Exception as e:
            # ponytail: loud, like the rating path below. This feeds
            # _LAST_ASSEMBLY["clip_still_vlm_flags"] -> the release report,
            # so a swallowed failure means the report silently claims the
            # visual check passed.
            log(f"  [FAIL] clip/still vision check failed — the release "
                f"report will not reflect it: {type(e).__name__}: {e}", 1)
        finally:
            shutil.rmtree(_clip_check_dir, ignore_errors=True)
        quality_log_entry = None
        try:
            quality_log_entry = rate_episode(chapter_num, scenes, scene_clips, dialogue_audios)
        except Exception as e:
            # ponytail: LOUD, because this is not optional observability.
            # quality_log.json is what evolve_quality() reads; a silent WARN
            # left the file frozen and the tuner looping on stale history for
            # days without anyone noticing. That is exactly how the
            # NameError('_newest') from the quality_evolve split survived a
            # 300-green test run and several real renders.
            log(f"  [FAIL] Rating failed — the auto-tuner will not see this "
                f"episode: {type(e).__name__}: {e}", 1)
            import traceback
            log("  " + traceback.format_exc().replace("\n", "\n  ")[:600], 2)
            try:
                from supervisor import record as _rec
                _rec("warn", "rating failed (quality_log stale)",
                     f"{type(e).__name__}: {str(e)[:120]}", resolved=False)
            except Exception:
                pass
        finally:
            stop_vlm()
        try:
            evolve_quality()
        except Exception as e:
            log(f"  [WARN] Evolve failed: {e}")
        # Phase 9: Cost log + editable timeline export
        try:
            export_edl(chapter_num, scenes, output)
        except Exception as e:
            log(f"  [WARN] EDL export failed: {e}")
        # Release report + release package (upgrade modules)
        if _PIPELINE_UPGRADE:
            try:
                rights_manifest = load_rights_manifest(ROOT)
                _ow, _oh = get_output_dims()
                report = create_release_report(chapter_num, scenes,
                                              _LAST_ASSEMBLY,
                                              rights_manifest=rights_manifest,
                                              quality_log_entry=quality_log_entry,
                                              expect_fps=float(CONFIG.get("fps", 24)),
                                              expect_dims=(_ow, _oh))
                save_release_report(report, Path(CONFIG["output_dir"]), chapter_num)
                log(f"  Release report: {report['verdict']}", 1)
                if report["verdict"] == "NOT_RELEASE_READY":
                    log(f"  [BLOCKER] Episode NOT release-ready — "
                        f"{report['summary']['blockers']} blockers", 1)

                pkg = build_release_package(
                    chapter_num, output, scenes,
                    director_package=dp,
                    release_report=report,
                    rights_manifest=rights_manifest,
                    srt_path=srt_path, vtt_path=vtt_path)
                log(f"  Release package built", 1)

                # Pass the pipeline-known facts. add_analytics_entry used to
                # be called with the chapter number alone, so every render
                # appended a metric-free row that polluted the last-5 window
                # propose_experiments() reads.
                add_analytics_entry(
                    ROOT, chapter_num,
                    quality_score=(quality_log_entry or {}).get("score"),
                    episode_seconds=_LAST_ASSEMBLY.get("streams", {}).get("video_duration"),
                    scene_count=len(scenes),
                    verdict=report.get("verdict"))
            except Exception as e:
                log(f"  [WARN] Release package failed: {e}", 1)

        # M3: Shorts + thumbnail were dead code — wire after assembly,
        # guarded so failures never block the shipped episode.
        if bool(CONFIG.get("shorts_enabled", False)):
            try:
                _sh = build_shorts_cut(output, chapter_num, scenes)
                log(f"  Shorts cut: {_sh}" if _sh else "  [WARN] Shorts cut failed", 1)
            except Exception as e:
                log(f"  [WARN] Shorts cut failed: {e}")
        try:
            _th = pick_thumbnail(CONFIG["images_dir"], chapter_num, scenes)
            if _th:
                log(f"  Thumbnail still: {Path(_th).name}", 1)
        except Exception as e:
            log(f"  [WARN] Thumbnail pick failed: {e}")
        set_progress("done", 1, 1, f"{output.name}")
        try:
            (ROOT / "render_chapter").unlink()
        except Exception:
            pass
        return output

    log("  Assembly failed")
    return None

# --- VLM Judge (seeing grader, swapped vision profile) ---

def _model_family(stem):
    """Model name with any quantisation suffix dropped, lowercased.

    Qwen3VL-8B-Instruct-Q4_K_M / -Q8_0 / -F16 are the same profile; a requant
    renames the file, and dropping the trailing quant lets the swap detection
    survive that instead of silently losing vision review.
    """
    s = str(stem).lower()
    return re.split(r"[-_.]?(q\d|iq\d|f16|f32|bf16|q\d+_k_[ms])\b", s)[0] or s


def _is_vlm_serving():
    """True when :8080 serves the vision profile.

    Compare the MODEL STEM, never the raw id. llama-server reports the id as
    the full path it was launched with ("C:/.../Qwen3VL-8B-...gguf"), and a
    path never starts with the model name, so a raw prefix test can never
    pass — vlm_available() was permanently False and every vision feature
    (face gate, still grading, final-frame review) silently no-opped.
    """
    try:
        sid = _serving_id()
        if not sid:
            return False
        got = _model_family(Path(sid).stem)      # bare stem, path or not
        want = _model_family(_vlm_id())
        return bool(got) and (got == want or got.startswith(want)
                              or want.startswith(got))
    except Exception:
        return False


def _pick_vlm():
    # Vision lives in a swapped :8080 profile (VLM sized to co-reside with
    # Comfy via partial offload). The text profile answers /v1/models too
    # but cannot grade images, so detection keys on the serving model id —
    # robust across processes (no reliance on in-process flags alone).
    if not bool(CONFIG.get("llm_vision_enabled", False)):
        return None
    try:
        if _is_vlm_serving():
            return _serving_id()
    except Exception:
        pass
    return None


def vlm_available():
    return _pick_vlm() is not None


def note_visual_review():
    """Loud once-per-render note when stills ship without VLM review.
    The face gate is honestly best-effort (no local detector judges anime
    faces) — so a skip must land in the ledger, not vanish into per-scene
    'no-vlm' reasons nobody reads. Warn severity: visible, never blocks."""
    if not bool(CONFIG.get("face_check_enabled", True)):
        return False
    if vlm_available():
        return False
    log("  [WARN] VLM down — stills ship on prompt head-lock only, no visual review", 1)
    try:
        from supervisor import record as _rec
        _rec("warn", "visual review skipped (VLM down)",
             "prompt head-lock only; re-render stills when VLM is up", resolved=False)
    except Exception:
        pass
    return True


def qa_final_black(path):
    """Code watches the finished file: fail loud if >30% is black,
    warn on any black segment >= 2s. Returns black seconds."""
    pr = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                         "format=duration", "-of", "csv=p=0", str(path)],
                        capture_output=True, text=True, timeout=60)
    # `.splitlines()[0]` raised IndexError on whitespace-only stdout, which
    # then failed the promote for a non-media reason.
    _first = ((pr.stdout or "").strip().splitlines() or ["0"])[0]
    try:
        total = float(_first or 0)
    except ValueError:
        total = 0.0
    if not total:
        raise RuntimeError(f"Could not read duration of {path} (ffprobe: {pr.stderr[:200]!r})")
    bd = subprocess.run([CONFIG["ffmpeg"], "-v", "info", "-i", str(path),
                         "-vf", "blackdetect=d=1.0:pix_th=0.10",
                         "-an", "-f", "null", "-"],
                        capture_output=True, text=True, timeout=300)
    segs = [float(b) for b in re.findall(r"black_duration:([0-9.]+)", bd.stderr or "")]
    black = sum(segs)
    if total > 0 and black > 0.3 * total:
        raise RuntimeError(f"final video {black:.1f}s black of {total:.1f}s — broken render")
    for b in segs:
        if b >= 2:
            log(f"  [WARN] black segment {b:.1f}s in final video", 1)
    return round(black, 2)


def qa_final_frames(candidate, workdir, n=4):
    """LLM watches the finished episode: grade evenly-spaced frames with the
    VLM. Warn-only signal, never a gate (code gates already passed).
    Returns receipt dict, or None when skipped (no VLM)."""
    if not vlm_available():
        return None
    try:
        pr = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                             "format=duration", "-of", "csv=p=0", str(candidate)],
                            capture_output=True, text=True, timeout=60)
        total = float((pr.stdout or "0").strip().splitlines()[0] or 0)
        if total <= 0:
            return None
        issues, checked = [], 0
        for k in range(n):
            frame = Path(workdir) / f"final_qa_{k}.png"
            try:
                r = subprocess.run(
                    [CONFIG["ffmpeg"], "-y", "-v", "error",
                     "-ss", str(round(total * (k + 1) / (n + 1), 2)),
                     "-i", str(candidate), "-frames:v", "1", str(frame)],
                    capture_output=True, timeout=120)
                if r.returncode or not frame.exists():
                    continue
                g = vlm_grade_image(str(frame),
                                    "final episode frame: flag only severe defects "
                                    "(missing face on close-up, torso-only framing, "
                                    "garbled text, black/empty frame)")
                # ponytail: count a frame only if the model actually ANSWERED.
                # This used to increment unconditionally, so a tripped vision
                # breaker produced a receipt reading {"checked": 4, "issues":
                # []} -- a clean bill of health from a model that was never
                # asked. Nothing reads that receipt either, which is how it
                # stayed invisible.
                if g is None:
                    log(f"  [WARN] final-frame grade {k} ungraded (no VLM "
                        f"result) - not counted as checked", 2)
                    continue
                checked += 1
                for x in g.get("issues", []):
                    issues.append(f"frame{k}: {x}")
            except Exception as e:
                log(f"  [WARN] final-frame grade {k} skipped ({str(e)[:60]})", 2)
            finally:
                try:
                    frame.unlink()
                except Exception:
                    pass
        if issues:
            log(f"  [WARN] VLM final-frame notes: {'; '.join(issues[:4])}", 1)
        if not checked:
            # An empty issue list plus checked=0 means nothing was graded.
            # Say so rather than handing back a receipt that reads as clean.
            return {"checked": 0, "issues": [],
                    "status": "unavailable - no VLM grade completed"}
        return {"checked": checked, "issues": issues}
    except Exception as e:
        log(f"  [WARN] final-frame review skipped ({e})", 1)
        return None


def face_visibility_check(still_path, scene_num):
    """Head-inside-frame gate for character stills (best-effort, never blocks).

    HONEST SCOPE (C1): vision runs in a swapped :8080 profile sized to
    co-reside with Comfy (partial offload). When the VLM is down the gate
    returns (True, no-vlm) and the prompt head-lock is the real net
    — the prompt head-lock is the real net. The retry below fires only when
    a VLM is actually reachable (dev runs, future phase ordering).
    No local detector can judge anime faces (YuNet scores 0), hence VLM.
    Fails ONLY on explicit head/crop phrases — grade alone never fails.
    Hair partly covering the face is on-model styling, never a fail.
    Returns (ok: bool, reason: str). Never raises.
    """
    if not bool(CONFIG.get("face_check_enabled", True)):
        return True, "disabled"
    if not vlm_available():
        return True, "no-vlm"
    try:
        g = vlm_grade_image(still_path, "anime character still: is the whole head with face fully inside the frame")
        if not g:
            log(f"  [WARN] VLM grading returned no result for scene {scene_num} — prompt head-lock is the only gate", 2)
            return True, "ungraded"
        issues = [str(x).lower() for x in g.get("issues", [])]
        # Hair-obscured-by-design is on-model (fringe doctrine) — exclude it.
        issues = [x for x in issues if not ("hair" in x and ("obscur" in x or "cover" in x))]
        blob = " ".join(issues)
        bad = (r"\bhead out of frame\b", r"\bcropped head\b", r"\bhead cut",
               r"\bcut off\b", r"\bdecapitat", r"\bfaceless\b", r"\bno face\b",
               r"\bface not visible\b", r"\bface cut", r"\bmissing head\b",
               r"\bout of frame\b", r"\bcropped out\b", r"\bpartial head\b",
               r"\bface obscured\b",
               r"\btorso only\b", r"\btorso shot\b", r"\bwaist[- ]up only\b",
               r"\bwaist[- ]up crop\b", r"\bbody without face\b",
               r"\bmidsection\b", r"\btorso fills?\b")
        if any(re.search(p, blob) for p in bad):
            return False, "; ".join(g.get("issues", [])[:2]) or "head-flagged"
        return True, "ok"
    except Exception as e:
        log(f"  [WARN] face check skipped ({str(e)[:80]})", 2)
        return True, "error"



def vlm_grade_image(img_path, context="anime scene still"):
    """Ask the vision model to grade an image. Returns dict or None."""
    global _vlm_consecutive_failures
    if not vlm_available():
        return None
    if _vlm_consecutive_failures >= _VLM_TRIP_AFTER:
        return None
    try:
        from json_util import oai_chat, oai_image_part
        with open(img_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        txt = oai_chat(_llm_base(), [{  # 90s: grades are short; fan-out is per-scene
            "role": "user",
            "content": [
                {"type": "text", "text":
                    f"Grade this {context} as an ANIME video frame. Reply ONLY valid JSON: "
                    '{"grade": "S|A|B|C|D", "anime_look": 0-100, '
                    '"composition": 0-100, "issues": ["short", "phrases"]}. '
                    "Issues cover: deformed faces/hands, photorealistic drift, "
                    "muddy composition, unreadable subject, watermark text. "
                    "When a character is present also report: cropped head, "
                    "head out of frame, head cut off, faceless, face not visible, "
                    "torso only, torso shot, waist-up crop, body without face "
                    "(use those exact words; hair partly covering the face is "
                    "normal styling, NOT an issue)."},
                oai_image_part(b64)]}],
            timeout=_VLM_GRADE_TIMEOUT_S, max_tokens=200)
        m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
        if not m:
            # A model that answers "I can't grade that" HAS answered -- that is
            # a refusal, not an outage, so it must not push the breaker toward
            # tripping. Only transport failures count.
            log(f"  [WARN] VLM grade returned unparseable output: "
                f"{txt[:80]!r}")
            return None
        _vlm_consecutive_failures = 0
        return json.loads(m.group(0))
    except Exception as e:
        log(f"  [WARN] VLM grade failed: {e}")
        _vlm_consecutive_failures += 1
        if _vlm_consecutive_failures == _VLM_TRIP_AFTER:
            log(f"  [WARN] vision grading disabled for this run after "
                f"{_vlm_consecutive_failures} consecutive failures - the "
                f"framing gate falls back to the prompt head-lock instead of "
                f"waiting {_VLM_GRADE_TIMEOUT_S}s per still", 1)
        return None


# --- Quality Rater + Evolve ----------------------------------------
# Moved to pipeline/quality_evolve.py. episode_producer imports this module
# from its own tail, so quality_evolve resolves CONFIG/ROOT/log back through
# `episode_producer` at call time and neither import order can deadlock.
# Only what this file actually calls is re-exported; widening it would
# create names that read as part of the producer's API but are not.
from pipeline.quality_evolve import (  # noqa: E402
    rate_episode, evolve_quality, run_clip_still_checks, _image_metrics,
)


def _save_last_good(output_path):
    try:
        output_path = Path(output_path)
        if not output_path.is_file():
            return
        last = ROOT / "last_good"
        last.mkdir(exist_ok=True)
        shutil.copy2(output_path, last / output_path.name)
    except Exception as e:
        log(f"  [WARN] last-good copy failed: {e}", 2)


def rotate_versions(output_path, keep=2, preserve_current=False):
    """Versioned renders: ch001_youtube.mp4 -> .v1 -> .v2, keep last N."""
    output_path = Path(output_path)
    if not output_path.exists():
        return
    stem = output_path.stem  # ch001_youtube
    parent = output_path.parent
    # ponytail: copy current→.v1 FIRST, then shift .v1→.v2, delete oldest.
    # Original order lost both on crash mid-copy.
    # ponytail: shift v1->v2 FIRST, then archive current->v1. The old
    # order (archive first, then shift) moved the fresh v1 straight to
    # v2 — v1 never survived and the previous v1 history was destroyed.
    try:
        v2 = parent / f"{stem}.v2.mp4"
        v1 = parent / f"{stem}.v1.mp4"
        if v2.exists():
            v2.unlink()
        if v1.exists():
            v1.rename(v2)
        if preserve_current:
            shutil.copy2(output_path, v1)
        else:
            output_path.rename(v1)
    except Exception as e:
        if preserve_current:
            raise
        log(f"  [WARN] Version rotate failed: {e}")


def make_contact_sheet(chapter_num, cols=5):
    """Multi-grid storyboard preview of all scene refs for review."""
    from PIL import Image, ImageDraw
    images_dir = Path(CONFIG["images_dir"])
    scenes_file = Path(CONFIG["scenes_dir"]) / f"ch{chapter_num:03d}.json"
    if not scenes_file.exists():
        log("No scenes file, generate the episode first.")
        return None
    scenes = json.loads(scenes_file.read_text(encoding="utf-8"))
    thumbs = []
    for scene in scenes:
        num = scene.get("scene_number", 0)
        refs = sorted([p for p in images_dir.glob(f"ch{chapter_num:03d}_s{num:02d}_*.png")
                       if f"s{num:02d}b_" not in p.name])
        if refs:
            thumbs.append((num, Image.open(refs[-1]).convert("RGB")))
    if not thumbs:
        log("No reference images yet.")
        return None
    tw, th = 384, 216
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * (th + 28)), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for i, (num, im) in enumerate(thumbs):
        im.thumbnail((tw, th))
        x, y = (i % cols) * tw, (i // cols) * (th + 28)
        sheet.paste(im, (x + (tw - im.width) // 2, y + 14))
        draw.text((x + 8, y + 2), f"Sc {num}", fill=(255, 220, 100))
    out = Path(CONFIG["output_dir"]) / f"ch{chapter_num:03d}_storyboard.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    log(f"Storyboard: {out}")
    return out


def export_edl(chapter_num, scenes, output_path):
    """Editable timeline: clip list + timings + audio map + cost ledger."""
    images_dir = Path(CONFIG["images_dir"])
    voice_dir = ROOT / "voice"
    _hd = float(_LAST_ASSEMBLY.get("hook_duration", 0.0))
    t = _hd  # ponytail: no bridges; EDL matches clean-concat timeline
    events = []
    for scene in scenes:
        num = scene.get("scene_number", 0)
        dur = float(scene.get("_dur", scene.get("_cap_dur", CONFIG["scene_duration"])))
        refs = sorted([p.name for p in images_dir.glob(f"ch{chapter_num:03d}_s{num:02d}_*.png")
                       if f"s{num:02d}b_" not in p.name and f"s{num:02d}c_" not in p.name])
        vids = sorted([p.name for pat in ("h3", "echo", "ltx", "wan")
                       for p in images_dir.glob(f"ch{chapter_num:03d}_{pat}{num:02d}.mp4")])
        aud = voice_dir / f"ch{chapter_num:03d}_s{num:02d}.wav"
        t = float(scene.get("_cap_start", t))
        events.append({"scene": num, "start": round(t, 2), "duration": dur,
                       "narration": scene.get("narration", ""),
                       "dialogue": scene.get("dialogue", ""),
                       "images": refs, "video": vids,
                       "audio": aud.name if aud.exists() else None,
                       "shot": {k: scene.get(k, "") for k in
                                ("shot_size", "angle", "camera_move", "mood")}})
        t += dur
    edl = {"chapter": chapter_num, "output": str(output_path),
           "hook_duration": _hd, "bridge_duration": 0.0,
           "total_duration": round(t, 2), "events": events,
           "assembly": dict(_LAST_ASSEMBLY)}
    edl_path = Path(CONFIG["output_dir"]) / f"ch{chapter_num:03d}_edl.json"
    with open(edl_path, "w", encoding="utf-8") as f:
        json.dump(edl, f, indent=2, ensure_ascii=False)
    # Cost ledger: wall time + render counts (local GPU-time accounting)
    cost_path = ROOT / "cost_log.json"
    costs = []
    if cost_path.exists():
        try:
            with open(cost_path, encoding="utf-8") as f:
                costs = json.load(f)
        except Exception:
            costs = []
    counts = {}
    for _kind in ("h3", "echo"):
        counts[_kind] = sum(
            1 for s in scenes if list(images_dir.glob(
                f"ch{chapter_num:03d}_{_kind}{s.get('scene_number', 0):02d}.mp4")))
    costs.append({"chapter": chapter_num,
                  "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "scenes": len(scenes),
                  "h3_clips": counts["h3"],
                  "echo_clips": counts["echo"],
                  "output_mb": round(output_path.stat().st_size / 1048576, 1)
                  if output_path.exists() else 0})
    costs = costs[-200:]  # qa.md: logger caps at 200 rows
    with open(cost_path, "w", encoding="utf-8") as f:
        json.dump(costs, f, indent=2)
    log(f"  EDL + cost logged: {edl_path.name}")


def redo_scene(chapter_num, scene_num):
    return produce_episode(chapter_num, redo_scene_num=scene_num)

# --- CLI -----------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Anime Pipeline - Episode Producer")
    parser.add_argument("chapter_pos", nargs="?", type=int, help="Chapter number (positional)")
    parser.add_argument("end_pos", nargs="?", type=int, help="End chapter for batch (positional)")
    parser.add_argument("--chapter", type=int, help="Chapter number to produce")
    parser.add_argument("--start", type=int, help="Start chapter for batch")
    parser.add_argument("--end", type=int, help="End chapter for batch")
    parser.add_argument("--platform",
                        choices=["tiktok", "reels", "shorts", "vertical", "youtube", "landscape"],
                        help="Output platform preset (default from config)")
    parser.add_argument("--vertical", action="store_true", help="Shortcut for --platform tiktok")
    parser.add_argument("--redo", nargs=2, type=int, metavar=("CHAPTER", "SCENE"),
                        help="Regenerate one scene and reassemble")
    parser.add_argument("--board", type=int, help="Storyboard contact sheet for chapter")
    parser.add_argument("--check", action="store_true", help="Check services only")
    args = parser.parse_args()

    log("=" * 50)
    log("  ANIME PIPELINE - EPISODE PRODUCER")
    log("=" * 50)

    if args.vertical:
        CONFIG["platform"] = "tiktok"
    elif args.platform:
        CONFIG["platform"] = args.platform

    if args.check:
        check_services()
        return

    if _run_lock_held():
        log("Another render is already running. Aborting (one GPU job at a time).")
        return
    STOP_FILE.unlink(missing_ok=True)

    if args.redo:
        ch, sc = args.redo
        redo_scene(ch, sc)
        return

    if args.board:
        make_contact_sheet(args.board)
        return

    ok, _ = ensure_services(auto_start=True)
    if not ok:
        log("\nStart missing services and run again.")
        sys.exit(1)

    chapter = args.chapter or args.chapter_pos
    start, end = args.start, args.end
    if start is None and args.chapter_pos is not None and args.end_pos is not None:
        start, end = args.chapter_pos, args.end_pos

    if chapter and not (start and end):
        _guarded_produce(chapter)
    elif start and end:
        for ch in range(start, end + 1):
            _guarded_produce(ch)
    else:
        chapters_dir = Path(CONFIG["chapters_dir"])
        chapter_files = sorted(chapters_dir.glob("*.txt"), key=lambda x: x.stem)
        for ch_file in chapter_files:
            match = re.search(r"(\d+)", ch_file.stem)
            if match:
                num = int(match.group(1))
                _guarded_produce(num)


def _guarded_produce(chapter_num):
    """produce_episode with crash-log capture for ALL launch paths (CLI,
    detached, dashboard already has its own). Supervisor's crash-tail
    check picks these up automatically."""
    try:
        return produce_episode(chapter_num)
    except Exception:
        import traceback
        log(f"  [CRASH] chapter {chapter_num}, see render_crash.log")
        try:
            with open(ROOT / "render_crash.log", "a", encoding="utf-8") as f:
                f.write(f"\n=== {chapter_num} "
                        f"{time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
                f.write(traceback.format_exc())
            set_progress("error", 0, 1, "crashed, see render_crash.log")
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()
