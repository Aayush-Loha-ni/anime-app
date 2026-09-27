#!/usr/bin/env python3
"""Motion dependency detector — checks available motion engines.

Detects H3 Ref2VA int8 and EchoMimic availability and routes to verified
fallbacks. Reports unavailable dependencies truthfully.
"""

import json
import os
from pathlib import Path


def _model_roots():
    home = os.path.expanduser("~")
    return [Path(home) / "AppData" / "Local" / "Comfy-Desktop" / "ComfyUI-Shared" / "models",
            Path(home) / "AppData" / "Local" / "Comfy-Desktop" / "ComfyUI-Installs" / "Sinner's World" / "ComfyUI" / "models"]


def detect_motion_engines(config, root=None):
    """Detect which motion engines are actually available.

    Returns dict of engine -> {available, detail, fallback}.
    """
    from pathlib import Path as _P
    root = _P(root) if root else _P(__file__).parent.parent.parent.parent
    engines = {}

    # Wan/LTX — REMOVED (H3 is the sole motion engine 2026-09-25).
    engines["wan"] = {
        "available": False,
        "detail": "Wan removed from pipeline (H3 is the motion engine)",
        "fallback": "h3",
        "engine_type": "video_generation",
    }
    engines["ltx"] = {
        "available": False,
        "detail": "LTX removed from pipeline (H3 is the motion engine)",
        "fallback": "h3",
        "engine_type": "video_generation",
    }

    # H3 Ref2VA (sole motion engine 2026-09-25)
    h3_checkpoint = config.get("h3_checkpoint", "")
    h3_available = False
    if h3_checkpoint:
        for _mr in _model_roots():
            if not _mr.exists():
                continue
            if (_mr / "diffusion_models" / h3_checkpoint).exists() or \
                    list(_mr.rglob(f"*{h3_checkpoint}*")):
                h3_available = True
                break
        if not h3_available and Path(h3_checkpoint).exists():
            h3_available = True

    engines["h3"] = {
        "available": h3_available,
        "detail": f"H3 Ref2VA int8: {'found' if h3_available else 'checkpoint not found'}",
        "fallback": "parallax_cinematic",
        "engine_type": "video_generation",
    }

    # EchoMimic
    echo_available = False
    echo_dir = root / "_models" / "echomimic_v2"
    if echo_dir.exists():
        onnx_files = list(echo_dir.glob("*.onnx"))
        echo_available = len(onnx_files) > 0
    engines["echomimic"] = {
        "available": echo_available,
        "detail": f"EchoMimic: {'found' if echo_available else 'not installed (deleted 2026-09-11)'}",
        "fallback": "skip_lipsync",
        "engine_type": "lip_sync",
    }

    # Parallax/Cinematic (always available as fallback)
    engines["parallax_cinematic"] = {
        "available": True,
        "detail": "Parallax/cinematic motion: always available (built-in)",
        "fallback": None,
        "engine_type": "motion_fallback",
    }

    return engines


def select_motion_engine(engines, shot_type, config):
    """Select the best available motion engine for a given shot type.

    Returns (engine_name, fallback_used, reason).
    """
    preferred = config.get("video_engine", "h3")

    # Wide/establishing shots: H3 Ref2VA (sole engine)
    if shot_type in ("wide", "extreme-wide"):
        if engines.get("h3", {}).get("available"):
            return "h3", False, "wide shot → H3 Ref2VA"
        else:
            return "parallax_cinematic", True, "H3 unavailable, parallax fallback"

    # Close-ups prefer H3 or parallax
    if shot_type in ("close-up", "extreme-close-up"):
        if engines.get("h3", {}).get("available"):
            return "h3", False, "close-up → H3 preferred"
        else:
            return "parallax_cinematic", True, "No video engines available, parallax fallback"

    # Default: use configured engine
    if engines.get(preferred, {}).get("available"):
        return preferred, False, f"default → {preferred}"
    else:
        # Fallback chain
        for fallback in ("h3", "parallax_cinematic"):
            if engines.get(fallback, {}).get("available"):
                return fallback, True, f"{preferred} unavailable, {fallback} fallback"
        return "parallax_cinematic", True, "All engines unavailable, parallax fallback"


def format_motion_report(engines):
    """Format motion engine detection as human-readable text."""
    lines = ["=== MOTION ENGINE DETECTION ==="]
    for name, info in engines.items():
        status = "AVAILABLE" if info["available"] else "UNAVAILABLE"
        lines.append(f"  [{status}] {name}: {info['detail']}")
        if info.get("fallback"):
            lines.append(f"    Fallback: {info['fallback']}")
    return "\n".join(lines)
