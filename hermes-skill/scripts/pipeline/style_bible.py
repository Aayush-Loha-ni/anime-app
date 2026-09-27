#!/usr/bin/env python3
"""Style Bible — canonical art direction for the series.

A versioned production asset defining the visual identity.
"""

import json
import time
from pathlib import Path


def load_style_bible(root):
    """Load series_bible.json from project root. Returns dict or default."""
    p = Path(root) / "series_bible.json"
    if not p.exists():
        return _default_bible()
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return _default_bible()


def save_style_bible(bible, root):
    """Save series_bible.json."""
    p = Path(root) / "series_bible.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    bible["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(bible, f, indent=2, ensure_ascii=False)


def _default_bible():
    return {
        "version": "1.0",
        "series_title": "Sinner's World",
        "art_direction": {
            "line_weight": "medium-weight ink lines with natural variation",
            "cel_shading": "two-tone hard-edged cel shadows, flat restrained local colors",
            "rendering_style": "2D anime, hand-drawn linework, never 3D/CGI/photorealistic",
            "detail_level": "high detail on faces and eyes, medium on bodies, painterly backgrounds",
        },
        "palette": {
            "primary": "jewel tones, muted and restrained",
            "backgrounds": "dark gothic Victorian, fog-laden, gas-lit",
            "sky": "flat uniform white (no sun source, light from everywhere and nowhere)",
            "avoid": ["bright cheerful pastels", "neon", "over-saturated digital colors"],
        },
        "lighting": {
            "key": "motivated key light with rim lighting",
            "shadows": "hard-edged shadow shapes, deep blacks",
            "atmosphere": "fog, candlelight warmth against cold",
            "reference": "light from everywhere and nowhere (white-sky city)",
        },
        "lens_language": {
            "aspect_ratio": "16:9 (1920x1080)",
            "depth_of_field": "selective focus, film grain",
            "composition": "readable silhouette, clear face and costume boundaries",
        },
        "recurring_motifs": [
            "flat white sky with no sun",
            "gas lamps unlit",
            "cobblestone with no shadows",
            "black canal reflecting white sky",
            "soot-darkened cornices",
            "worn practical clothing",
        ],
        "prohibited_visual_traits": [
            "photorealistic skin or textures",
            "3D render / CGI / Pixar / Disney look",
            "volumetric 3D shadows",
            "oily skin, subsurface scattering",
            "modern clothing or technology",
            "bright cheerful palette",
            "multiple views / collage / expression sheet in scene stills",
            "torso-only close-ups / waist-up crops without face",
        ],
        "negative_prompts": (
            "photorealistic, live action, 3d render, cgi, unreal engine, blender, "
            "pixar, disney, western cartoon, oily skin, subsurface scattering, "
            "volumetric 3d shadows, realistic skin texture, 3d ai puppet, "
            "modern glossy cgi, over-saturated digital colors"
        ),
        "character_design_rules": {
            "face": "detailed eyes, sharp pronounced facial structure, defined jawline",
            "consistency": "sheet anchor for identity, LoRA for main cast",
            "fringe_doctrine": "messy parted-left hair is on-model, never iterate sheets for faces",
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "last_updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
