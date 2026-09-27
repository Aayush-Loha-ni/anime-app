#!/usr/bin/env python3
"""Visual provenance — immutable sidecar manifests for stills and clips.

Every accepted still/clip writes a sidecar manifest with full production metadata:
prompt, negative prompt, seed, model/LoRA/version/reference hashes, output hash,
scene/shot ID, QA outcome, and director-package version.
"""

import hashlib
import json
import time
from pathlib import Path


def _file_hash(path):
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return ""


def create_still_sidecar(image_path, scene_number, shot_number, prompt, negative_prompt,
                         seed, checkpoint, generation_settings, loras=None,
                         reference_image_hashes=None, character_ids=None,
                         director_package_version="", character_bible_version="",
                         output_hash=None, dimensions=None):
    """Create an immutable sidecar manifest for a generated still.

    Returns the sidecar dict.
    """
    if output_hash is None and Path(image_path).exists():
        output_hash = _file_hash(image_path)

    sidecar = {
        "asset_type": "still",
        "scene_number": scene_number,
        "shot_number": shot_number,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "seed": seed,
        "checkpoint": checkpoint,
        "generation_settings": generation_settings,
        "loras": loras or [],
        "reference_image_hashes": reference_image_hashes or [],
        "character_ids": character_ids or [],
        "output_path": str(image_path),
        "output_hash": output_hash,
        "dimensions": dimensions,
        "director_package_version": director_package_version,
        "character_bible_version": character_bible_version,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "qa_result": "pending",
        "qa_confidence": 0.0,
        "qa_notes": "",
    }
    return sidecar


def create_clip_sidecar(clip_path, scene_number, shot_number, prompt, negative_prompt,
                        seed, model, generation_settings, loras=None,
                        reference_image_hashes=None, character_ids=None,
                        director_package_version="", character_bible_version="",
                        output_hash=None, dimensions=None, frame_rate=None,
                        motion_engine="", motion_fallback_used=False):
    """Create an immutable sidecar manifest for a generated clip.

    Returns the sidecar dict.
    """
    if output_hash is None and Path(clip_path).exists():
        output_hash = _file_hash(clip_path)

    sidecar = {
        "asset_type": "clip",
        "scene_number": scene_number,
        "shot_number": shot_number,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "seed": seed,
        "checkpoint": model,
        "generation_settings": generation_settings,
        "loras": loras or [],
        "reference_image_hashes": reference_image_hashes or [],
        "character_ids": character_ids or [],
        "output_path": str(clip_path),
        "output_hash": output_hash,
        "dimensions": dimensions,
        "frame_rate": frame_rate,
        "motion_engine": motion_engine,
        "motion_fallback_used": motion_fallback_used,
        "director_package_version": director_package_version,
        "character_bible_version": character_bible_version,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "qa_result": "pending",
        "qa_confidence": 0.0,
        "qa_notes": "",
    }
    return sidecar


def save_sidecar(sidecar, output_path):
    """Save sidecar manifest as .sidecar.json next to the asset."""
    p = Path(output_path)
    sidecar_path = p.with_suffix(p.suffix + ".sidecar.json")
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sidecar_path, "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=2, ensure_ascii=False)
    return sidecar_path


def load_sidecar(asset_path):
    """Load sidecar for an asset. Returns dict or None."""
    p = Path(asset_path)
    sidecar_path = p.with_suffix(p.suffix + ".sidecar.json")
    if not sidecar_path.exists():
        return None
    try:
        return json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def update_qa_result(sidecar, result, confidence, notes=""):
    """Update QA result in a sidecar. Returns the updated sidecar."""
    valid_results = ("approved", "needs_human_review", "rejected", "pending")
    if result not in valid_results:
        raise ValueError(f"Invalid QA result: {result}. Must be one of {valid_results}")
    sidecar["qa_result"] = result
    sidecar["qa_confidence"] = confidence
    sidecar["qa_notes"] = notes
    return sidecar


def verify_sidecar_integrity(sidecar, asset_path):
    """Verify sidecar output hash matches the actual file.

    Returns (ok, reason).
    """
    if not sidecar.get("output_hash"):
        return False, "no output hash in sidecar"
    actual_hash = _file_hash(asset_path)
    if actual_hash != sidecar["output_hash"]:
        return False, f"hash mismatch: sidecar={sidecar['output_hash'][:16]}... actual={actual_hash[:16]}..."
    return True, "hash verified"
