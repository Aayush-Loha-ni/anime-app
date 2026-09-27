#!/usr/bin/env python3
"""Pipeline integration — ties all upgrade modules into the render flow.

This module orchestrates:
1. Preflight health checks
2. Director package validation and approval
3. Rights manifest verification
4. Scene derivation from director package
5. Audio plan generation tied to actual assets
6. Visual provenance sidecar creation
7. Continuity validation
8. Caption generation from final audio
9. Release report creation
10. Upload package assembly

The director package is the source of truth. Scenes, shots, prompts, timing,
and EDL are all derived from it, not independently generated.
"""

import json
import time
from pathlib import Path


def validate_render_readiness(root, chapter_num, config=None):
    """Master preflight: validates everything before any GPU work.

    Returns (ok, blockers, report_dict).
    """
    root = Path(root)
    blockers = []
    warnings = []
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "chapter": chapter_num,
        "checks": {},
    }

    # 1. Check issues.json for unresolved criticals
    from pipeline.preflight import check_issues
    issues = check_issues(root)
    report["checks"]["issues"] = issues
    if not issues.get("ok"):
        blockers.append(f"Unresolved critical issues: {issues.get('detail')}")

    # 2. Check services
    if config:
        from pipeline.preflight import check_services
        services = check_services(config)
        report["checks"]["services"] = services
        for svc, info in services.items():
            if not info.get("ok"):
                blockers.append(f"Service '{svc}' is down: {info.get('detail')}")

    # 3. Check director package
    from pipeline.director_package import load_director_package
    from pipeline.schemas import validate_director_package
    pkg = load_director_package(root / "scenes", chapter_num)
    if pkg is None:
        report["checks"]["director_package"] = {"ok": False, "detail": "not found"}
        blockers.append(f"Director package ch{chapter_num:03d} not found")
    elif pkg.get("version") == "placeholder":
        report["checks"]["director_package"] = {"ok": False, "detail": "placeholder"}
        blockers.append(f"Director package ch{chapter_num:03d} is placeholder — generate real content")
    else:
        schema_errors = validate_director_package(pkg)
        approved = pkg.get("owner_approved", False)
        report["checks"]["director_package"] = {
            "ok": approved and not schema_errors,
            "detail": f"version {pkg.get('version', '?')}, approved: {approved}, "
                      f"schema errors: {len(schema_errors)}"
        }
        if schema_errors:
            blockers.extend([f"Director package schema error: {e}" for e in schema_errors])
        if not approved:
            blockers.append(f"Director package ch{chapter_num:03d} not owner-approved")

    # 4. Check rights
    from pipeline.rights_manifest import load_rights_manifest, preflight_rights_gate
    manifest = load_rights_manifest(root)
    ok, rights_blockers, rights_warnings = preflight_rights_gate(manifest)
    report["checks"]["rights"] = {
        "ok": ok,
        "detail": f"{len(rights_blockers)} blockers, {len(rights_warnings)} warnings",
    }
    blockers.extend(rights_blockers)
    warnings.extend(rights_warnings)

    # 5. Check series bible exists
    bible_path = root / "series_bible.json"
    report["checks"]["series_bible"] = {
        "ok": bible_path.exists(),
        "detail": "exists" if bible_path.exists() else "missing"
    }
    if not bible_path.exists():
        blockers.append("Series bible (series_bible.json) not found")

    # 6. Check character bible
    chars_path = root / "characters" / "characters.json"
    report["checks"]["character_bible"] = {
        "ok": chars_path.exists(),
        "detail": "exists" if chars_path.exists() else "missing"
    }
    if not chars_path.exists():
        blockers.append("Character bible (characters/characters.json) not found")

    overall_ok = len(blockers) == 0
    report["ok"] = overall_ok
    report["blockers"] = blockers
    report["warnings"] = warnings

    return overall_ok, blockers, report


def derive_scenes_from_director(director_pkg, chapter_text="", max_duration=90):
    """Derive scene JSON from an approved director package.

    The director package drives everything. This function converts the
    creative decisions into production-ready scene data.

    Returns list of scene dicts.
    """
    scenes = []
    scene_plan = director_pkg.get("scene_plan", [])
    beat_sheet = director_pkg.get("beat_sheet", [])
    continuity = director_pkg.get("continuity_ledger", {})
    char_states = continuity.get("character_states", {})

    for plan in scene_plan:
        num = plan.get("scene_number", 0)
        purpose = plan.get("purpose", "TURN")
        focal = plan.get("focal_character", "")
        location = plan.get("location", "")
        shot_type = plan.get("intended_shot_type", "medium")
        camera = plan.get("camera_movement", "static")
        try:
            duration = float(str(plan.get("target_duration", "5")).rstrip("s"))
        except (ValueError, TypeError):
            duration = 5.0
        mood = plan.get("mood", "neutral")
        motif = plan.get("visual_motif", "")
        narration = plan.get("narration_text", "")
        characters = plan.get("characters", [])
        source_beat = plan.get("source_beat", 0)

        # Find the beat for additional context
        beat = next((b for b in beat_sheet if b.get("beat_number") == source_beat), {})
        beat_desc = beat.get("description", "")
        beat_emotion = beat.get("emotion", mood)

        # Build image prompt from director decisions
        prompt_parts = []
        if focal and focal in char_states:
            char_state = char_states[focal]
            # Use character's prompt_tags from bible if available
            prompt_parts.append(f"{focal.replace('_', ' ')}")
        elif characters:
            prompt_parts.append(", ".join(c.replace("_", " ") for c in characters))
        else:
            prompt_parts.append("environment")

        prompt_parts.append(location.replace("_", " "))
        prompt_parts.append(shot_type)
        prompt_parts.append(f"camera {camera}")
        prompt_parts.append(motif)
        prompt_parts.append(f"mood: {beat_emotion or mood}")

        image_prompt = ", ".join(prompt_parts)

        # Determine shot_size from intended_shot_type
        shot_size_map = {
            "extreme-wide": "extreme-wide",
            "wide": "wide",
            "medium": "medium",
            "close-up": "close-up",
            "extreme-close-up": "extreme-close-up",
            "insert": "insert",
        }
        shot_size = shot_size_map.get(shot_type, "medium")

        # Determine angle from camera movement
        angle = "eye-level"
        if "tilt-down" in camera or "pull-out" in camera:
            angle = "high-angle"
        elif "tilt-up" in camera or "push-in" in camera:
            angle = "low-angle"

        scene = {
            "scene_number": num,
            "type": purpose.lower(),
            "characters": characters,
            "narration": narration,
            "dialogue": "",
            "image_prompt": image_prompt,
            "animation_hint": "static" if camera == "static" else "cinematic",
            "shot_size": shot_size,
            "angle": angle,
            "camera_move": camera,
            "mood": beat_emotion or mood,
            "stages": [
                {"character": c, "stage": "default", "tags": []}
                for c in characters
            ],
            "text_overlay": "",
            "hook_type": "",
            "target_duration": str(duration),
            "_source_beat": source_beat,
            "_director_purpose": purpose,
            "_visual_motif": motif,
        }
        scenes.append(scene)

    return scenes


def build_edl(scenes, audio_plan=None, sidecars=None):
    """Build an Edit Decision List from scenes and production data.

    Returns EDL dict with in/out points, transitions, and asset references.
    """
    if not scenes:
        return {
            "chapter": 0,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "total_duration": 0.0,
            "scenes": [],
        }

    edl = {
        "chapter": scenes[0].get("scene_number", 1) if scenes else 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_duration": 0.0,
        "scenes": [],
    }

    cursor = 0.0
    for i, scene in enumerate(scenes):
        num = scene.get("scene_number", i + 1)
        dur = 5.0
        for key in ("_cap_dur", "_dur", "target_duration"):
            try:
                val = scene.get(key)
                if val is not None:
                    dur = float(val)
                    if dur > 0:
                        break
            except (ValueError, TypeError):
                pass

        entry = {
            "scene_number": num,
            "shot_number": 1,
            "in_point": round(cursor, 3),
            "out_point": round(cursor + dur, 3),
            "duration": round(dur, 3),
            "asset_id": f"scene_{num:02d}",
            "asset_type": "still" if scene.get("animation_hint") == "static" else "clip",
            "transition": "cut",
            "narration_path": None,
            "music_path": None,
            "sfx_path": None,
            "caption_text": scene.get("narration", ""),
            "fallback_used": False,
        }

        # Link audio plan
        if audio_plan:
            audio_entry = next(
                (a for a in audio_plan if a.get("scene_number") == num), None
            )
            if audio_entry:
                entry["music_path"] = audio_entry.get("music_cue", "none")
                entry["sfx_path"] = audio_entry.get("sfx_cue", "none")

        # Link sidecar
        if sidecars:
            sidecar_key = f"scene_{num:02d}"
            if sidecar_key in sidecars:
                entry["sidecar_path"] = sidecars[sidecar_key]

        edl["scenes"].append(entry)
        cursor += dur

    edl["total_duration"] = round(cursor, 3)
    return edl


def generate_release_package(chapter_num, video_path, scenes, director_package,
                             rights_manifest, audio_plan, edl,
                             srt_path=None, vtt_path=None, output_root=None):
    """Generate the complete release package with all required artifacts.

    Returns the package dict.
    """
    from pipeline.release_report import create_release_report
    from pipeline.release_package import build_release_package
    from pipeline.subtitle_generator import generate_subtitles
    import hashlib

    output_root = Path(output_root) if output_root else Path(video_path).parent

    # Create release report
    assembly_receipt = {
        "promoted": Path(video_path).exists(),
        "scenes": [{"clip": f"scene_{s.get('scene_number', 0):02d}"} for s in scenes],
        "music_bed": audio_plan[0].get("music_cue", "none") if audio_plan else "none",
        "streams": {"fps": 24, "width": 1920, "height": 1080, "channels": 2},
    }

    report = create_release_report(
        chapter_num, scenes, assembly_receipt,
        rights_manifest=rights_manifest, audio_plan=audio_plan
    )

    # Generate subtitles if not provided
    if not srt_path or not vtt_path:
        srt_path, vtt_path = generate_subtitles(
            scenes, chapter_num, output_root / "videos"
        )

    # Build release package
    pkg = build_release_package(
        chapter_num, Path(video_path), scenes,
        director_package=director_package,
        release_report=report,
        rights_manifest=rights_manifest,
        srt_path=srt_path,
        vtt_path=vtt_path,
    )

    # Add EDL to package
    pkg_dir = output_root / "release_package" / f"ch{chapter_num:03d}"
    (pkg_dir / "edl.json").write_text(
        json.dumps(edl, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Verify MP4 copy if it exists
    pkg_mp4 = pkg_dir / f"ch{chapter_num:03d}_youtube.mp4"
    if pkg_mp4.exists():
        actual_hash = hashlib.sha256()
        with open(pkg_mp4, "rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                actual_hash.update(block)
        actual_hex = actual_hash.hexdigest()
        if actual_hex != pkg.get("video_sha256", ""):
            pkg["video_sha256"] = actual_hex
            (pkg_dir / "package.json").write_text(
                json.dumps(pkg, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    return pkg
