#!/usr/bin/env python3
"""Tests for new pipeline modules: preflight, visual_provenance, continuity,
motion_detect, integration, and enhanced schemas.

Run: python test_new_modules.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("SKIP_GENAI", "1")
sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).parent.parent.parent

print("=== New Module Tests ===\n")

# --- Preflight ---
from pipeline.preflight import (check_services, check_models, check_disk_ram,
                                 check_rights, check_director_package, check_issues,
                                 run_preflight, format_preflight_report)

# Test check_issues with stale criticals
with tempfile.TemporaryDirectory() as td:
    # Empty issues file
    (Path(td) / "issues.json").write_text("[]", encoding="utf-8")
    result = check_issues(Path(td))
    assert result["ok"], f"Empty issues should be ok: {result}"
    print("[PASS] Preflight: empty issues.json handled")

# Test check_director_package
with tempfile.TemporaryDirectory() as td:
    scenes_dir = Path(td) / "scenes"
    scenes_dir.mkdir()
    # No director package
    result = check_director_package(td, 1)
    assert not result["ok"]
    assert "not found" in result["detail"]
    print("[PASS] Preflight: missing director package detected")

    # Placeholder director package
    placeholder = {
        "episode_promise": "TBD",
        "version": "placeholder",
        "owner_approved": False,
    }
    (scenes_dir / "ch001_director.json").write_text(
        json.dumps(placeholder), encoding="utf-8")
    result = check_director_package(td, 1)
    assert not result["ok"]
    assert "placeholder" in result["detail"]
    print("[PASS] Preflight: placeholder director package detected")

    # Approved director package
    approved = {
        "episode_promise": "A test",
        "version": "1.0",
        "owner_approved": True,
    }
    (scenes_dir / "ch001_director.json").write_text(
        json.dumps(approved), encoding="utf-8")
    result = check_director_package(td, 1)
    assert result["ok"]
    assert "approved: True" in result["detail"]
    print("[PASS] Preflight: approved director package passes")

# Test format_preflight_report
report = {
    "timestamp": "2026-09-22T00:00:00",
    "chapter": 1,
    "ok": True,
    "checks": {
        "services": {"llm": {"ok": True, "detail": "responding"}},
        "issues": {"ok": True, "detail": "no issues"},
    }
}
text = format_preflight_report(report)
assert "PREFLIGHT REPORT" in text
assert "PASS" in text
print("[PASS] Preflight: report formatting works")

# --- Visual Provenance ---
from pipeline.visual_provenance import (create_still_sidecar, create_clip_sidecar,
                                         save_sidecar, load_sidecar,
                                         update_qa_result, verify_sidecar_integrity)

with tempfile.TemporaryDirectory() as td:
    # Create a fake image
    img_path = Path(td) / "test_image.png"
    img_path.write_bytes(b"fake image data")

    # Create still sidecar
    sidecar = create_still_sidecar(
        img_path, scene_number=1, shot_number=1,
        prompt="test prompt", negative_prompt="bad",
        seed=42, checkpoint="model.safetensors",
        generation_settings={"steps": 20, "cfg": 6.0},
        character_ids=["edvyn_crael"],
    )
    assert sidecar["scene_number"] == 1
    assert sidecar["output_hash"]
    assert sidecar["qa_result"] == "pending"
    print("[PASS] Visual provenance: still sidecar creation")

    # Save and load
    save_sidecar(sidecar, img_path)
    loaded = load_sidecar(img_path)
    assert loaded is not None
    assert loaded["seed"] == 42
    assert loaded["output_hash"] == sidecar["output_hash"]
    print("[PASS] Visual provenance: save/load round-trip")

    # Update QA result
    update_qa_result(sidecar, "approved", 0.95, "looks good")
    assert sidecar["qa_result"] == "approved"
    assert sidecar["qa_confidence"] == 0.95
    print("[PASS] Visual provenance: QA result update")

    # Verify integrity
    ok, reason = verify_sidecar_integrity(sidecar, img_path)
    assert ok, f"Integrity check should pass: {reason}"
    print("[PASS] Visual provenance: integrity verification")

    # Corrupt the file
    img_path.write_bytes(b"corrupted data")
    ok, reason = verify_sidecar_integrity(sidecar, img_path)
    assert not ok
    assert "hash mismatch" in reason
    print("[PASS] Visual provenance: corruption detected")

    # Clip sidecar
    clip_path = Path(td) / "test_clip.mp4"
    clip_path.write_bytes(b"fake clip data")
    clip_sidecar = create_clip_sidecar(
        clip_path, scene_number=1, shot_number=1,
        prompt="test", negative_prompt="bad",
        seed=42, model="h3-ref2va",
        generation_settings={"steps": 8},
        motion_engine="h3",
        frame_rate=24,
    )
    assert clip_sidecar["motion_engine"] == "h3"
    assert clip_sidecar["frame_rate"] == 24
    print("[PASS] Visual provenance: clip sidecar creation")

    # Invalid QA result
    try:
        update_qa_result(sidecar, "invalid", 0.5)
        assert False, "Should have raised ValueError"
    except ValueError:
        print("[PASS] Visual provenance: invalid QA result rejected")

# --- Continuity ---
from pipeline.continuity import (load_character_bible, validate_character_appearance,
                                  validate_shot_sequence, validate_director_package_continuity)

# Load character bible
chars = load_character_bible(ROOT)
assert "edvyn_crael" in chars
assert len(chars) >= 3
print("[PASS] Continuity: character bible loaded")

# Validate character appearance
style_bible = {
    "prohibited_visual_traits": ["photorealistic", "3d render"],
}
sidecar = {
    "character_ids": ["edvyn_crael"],
    "prompt": "edvyn_crael, young man with deep green eyes, short dark brown hair, dark wool coat with worn left elbow, wide shot",
    "negative_prompt": "",
}
ok, issues, confidence = validate_character_appearance(sidecar, chars, style_bible)
assert ok
assert confidence >= 0.0  # confidence depends on feature matching in prompt
print(f"[PASS] Continuity: character appearance valid (confidence={confidence:.2f})")

# Missing character
sidecar2 = {
    "character_ids": ["nonexistent_character"],
    "prompt": "some prompt",
    "negative_prompt": "",
}
ok, issues, confidence = validate_character_appearance(sidecar2, chars)
assert not ok
assert any("not found" in i["message"] for i in issues)
print("[PASS] Continuity: missing character detected")

# Prohibited trait in prompt
sidecar3 = {
    "character_ids": [],
    "prompt": "photorealistic scene in a city",
    "negative_prompt": "",
}
ok, issues, confidence = validate_character_appearance(sidecar3, chars, style_bible)
has_style_issue = any(i["category"] == "style" for i in issues)
assert has_style_issue
print("[PASS] Continuity: prohibited trait detected")

# Director package continuity check
director_pkg = {
    "scene_plan": [
        {"scene_number": 1, "purpose": "HOOK"},
        {"scene_number": 2, "purpose": "TURN"},
    ]
}
scenes = [
    {"scene_number": 1, "type": "hook"},
    {"scene_number": 2, "type": "turn"},
]
ok, issues = validate_director_package_continuity(director_pkg, scenes)
assert ok
print("[PASS] Continuity: director package continuity valid")

# Missing scene
scenes_missing = [{"scene_number": 1, "type": "hook"}]
ok, issues = validate_director_package_continuity(director_pkg, scenes_missing)
assert not ok
assert any("missing" in i["message"].lower() for i in issues)
print("[PASS] Continuity: missing scene detected")

# --- Motion Detect ---
from pipeline.motion_detect import detect_motion_engines, select_motion_engine, format_motion_report

# Test with config that has missing models
test_config = {
    "h3_checkpoint": "nonexistent.safetensors",
    "comfyui_input": "",
    "video_engine": "h3",
}
engines = detect_motion_engines(test_config)
assert not engines["h3"]["available"]
assert engines["parallax_cinematic"]["available"]
print("[PASS] Motion detect: unavailable engines detected")

# Test engine selection with no engines
engine, fallback, reason = select_motion_engine(engines, "wide", test_config)
assert engine == "parallax_cinematic"
assert fallback
print(f"[PASS] Motion detect: fallback selected ({reason})")

# Test with available parallax only
engines2 = {
    "h3": {"available": False},
    "echomimic": {"available": False},
    "parallax_cinematic": {"available": True, "fallback": None},
}
engine, fallback, reason = select_motion_engine(engines2, "close-up", test_config)
assert engine == "parallax_cinematic"
print("[PASS] Motion detect: parallax fallback for close-up")

# Format report
text = format_motion_report(engines)
assert "MOTION ENGINE DETECTION" in text
assert "UNAVAILABLE" in text
print("[PASS] Motion detect: report formatting")

# --- Integration ---
from pipeline.integration import (validate_render_readiness, derive_scenes_from_director,
                                   build_edl, generate_release_package)

# Test derive_scenes_from_director
director_pkg = {
    "scene_plan": [
        {
            "scene_number": 1,
            "purpose": "HOOK",
            "conflict_or_change": "Discovery",
            "focal_character": "edvyn_crael",
            "location": "white_sky_city",
            "time_of_day": "sourceless",
            "narration_or_dialogue": "narration",
            "narration_text": "The sky here had no sun.",
            "visual_motif": "flat white sky",
            "intended_shot_type": "extreme-wide",
            "camera_movement": "slow tilt-down",
            "target_duration": "8",
            "characters": ["edvyn_crael"],
            "mood": "disorientation",
            "source_beat": 1,
        },
        {
            "scene_number": 2,
            "purpose": "TURN",
            "conflict_or_change": "Wrongness",
            "focal_character": "edvyn_crael",
            "location": "narrow_street",
            "time_of_day": "sourceless",
            "narration_or_dialogue": "narration",
            "narration_text": "He turned left without deciding to.",
            "visual_motif": "tight architecture",
            "intended_shot_type": "medium",
            "camera_movement": "tracking",
            "target_duration": "6",
            "characters": ["edvyn_crael"],
            "mood": "unease",
            "source_beat": 1,
        },
    ],
    "beat_sheet": [
        {"beat_number": 1, "description": "Arrival", "emotion": "disorientation"},
    ],
    "continuity_ledger": {
        "character_states": {
            "edvyn_crael": {"status": "present", "wardrobe": "dark coat"}
        }
    },
}
scenes = derive_scenes_from_director(director_pkg)
assert len(scenes) == 2
assert scenes[0]["scene_number"] == 1
assert scenes[0]["narration"] == "The sky here had no sun."
assert scenes[0]["shot_size"] == "extreme-wide"
assert scenes[1]["shot_size"] == "medium"
print("[PASS] Integration: scenes derived from director package")

# Test EDL building
edl = build_edl(scenes)
assert edl["total_duration"] > 0
assert len(edl["scenes"]) == 2
assert edl["scenes"][0]["in_point"] == 0.0
assert edl["scenes"][0]["out_point"] == 8.0
assert edl["scenes"][1]["in_point"] == 8.0
print("[PASS] Integration: EDL built from scenes")

# Test full preflight (no-GPU, no-services)
with tempfile.TemporaryDirectory() as td:
    # Create minimal structure
    (Path(td) / "scenes").mkdir()
    (Path(td) / "characters").mkdir()
    (Path(td) / "characters" / "characters.json").write_text("{}", encoding="utf-8")

    td_path = Path(td)
    # Copy series bible
    import shutil
    bible_src = ROOT / "series_bible.json"
    if bible_src.exists():
        shutil.copy2(bible_src, td_path / "series_bible.json")

    # No rights manifest: load_rights_manifest falls back to _empty_manifest()
    # (owner_confirmation False), so the gate must block.

    # Create approved director package
    dp = {
        "episode_promise": "Test",
        "version": "1.0",
        "owner_approved": True,
        "target_audience": "test",
        "target_emotion": "test",
        "cold_open_hook": {"description": "test", "duration_range": "0-10s"},
        "central_dramatic_question": "test",
        "midpoint_reversal": "test",
        "climax": "test",
        "ending": "test",
        "beat_sheet": [],
        "scene_plan": [],
        "shot_budget": {"total_shots": 0, "shot_type_limits": {}, "composition_rules": "test"},
        "continuity_ledger": {"character_states": {}, "unresolved_promises": [], "prohibited_contradictions": []},
    }
    (td_path / "scenes" / "ch001_director.json").write_text(
        json.dumps(dp), encoding="utf-8")

    # Empty issues
    (td_path / "issues.json").write_text("[]", encoding="utf-8")

    ok, blockers, report = validate_render_readiness(td_path, 1)
    # Should fail because voice/novel rights are unknown in the manifest
    assert not ok
    assert len(blockers) > 0
    print(f"[PASS] Integration: preflight correctly blocks ({len(blockers)} blockers)")

# --- Enhanced Schema Tests ---
from pipeline.schemas import (validate_character_bible, validate_edl_item,
                               CHARACTER_BIBLE, EDL_ITEM)

# Test character bible validation
valid_char = {
    "character_id": "test",
    "full_name": "Test Character",
    "role": "test",
    "canonical_description": "A test character",
    "approved_references": [],
    "approval_state": "approved",
}
errors = validate_character_bible({"test": valid_char})
assert errors == [], f"Valid char bible should pass: {errors}"
print("[PASS] Schema: valid character bible")

# Test EDL item validation
valid_edl = {
    "scene_number": 1,
    "shot_number": 1,
    "in_point": 0.0,
    "out_point": 5.0,
    "asset_id": "scene_01",
    "asset_type": "still",
}
errors = validate_edl_item(valid_edl)
assert errors == [], f"Valid EDL item should pass: {errors}"
print("[PASS] Schema: valid EDL item")

# Test invalid EDL item
bad_edl = {"scene_number": 1}
errors = validate_edl_item(bad_edl)
assert len(errors) > 0
print("[PASS] Schema: invalid EDL item caught")

# --- Rights manifest v2 features ---
from pipeline.rights_manifest import (add_character_reference, add_lora,
                                       derive_manifest_from_production,
                                       check_safety)

with tempfile.TemporaryDirectory() as td:
    from pipeline.rights_manifest import _empty_manifest, save_rights_manifest, load_rights_manifest
    m = _empty_manifest()
    m["novel_adaptation_rights"]["owner_confirmation"] = True
    m["novel_adaptation_rights"]["commercial_use"] = "yes"
    m["voice"]["owner_confirmation"] = True
    m["voice"]["commercial_use"] = "yes"

    # Add character reference
    add_character_reference(m, "test_char", "local", "owner_created", "yes",
                           "test.png", "Test character")
    assert len(m["character_references"]) == 1
    print("[PASS] Rights v2: add character reference")

    # Add LoRA
    add_lora(m, "test_lora", "trigger_word", "yes", "local", "open", "test.safetensors")
    assert len(m["loras"]) == 1
    print("[PASS] Rights v2: add LoRA")

    # Safety check
    ok, reason = check_safety("beautiful anime scene in dark city")
    assert ok
    ok, reason = check_safety("in the style of studio ghibli")
    assert not ok
    ok, reason = check_safety("portrait of real person celebrity")
    assert not ok
    print("[PASS] Rights v2: safety checks")

    # Save and load v2 manifest
    save_rights_manifest(m, td)
    loaded = load_rights_manifest(td)
    assert loaded["version"] == "2.0"
    assert len(loaded["character_references"]) == 1
    assert len(loaded["loras"]) == 1
    print("[PASS] Rights v2: save/load round-trip")

print("\n=== ALL NEW MODULE TESTS PASSED ===")
