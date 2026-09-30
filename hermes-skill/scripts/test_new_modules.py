#!/usr/bin/env python3
"""Tests for pipeline modules: preflight, enhanced schemas, rights manifest v2.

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
