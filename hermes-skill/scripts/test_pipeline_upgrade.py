#!/usr/bin/env python3
"""Tests for pipeline upgrade modules.

Run: python test_pipeline_upgrade.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("SKIP_GENAI", "1")
sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).parent.parent.parent
PIPELINE_DIR = Path(__file__).parent / "pipeline"

print("=== Pipeline Upgrade Tests ===\n")

# --- Schema validation ---
from pipeline.schemas import (validate_dict, validate_director_package,
                               validate_rights_manifest, validate_style_bible,
                               validate_release_report, validate_release_package,
                               DIRECTOR_PACKAGE, RIGHTS_MANIFEST, STYLE_BIBLE)

# Test valid director package (with unresolved_promises key)
valid_dp = {
    "episode_promise": "A shocking discovery changes everything",
    "target_audience": "Adult anime fans",
    "target_emotion": "Suspense",
    "cold_open_hook": {"description": "Man finds box", "duration_range": "0-15s"},
    "central_dramatic_question": "What's in the box?",
    "midpoint_reversal": "The box is empty",
    "climax": "He realizes the truth",
    "ending": "Cliffhanger",
    "beat_sheet": [{"beat_number": 1, "description": "Opening", "source_chapter_ref": "ch1"}],
    "scene_plan": [{"scene_number": 1, "purpose": "HOOK", "conflict_or_change": "Discovery",
                    "focal_character": "Edvyn", "location": "City", "time_of_day": "Dawn",
                    "narration_or_dialogue": "narration", "visual_motif": "fog",
                    "intended_shot_type": "wide", "camera_movement": "push-in",
                    "target_duration": "5"}],
    "shot_budget": {"total_shots": 1, "shot_type_limits": {},
                   "composition_rules": "no dupes"},
    "continuity_ledger": {"character_states": {}, "unresolved_promises": [],
                         "prohibited_contradictions": []},
}
errors = validate_director_package(valid_dp)
assert errors == [], f"Valid DP should pass: {errors}"
print("[PASS] Schema: valid director package")

# Test invalid director package (missing required key)
invalid_dp = {"episode_promise": "test"}
errors = validate_director_package(invalid_dp)
assert len(errors) > 0, "Invalid DP should fail"
assert "target_audience" in errors[0]
print("[PASS] Schema: invalid director package caught")

# Test rights manifest validation
valid_rm = {
    "novel_adaptation_rights": {"asset_id": "novel", "asset_type": "rights",
                                 "source": "owner", "license": "original",
                                 "commercial_use": "yes", "local_path_or_hash": "abc"},
    "image_model_licenses": [],
    "audio_assets": [],
    "entries": [],
}
errors = validate_rights_manifest(valid_rm)
assert errors == [], f"Valid RM should pass: {errors}"
print("[PASS] Schema: valid rights manifest")

# Test style bible validation
valid_sb = {
    "art_direction": "anime", "palette": "dark", "lighting": "moody",
    "lens_language": "cinematic", "aspect_ratio": "16:9",
    "recurring_motifs": ["fog"], "prohibited_visual_traits": ["3d"],
    "negative_prompts": "none",
}
errors = validate_style_bible(valid_sb)
assert errors == [], f"Valid SB should pass: {errors}"
print("[PASS] Schema: valid style bible")

# --- Director Package ---
from pipeline.director_package import save_director_package, load_director_package

with tempfile.TemporaryDirectory() as td:
    # Save and load
    save_director_package(valid_dp, td, 1, force=True)
    loaded = load_director_package(td, 1)
    assert loaded is not None, "Should load saved DP"
    assert loaded["episode_promise"] == valid_dp["episode_promise"]
    print("[PASS] Director package: save/load round-trip")

    # No-overwrite without force
    valid_dp["episode_promise"] = "Modified"
    saved, md_path, wrote = save_director_package(valid_dp, td, 1, force=False)
    reloaded = load_director_package(td, 1)
    assert reloaded["episode_promise"] == "A shocking discovery changes everything"
    print("[PASS] Director package: no-overwrite without force")

    # Force overwrite
    saved, md_path, wrote = save_director_package(valid_dp, td, 1, force=True)
    reloaded = load_director_package(td, 1)
    assert reloaded["episode_promise"] == "Modified"
    print("[PASS] Director package: force overwrite works")

# --- Rights Manifest ---
from pipeline.rights_manifest import (load_rights_manifest, save_rights_manifest,
                                       preflight_rights_gate, add_entry,
                                       add_audio_asset, check_prompt_rights,
                                       populate_initial_manifest, _empty_manifest)

with tempfile.TemporaryDirectory() as td:
    # Empty manifest
    m = _empty_manifest()
    assert m["novel_adaptation_rights"]["owner_confirmation"] is False
    print("[PASS] Rights manifest: empty template")

    # Preflight gate blocks on unconfirmed novel rights
    ok, blockers, warnings = preflight_rights_gate(m)
    assert not ok
    assert any("novel" in b.lower() for b in blockers)
    print("[PASS] Rights manifest: blocks on unconfirmed novel rights")

    # Fail-closed: pending/unknown commercial_use blocks
    m2 = _empty_manifest()
    m2["novel_adaptation_rights"]["owner_confirmation"] = True
    m2["novel_adaptation_rights"]["commercial_use"] = "pending_confirmation"
    ok2, blockers2, _ = preflight_rights_gate(m2)
    assert not ok2, "pending_confirmation must block (fail-closed)"
    print("[PASS] Rights manifest: pending commercial_use blocks")

    # Confirm novel rights AND voice (both required by v2 manifest)
    m["novel_adaptation_rights"]["owner_confirmation"] = True
    m["novel_adaptation_rights"]["commercial_use"] = "yes"
    m["voice"]["owner_confirmation"] = True
    m["voice"]["commercial_use"] = "yes"
    ok, blockers, warnings = preflight_rights_gate(m)
    assert ok, f"Should pass after confirmation: {blockers}"
    print("[PASS] Rights manifest: passes after confirmation")

    # Add entry
    errors = add_entry(m, {
        "asset_id": "test_model", "asset_type": "model",
        "source": "local", "license": "open",
        "commercial_use": "yes", "local_path_or_hash": "test.safetensors"
    })
    assert not errors
    assert len(m["entries"]) == 1
    print("[PASS] Rights manifest: add entry")

    # Add duplicate entry (should update)
    errors = add_entry(m, {
        "asset_id": "test_model", "asset_type": "model",
        "source": "local", "license": "open_v2",
        "commercial_use": "yes", "local_path_or_hash": "test_v2.safetensors"
    })
    assert not errors
    assert len(m["entries"]) == 1
    assert m["entries"][0]["license"] == "open_v2"
    print("[PASS] Rights manifest: update existing entry")

    # Prompt rights check
    ok, reason = check_prompt_rights("beautiful anime scene in a dark city", m)
    assert ok
    ok, reason = check_prompt_rights("in the style of studio ghibli", m)
    assert not ok
    print("[PASS] Rights manifest: prompt imitation check")

    # Save/load round-trip
    save_rights_manifest(m, td)
    loaded = load_rights_manifest(td)
    assert loaded["novel_adaptation_rights"]["owner_confirmation"] is True
    assert len(loaded["entries"]) == 1
    print("[PASS] Rights manifest: save/load round-trip")

# --- Style Bible ---
from pipeline.style_bible import load_style_bible, save_style_bible, _default_bible

with tempfile.TemporaryDirectory() as td:
    bible = _default_bible()
    assert bible["version"] == "1.0"
    assert "prohibited_visual_traits" in bible
    assert len(bible["prohibited_visual_traits"]) > 0
    print("[PASS] Style bible: default template")

    save_style_bible(bible, td)
    loaded = load_style_bible(td)
    assert loaded["version"] == "1.0"
    assert loaded["series_title"] == "Sinner's World"
    print("[PASS] Style bible: save/load round-trip")

# --- Audio Planner ---
from pipeline.audio_planner import generate_audio_plan, save_audio_plan, load_audio_plan

test_scenes = [
    {"scene_number": 1, "shot_size": "wide", "characters": [], "mood": "tense",
     "type": "establishing", "narration": ""},
    {"scene_number": 2, "shot_size": "close-up", "characters": ["edvyn_crael"], "mood": "somber",
     "type": "action", "narration": "He looked at the box"},
]

with tempfile.TemporaryDirectory() as td:
    plan = generate_audio_plan(test_scenes, 1)
    assert len(plan) == 2
    assert plan[0]["scene_number"] == 1
    # Scene 1 has empty narration, so voice_priority is "none"
    assert plan[0]["voice_priority"] == "none"
    assert plan[0]["intended_silence"] is True  # establishing, no narration, no characters
    assert plan[1]["voice_priority"] == "high"  # has narration
    assert plan[0]["emotional_intensity"] >= 0.5  # tense mood
    assert plan[1]["emotional_intensity"] >= 0.3  # somber + close-up boost
    print("[PASS] Audio planner: generate plan")

    save_audio_plan(plan, 1, td)
    loaded = load_audio_plan(1, td)
    assert loaded is not None
    assert len(loaded) == 2
    print("[PASS] Audio planner: save/load round-trip")

# --- Subtitle Generator ---
from pipeline.subtitle_generator import generate_srt, generate_vtt, generate_subtitles

sub_scenes = [
    {"scene_number": 1, "_cap_start": 0.0, "_cap_dur": 5.0,
     "narration": "The city waited in silence", "dialogue": "", "characters": []},
    {"scene_number": 2, "_cap_start": 5.0, "_cap_dur": 4.0,
     "narration": "He looked up", "dialogue": "What did you find?",
     "characters": ["edvyn_crael"]},
]

with tempfile.TemporaryDirectory() as td:
    srt, vtt = generate_subtitles(sub_scenes, 1, td)
    assert srt.exists()
    assert vtt.exists()
    srt_text = srt.read_text(encoding="utf-8")
    assert "1" in srt_text
    assert "The city waited" in srt_text
    vtt_text = vtt.read_text(encoding="utf-8")
    assert "WEBVTT" in vtt_text
    assert "[edvyn_crael]" in vtt_text  # speaker label
    print("[PASS] Subtitle generator: SRT + VTT with speaker labels")

# --- Release Report ---
from pipeline.release_report import create_release_report, save_release_report

test_assembly = {
    "promoted": True,
    "qa_av_sync": {"passed": True, "violations": [], "checked": [{"scene": 1}, {"scene": 2}]},
    "true_peak": {"passed": True, "peak_dbtp": -2.5},
    "streams": {"fps": 24, "width": 1920, "height": 1080, "channels": 2},
    "scenes": [{"clip": "scene_01.mp4"}, {"clip": "scene_02.mp4"}],
    "music_bed": "Dark Fog.mp3",
}

report = create_release_report(1, sub_scenes, test_assembly)
assert report["verdict"] in ("PASS", "PASS_WITH_WARNINGS"), f"Expected PASS, got {report['verdict']}"
assert report["summary"]["blockers"] == 0
print("[PASS] Release report: PASS verdict on clean assembly")

# Test with blockers
bad_assembly = {"promoted": False, "error": "assembly failed"}
report = create_release_report(1, sub_scenes, bad_assembly)
assert report["verdict"] == "NOT_RELEASE_READY"
assert report["summary"]["blockers"] > 0
print("[PASS] Release report: NOT_RELEASE_READY on failed assembly")

# Test A/V sync violation
sync_fail = dict(test_assembly)
sync_fail["qa_av_sync"] = {"passed": False, "violations": [{"scene": 1}]}
report = create_release_report(1, sub_scenes, sync_fail)
assert report["verdict"] == "NOT_RELEASE_READY"
print("[PASS] Release report: blocks on A/V sync failure")

# Test null assembly receipt
report = create_release_report(1, sub_scenes, None)
assert report["verdict"] == "NOT_RELEASE_READY"
assert report["summary"]["blockers"] > 0
print("[PASS] Release report: null receipt handled (no crash)")

with tempfile.TemporaryDirectory() as td:
    path = save_release_report(report, td, 1)
    assert path.exists()
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["verdict"] == "NOT_RELEASE_READY"
    print("[PASS] Release report: save/load round-trip")

# --- Release Package ---
from pipeline.release_package import (generate_metadata, generate_disclosure_checklist,
                                       generate_thumbnail_concepts, build_release_package)

meta = generate_metadata(1, test_scenes)
assert "title_options" in meta
assert len(meta["title_options"]) > 0
assert "description" in meta
assert "chapters" in meta
assert "tags" in meta
print("[PASS] Release package: metadata generation")

disclosure = generate_disclosure_checklist(has_voice_clone=True, has_ai_video=True)
assert disclosure["synthetic_content"] is True
assert disclosure["voice_consent"] is True
print("[PASS] Release package: disclosure checklist")

thumbs = generate_thumbnail_concepts(1, test_scenes)
assert len(thumbs) == 3
assert all("focal_point" in t for t in thumbs)
print("[PASS] Release package: 3 thumbnail concepts")

with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "ch001_youtube.mp4"
    out.write_bytes(b"fake video")
    pkg = build_release_package(1, out, test_scenes)
    assert pkg["chapter"] == 1
    assert pkg["video_sha256"]
    assert pkg["credit_note"]
    pkg_dir = Path(td) / "release_package" / "ch001"
    assert (pkg_dir / "metadata.json").exists()
    assert (pkg_dir / "credit_note.txt").exists()
    print("[PASS] Release package: full build")

# --- Analytics Log ---
from pipeline.analytics_log import load_analytics_log, add_entry as add_analytics, summarize, propose_experiments

with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    entry = add_analytics(root, 1, impressions=1000, ctr=0.05, avg_view_duration=45,
                          completion_rate=0.35, subscribers_gained=2)
    assert entry["chapter"] == 1
    log = load_analytics_log(root)
    assert len(log) == 1
    print("[PASS] Analytics log: add entry")

    summary = summarize(log)
    assert summary["entries"] == 1
    assert summary["avg_impressions"] == 1000
    print("[PASS] Analytics log: summarize")

    # Test experiment proposals
    for i in range(5):
        add_analytics(root, i + 2, impressions=1000, ctr=0.02, avg_view_duration=20,
                      completion_rate=0.2)
    log = load_analytics_log(root)
    proposals = propose_experiments(log)
    assert len(proposals) > 0
    assert any("CTR" in p or "completion" in p or "hook" in p for p in proposals)
    print("[PASS] Analytics log: experiment proposals")

# --- Migration ---
from pipeline.migrate import init_pipeline, migrate_chapter

with tempfile.TemporaryDirectory() as td:
    created = init_pipeline(td)
    assert len(created) > 0
    assert (Path(td) / "series_bible.json").exists()
    assert (Path(td) / "rights_manifest.json").exists()
    assert (Path(td) / "analytics_learning_log.json").exists()
    print("[PASS] Migration: init creates all artifacts")

    # No-overwrite
    created2 = init_pipeline(td)
    assert len(created2) == 0
    print("[PASS] Migration: no-overwrite on second run")

    created3 = migrate_chapter(1, td)
    assert (Path(td) / "scenes" / "ch001_director.json").exists()
    assert (Path(td) / "scenes" / "ch001_audio_plan.json").exists()
    print("[PASS] Migration: chapter-specific artifacts")

# --- Strict schema + new guards ---
from pipeline.schemas import validate_dict, validate_audio_plan, DIRECTOR_PACKAGE
typo_dp = dict(valid_dp)
typo_dp["unresolved_promts"] = True
strict_errors = validate_dict(typo_dp, DIRECTOR_PACKAGE, "director_package")
assert any("unexpected key" in e for e in strict_errors), "typos must be rejected"
print("[PASS] Schema: unknown keys rejected")

bad_entry = {"asset_id": "x"}
entry_errors = add_entry(m, bad_entry)
assert entry_errors, "invalid rights entry must be rejected directly"
print("[PASS] Rights manifest: add_entry rejects invalid directly")

good_plan = generate_audio_plan(test_scenes, 1)
assert validate_audio_plan(good_plan) == []
bad_plan = [{"scene_number": 1}]
assert validate_audio_plan(bad_plan), "incomplete audio item must fail"
print("[PASS] Schema: validate_audio_plan")

# Mood-aware music: tense scene should prefer dark/fog track over round-robin
mood_scenes = [
    {"scene_number": 1, "mood": "tense", "shot_size": "wide", "characters": [], "type": "", "narration": "x"},
    {"scene_number": 2, "mood": "hopeful", "shot_size": "wide", "characters": [], "type": "", "narration": "x"},
]
import tempfile as _tf, os as _os
with _tf.TemporaryDirectory() as md:
    Path(md, "Dark Fog.mp3").write_bytes(b"a")
    Path(md, "Resolution Dawn.mp3").write_bytes(b"b")
    mp = generate_audio_plan(mood_scenes, 1, music_dir=md)
    assert "Dark Fog" in mp[0]["music_cue"], f"tense should pick Dark Fog, got {mp[0]['music_cue']}"
    assert "Resolution" in mp[1]["music_cue"], f"hopeful should pick Resolution, got {mp[1]['music_cue']}"
print("[PASS] Audio planner: mood-aware music selection")

# Subtitles without timing must not overlap at 0.0s
no_time = [
    {"scene_number": 1, "narration": "First line here", "dialogue": "", "characters": []},
    {"scene_number": 2, "narration": "Second line here", "dialogue": "", "characters": []},
]
with _tf.TemporaryDirectory() as sd:
    srt_p, vtt_p = generate_subtitles(no_time, 99, sd)
    txt = srt_p.read_text(encoding="utf-8")
    assert txt.count("-->") == 2
    # second cue must start after first ends
    def _to_ms(ts):
        ts = ts.replace(".", ",")
        h, m, rest = ts.split(":")
        s, ms = rest.split(",")
        return (int(h)*3600+int(m)*60+int(s))*1000+int(ms)
    starts, ends = [], []
    for line in txt.splitlines():
        if "-->" in line:
            a, b = [t.strip() for t in line.split("-->")]
            starts.append(_to_ms(a)); ends.append(_to_ms(b))
    assert starts[1] >= ends[0], f"overlapping subtitles: {starts} {ends}"
print("[PASS] Subtitle generator: sequential non-overlapping timing")

# Clip check: empty-dict slots must not count as coverage
empty_receipt = dict(test_assembly)
empty_receipt["scenes"] = [{}, {}]
rep = create_release_report(1, sub_scenes, empty_receipt)
assert any("clip coverage" in c["message"].lower() or "clip" in c["message"].lower()
           for c in rep["issues"] if c["severity"] == "REVIEW"), "empty slots must lower coverage"
print("[PASS] Release report: empty clip slots detected")

# --- Config fix verification ---
from pipeline import config as ini_config
import json as _json
config_path = Path(__file__).parent / "config.json"
if config_path.exists():
    cfg = _json.loads(config_path.read_text(encoding="utf-8"))
    assert cfg.get("voice_speed") == 1.0, f"voice_speed should be 1.0, got {cfg.get('voice_speed')}"
    print("[PASS] Config: voice_speed fixed to 1.0")

print("\n=== ALL UPGRADE TESTS PASSED ===")
