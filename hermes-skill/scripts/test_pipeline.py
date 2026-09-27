#!/usr/bin/env python3
"""Quick smoke test for pipeline modules."""
import os
import sys
import json
import tempfile
from pathlib import Path

os.environ.setdefault("SKIP_GENAI", "1")  # keep captioner offline in tests
sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).parent.parent.parent

from pipeline.asset_library import AssetLibrary
from pipeline.task_manager import TaskManager, TaskStatus
from pipeline.script_reviewer import review_script
from pipeline.storyboard import generate_storyboard
from pipeline.project_audit import audit_project
from pipeline.beat_planner import beats_summary
from pipeline.camera_presets import all_presets, build_camera_modifiers
from pipeline import config as ini_config
from pipeline import utils as pipe_utils
from pipeline import captioner as captioner_mod
from pipeline import tokens as token_bucket

print("=== Pipeline Module Tests ===")

# Asset Library
lib = AssetLibrary(ROOT)
chars = lib.load_characters()
print(f"Characters: {len(chars)}")
chapters = lib.load_chapters()
print(f"Chapters: {len(chapters)}")
summary = lib.summary()
print(f"Summary: {summary['total_chapters']} chapters, {summary['chapters_rendered']} rendered, {summary['total_characters']} chars")

# Scenes
if chapters:
    first_ch = min(chapters.keys())
    scenes = lib.load_scenes(first_ch)
    print(f"Scenes for ch{first_ch:03d}: {len(scenes)}")

# Task Manager
tm = TaskManager()
print(f"TaskManager OK (max_concurrent={tm.max_concurrent})")

# Script Reviewer
scenes_file = ROOT / "scenes" / "ch001.json"
if scenes_file.exists():
    scenes = json.loads(scenes_file.read_text("utf-8"))
    result = review_script(scenes, 1)
    print(f"Review ch001: score={result.score}, issues={len(result.issues)}, valid={result.valid}, auto_fixes={len(result.auto_fixes)}")
else:
    print("No ch001.json to review")

# Storyboard
if scenes_file.exists():
    sb = generate_storyboard(1, scenes)
    print(f"Storyboard ch001: {len(sb.shots)} shots, {sb.total_panels} panels, {sb.total_duration_s:.1f}s")

# Project Audit
audit = audit_project(ROOT)
print(f"Audit: {len(audit.findings)} findings, next_chapter={audit.next_chapter}")
for f in audit.findings[:5]:
    print(f"  [{f.level}] {f.message}")

# Beat Planner
if scenes_file.exists():
    beats = beats_summary(scenes)
    print(f"Beats: assignment={len(beats['assignment'])} scenes, gaps={len(beats['gaps'])}")
    scenes = json.loads(scenes_file.read_text("utf-8"))

# Camera Presets
presets = all_presets()
print(f"Camera presets: {len(presets['lenses'])} lenses, {len(presets['focal_lengths'])} focal, {len(presets['apertures'])} apertures")
mod = build_camera_modifiers("classic-anamorphic", "35mm", "f1.4")
assert "anamorphic" in mod and "human-eye" in mod and "shallow" in mod, f"Bad modifier: {mod}"
print(f"Camera modifier: {mod[:80]}...")

# Gallery (just check endpoint logic, no HTTP)
img_dir = ROOT / "images"
stills = sorted(img_dir.glob("ch001_s01_*.png"))
clips = sorted(img_dir.glob("ch001_*an01.mp4"))
print(f"Gallery ch001/s01: {len(stills)} stills, {len(clips)} clips")

# Pins
pins_file = ROOT / "pinned.json"
try:
    data = json.loads(pins_file.read_text("utf-8")) if pins_file.exists() else {}
    print(f"Pins: {sum(len(v) for v in data.values())} total across {len(data)} chapters")
except Exception as e:
    print(f"Pins: load error ({e})")

# INI Config (cascading, defaults without files)
assert ini_config.genai_max_size() == 1024
assert ini_config.genai_default_strength() == 0.5
assert ini_config.get("Nope", "missing", "fallback") == "fallback"
assert ini_config.tokens_enabled() is False  # off by default
print(f"INI config OK (tokens_enabled={ini_config.tokens_enabled()})")

# Utils (SHA1 cache + timestamp save in temp dir)
from PIL import Image
with tempfile.TemporaryDirectory() as td:
    img = Image.new("RGB", (16, 16), "red")
    h1 = pipe_utils.image_sha1(img)
    p1 = pipe_utils.save_image_as_file(img, td)
    p2 = pipe_utils.save_image_as_file(img, td)  # dedup → same path
    assert p1 == p2 and Path(p1).is_file(), "SHA1 dedup failed"
    p3 = pipe_utils.save_image_with_timestamp(img, td, reference=h1[:8])
    assert p3 and Path(p3).is_file() and p3.endswith(".png")
    assert pipe_utils.get_all_local_models(td) == []
print(f"Utils OK (sha1={h1[:8]}...)")

# Captioner (offline: SKIP_GENAI → "" without importing torch)
assert captioner_mod.available() is False
assert captioner_mod.describe_image("nonexistent.png") == ""
print("Captioner OK (offline, returns '')")

# Tokens (disabled → spend always succeeds, no file written)
ok, bal = token_bucket.spend(99)
assert ok, "disabled bucket must allow spend"
st = token_bucket.status()
assert st["enabled"] is False and st["render_cost"] == 1
print(f"Tokens OK (enabled={st['enabled']}, balance={st['balance']})")
# Bucket math against a temp file (no repo pollution)
with tempfile.TemporaryDirectory() as td:
    token_bucket._file = lambda: Path(td) / "tokens.json"
    _orig_enabled = ini_config.tokens_enabled
    ini_config.tokens_enabled = lambda default=False: True
    try:
        assert token_bucket.balance() == 0
        assert token_bucket.grant(5, "test") == 5
        assert token_bucket.spend(2) == (True, 3)
        assert token_bucket.spend(99) == (False, 3)
    finally:
        ini_config.tokens_enabled = _orig_enabled
print("Token bucket math OK (5 - 2 = 3, overdraft refused)")

# Reference selector caption autofill (offline → texts pass through)
from reference_selector import ReferenceImageSelector
sel = ReferenceImageSelector("http://127.0.0.1:8080", "test")
assert sel._autofill_texts(["a.png"], [""]) == [""]
print("Reference selector autofill OK (offline passthrough)")

print("\n=== ALL TESTS PASSED ===")
