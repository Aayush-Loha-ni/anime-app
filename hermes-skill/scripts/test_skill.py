#!/usr/bin/env python3
"""Verify anime pipeline prerequisites (config, dirs, chapters, characters)."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
CONFIG_FILE = Path(__file__).parent / "config.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-services", action="store_true")
    parser.parse_args()

    print("=" * 50)
    print("  ANIME PIPELINE - SKILL TEST")
    print("=" * 50)

    print("Testing configuration...")
    with open(CONFIG_FILE, encoding="utf-8") as f:
        config = json.load(f)
    for key in ("llm_url", "comfyui_url", "tts_url", "output_dir",
                "chapters_dir", "images_dir", "scenes_dir"):
        assert key in config, f"missing config key: {key}"
    print("[OK] Configuration valid")

    print("\nTesting directories...")
    for key in ("chapters_dir", "images_dir", "scenes_dir", "output_dir"):
        p = Path(config[key])
        p.mkdir(parents=True, exist_ok=True)
        print(f"[OK] {key}: {p}")

    print("\nTesting chapter files...")
    chapter_files = sorted(Path(config["chapters_dir"]).glob("*.txt"))
    assert chapter_files, "no chapter files found"
    print(f"[OK] Found {len(chapter_files)} chapter files")
    for cf in chapter_files[:3]:
        print(f"  - {cf.name}")
    if len(chapter_files) > 3:
        print(f"  ... and {len(chapter_files) - 3} more")

    print("\nTesting character bible...")
    with open(config["characters_file"], encoding="utf-8") as f:
        bible = json.load(f)
    n_chars = len(bible.get("characters", {}))
    assert n_chars > 0, "no characters defined"
    print(f"[OK] Character bible: {n_chars} characters")

    print("\n" + "=" * 50)
    print("  ALL TESTS PASSED")
    print("=" * 50)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"[FAIL] {e}")
        sys.exit(1)
