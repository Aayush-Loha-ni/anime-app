#!/usr/bin/env python3
"""Migration / init command — creates missing pipeline artifacts.

Non-destructive: never overwrites existing curated files.
"""

import json
import time
from pathlib import Path


def init_pipeline(root, config=None):
    """Create all missing pipeline artifacts. Returns list of created paths."""
    root = Path(root)
    created = []

    # Series bible
    bible_path = root / "series_bible.json"
    if not bible_path.exists():
        from pipeline.style_bible import _default_bible, save_style_bible
        save_style_bible(_default_bible(), root)
        created.append(str(bible_path))

    # Rights manifest
    rights_path = root / "rights_manifest.json"
    if not rights_path.exists():
        from pipeline.rights_manifest import populate_initial_manifest
        if config:
            populate_initial_manifest(root, config)
        else:
            from pipeline.rights_manifest import _empty_manifest, save_rights_manifest
            save_rights_manifest(_empty_manifest(), root)
        created.append(str(rights_path))

    # Analytics log
    analytics_path = root / "analytics_learning_log.json"
    if not analytics_path.exists():
        analytics_path.write_text("[]", encoding="utf-8")
        created.append(str(analytics_path))

    # Ensure directories exist
    for d in ["scenes", "release_package"]:
        p = root / d
        if not p.exists():
            p.mkdir(parents=True, exist_ok=True)
            created.append(str(p))

    return created


def migrate_chapter(chapter_num, root, config=None):
    """Create missing artifacts for a specific chapter. Returns list of created paths."""
    root = Path(root)
    created = []

    # Director's package (placeholder — user generates via LLM)
    dp_path = root / "scenes" / f"ch{chapter_num:03d}_director.json"
    if not dp_path.exists():
        placeholder = {
            "episode_number": chapter_num,
            "episode_promise": "TBD — generate with director_package.generate_director_package()",
            "target_audience": "TBD",
            "target_emotion": "TBD",
            "cold_open_hook": {"description": "TBD", "duration_range": "0-15s"},
            "central_dramatic_question": "TBD",
            "midpoint_reversal": "TBD",
            "climax": "TBD",
            "ending": "TBD",
            "beat_sheet": [],
            "scene_plan": [],
            "shot_budget": {"total_shots": 0, "shot_type_limits": {},
                           "composition_rules": "no consecutive duplicates"},
            "continuity_ledger": {"character_states": {},
                                 "unresolved_promises": [],
                                 "prohibited_contradictions": []},
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "version": "placeholder",
        }
        dp_path.write_text(json.dumps(placeholder, indent=2), encoding="utf-8")
        created.append(str(dp_path))

    # Audio plan (placeholder)
    ap_path = root / "scenes" / f"ch{chapter_num:03d}_audio_plan.json"
    if not ap_path.exists():
        ap_path.write_text("[]", encoding="utf-8")
        created.append(str(ap_path))

    return created


if __name__ == "__main__":
    import sys
    root = Path(__file__).parent.parent.parent
    print(f"Initializing pipeline at {root}...")
    created = init_pipeline(root)
    for p in created:
        print(f"  Created: {p}")
    if not created:
        print("  All artifacts already exist.")
    print("Done.")
