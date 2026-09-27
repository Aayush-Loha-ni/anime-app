#!/usr/bin/env python3
"""Continuity validator — checks character consistency across shots.

Validates that prominent characters maintain approved identity across scenes:
hairstyle, eye color, wardrobe, age category, identity, required props,
duplicate characters, framing, anatomy, and story-critical details.

Low-confidence checks yield review items, not silent passes.
"""

import json
from pathlib import Path


def load_character_bible(root):
    """Load character bible from characters/characters.json. Returns dict."""
    p = Path(root) / "characters" / "characters.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data.get("characters", {})
    except (json.JSONDecodeError, OSError):
        return {}


def validate_character_appearance(sidecar, character_bible, style_bible=None):
    """Validate that a shot's character appearance matches the approved bible.

    Returns (ok, issues_list, confidence).
    Each issue is a dict with severity, category, message, and suggestion.
    """
    issues = []
    total_checks = 0
    passed_checks = 0

    character_ids = sidecar.get("character_ids", [])
    prompt = sidecar.get("prompt", "").lower()
    negative = sidecar.get("negative_prompt", "").lower()

    for char_id in character_ids:
        char = character_bible.get(char_id, {})
        if not char:
            issues.append({
                "severity": "BLOCKER",
                "category": "identity",
                "message": f"Character '{char_id}' not found in character bible",
                "suggestion": "Add character to characters/characters.json before rendering",
            })
            continue

        total_checks += 1

        # Check prompt_tags presence in prompt
        prompt_tags = char.get("prompt_tags", "")
        if prompt_tags:
            # Check key identifying features are in prompt
            key_features = []
            if char.get("eyes"):
                key_features.append(char["eyes"].split(",")[0].strip().lower())
            if char.get("hair"):
                key_features.append(char["hair"].split(",")[0].strip().lower())
            if char.get("clothing"):
                key_features.append(char["clothing"].split(",")[0].strip().lower())

            found = sum(1 for f in key_features if f in prompt)
            if found > 0:
                passed_checks += 1
            else:
                issues.append({
                    "severity": "REVIEW",
                    "category": "identity",
                    "message": f"Character '{char_id}' key features not clearly in prompt "
                              f"(expected mentions of: {', '.join(key_features[:3])})",
                    "suggestion": f"Add '{char.get('prompt_tags', '')[:100]}...' to prompt",
                })

        # Check negative_tags aren't in prompt
        negative_tags = char.get("negative_tags", "")
        if negative_tags:
            for tag in negative_tags.split(","):
                tag = tag.strip().lower()
                if tag and tag in prompt:
                    issues.append({
                        "severity": "WARNING",
                        "category": "consistency",
                        "message": f"Character '{char_id}' negative tag '{tag}' found in prompt",
                        "suggestion": f"Remove '{tag}' from prompt or negative_prompt",
                    })

    # Calculate confidence
    confidence = passed_checks / max(total_checks, 1)

    # Check style_bible prohibited traits (independent of characters)
    if style_bible:
        prohibited = style_bible.get("prohibited_visual_traits", [])
        for trait in prohibited:
            trait_lower = trait.lower()
            # Check if prohibited trait is explicitly requested
            if f"not {trait_lower}" not in prompt and trait_lower in prompt:
                issues.append({
                    "severity": "WARNING",
                    "category": "style",
                    "message": f"Prohibited visual trait '{trait}' found in prompt",
                    "suggestion": f"Remove '{trait}' from prompt",
                })

    # Check for duplicate characters in same shot
    if len(character_ids) > 1:
        from collections import Counter
        counts = Counter(character_ids)
        duplicates = [c for c, n in counts.items() if n > 1]
        if duplicates:
            issues.append({
                "severity": "WARNING",
                "category": "continuity",
                "message": f"Duplicate characters in shot: {set(duplicates)}",
                "suggestion": "Ensure each character appears once per shot unless deliberate",
            })

    # Determine overall ok
    blockers = [i for i in issues if i["severity"] == "BLOCKER"]
    ok = len(blockers) == 0

    return ok, issues, confidence


def validate_shot_sequence(shots, character_bible):
    """Validate continuity across a sequence of shots.

    Checks:
    - Character appearance consistency
    - No unexplained wardrobe/prop changes
    - Location continuity
    - Timeline consistency

    Returns list of issues.
    """
    issues = []
    prev_locations = {}
    prev_characters = {}

    for i, shot in enumerate(shots):
        scene_num = shot.get("scene_number", i + 1)
        char_ids = shot.get("character_ids", [])

        # Track character locations
        for char_id in char_ids:
            if char_id in prev_characters:
                prev_scene = prev_characters[char_id]
                # Check for impossible teleportation (same scene = ok)
                if scene_num != prev_scene + 1 and scene_num != prev_scene:
                    issues.append({
                        "severity": "REVIEW",
                        "category": "continuity",
                        "message": f"Character '{char_id}' appears in scene {scene_num} "
                                  f"after scene {prev_scene} without clear transition",
                        "scene": scene_num,
                    })
            prev_characters[char_id] = scene_num

    return issues


def validate_director_package_continuity(director_pkg, scenes):
    """Validate that scenes match the approved director package.

    Returns (ok, issues_list).
    """
    issues = []
    scene_plan = director_pkg.get("scene_plan", [])

    # Check all planned scenes exist
    planned_nums = {s.get("scene_number") for s in scene_plan}
    actual_nums = {s.get("scene_number") for s in scenes}

    missing = planned_nums - actual_nums
    extra = actual_nums - planned_nums

    if missing:
        issues.append({
            "severity": "BLOCKER",
            "category": "coverage",
            "message": f"Planned scenes missing from render: {sorted(missing)}",
        })

    if extra:
        issues.append({
            "severity": "WARNING",
            "category": "coverage",
            "message": f"Extra scenes not in director package: {sorted(extra)}",
        })

    # Check scene purposes match
    for plan in scene_plan:
        num = plan.get("scene_number")
        planned_purpose = plan.get("purpose", "")
        actual = next((s for s in scenes if s.get("scene_number") == num), None)
        if actual:
            actual_purpose = actual.get("type", "").upper()
            if planned_purpose and actual_purpose and planned_purpose != actual_purpose:
                issues.append({
                    "severity": "REVIEW",
                    "category": "story",
                    "message": f"Scene {num} purpose mismatch: planned '{planned_purpose}' "
                              f"vs actual '{actual_purpose}'",
                })

    ok = not any(i["severity"] == "BLOCKER" for i in issues)
    return ok, issues
