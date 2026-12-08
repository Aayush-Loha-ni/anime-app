"""Stage a STYLE LoRA dataset for a novel from that novel's OWN stills.

A character LoRA teaches one face; a STYLE LoRA teaches one look, so the
training images are the book's own rendered stills and the caption is the
style's TRIGGER WORD plus the scene's content (NOT the style text - the
trigger is what carries the style, so the LoRA can paint anything in the
book's look).

    python _jobs/stage_style_dataset.py lotm_style lotm

The dataset lands in <novel>/dataset/<key>_lora/ (PNGs + a .txt caption each),
which is exactly where train_character_lora looks for it.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIN_IMAGES = 8


def _scene_index(novel):
    """scene_number -> scene, across the novel's scene files."""
    out = {}
    for f in sorted((novel / "scenes").glob("ch*.json")):
        if f.name.startswith("canon_") or f.name.endswith(".meta.json"):
            continue
        try:
            scenes = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for s in scenes:
            if isinstance(s, dict) and s.get("scene_number") is not None:
                out[(f.stem, int(s["scene_number"]))] = s
    return out


def main(key, novel_id, trigger=None):
    novel = ROOT / "novels" / novel_id
    if not novel.is_dir():
        print(f"ABORT: novel {novel_id!r} has no folder")
        return 1
    trigger = trigger or key
    index = _scene_index(novel)

    srcs = []
    for png in sorted((novel / "images").glob("ch*.png")):
        m = re.match(r"^ch(\d+)_s(\d+)([a-z]?)_", png.stem)
        if not m:
            continue
        if m.group(3):
            continue                          # beat-2 / companion derivatives
        srcs.append((png, f"ch{int(m.group(1)):03d}", int(m.group(2))))
    if len(srcs) < MIN_IMAGES:
        print(f"ABORT: only {len(srcs)} still(s) in {novel / 'images'} "
              f"(need >= {MIN_IMAGES}) - the existing dataset is untouched")
        return 1

    from PIL import Image
    dst = novel / "dataset" / f"{key}_lora"
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*"):
        old.unlink()
    n, captioned = 0, 0
    for png, stem, num in srcs:
        scene = index.get((stem, num))
        content = (scene or {}).get("image_prompt") or ""
        content = " ".join(str(content).split())[:300]
        with Image.open(png) as image:
            im = image.convert("RGB")
        sc = 1024 / im.width
        im = im.resize((1024, max(64, int(im.height * sc + 0.5))), Image.LANCZOS)
        out = dst / f"{key}_{n:02d}.png"
        im.save(out)
        cap = f"{trigger}, {content}\n" if content else f"{trigger}\n"
        out.with_suffix(".txt").write_text(cap, encoding="utf-8")
        captioned += 1
        n += 1
    print(f"staged {n} image(s) -> {dst}")

    toml = f"""# Qwen-Image LoRA dataset - {key}
# The NOVEL'S OWN stills, each captioned with the style's trigger word plus
# the scene's content. The trigger is what carries the look, so the adapter
# can paint ANY subject in the book's style.

[general]
resolution = [1024, 1024]
caption_extension = ".txt"
batch_size = 1
enable_bucket = true
bucket_no_upscale = true

[[datasets]]
image_directory = "{str(dst).replace(chr(92), '/')}"
cache_directory = "{str(dst.parent / ('cache_' + key)).replace(chr(92), '/')}"
num_repeats = 1
"""
    (dst.parent / f"{key}.toml").write_text(toml, encoding="utf-8")
    print(f"wrote {dst.parent / (key + '.toml')}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1].lower().replace(" ", "_"),
                  sys.argv[2].lower().replace(" ", "_"),
                  sys.argv[3] if len(sys.argv) > 3 else None))
