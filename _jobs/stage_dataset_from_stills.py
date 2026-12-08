"""Stage a Qwen-Image LoRA dataset for a character from THEIR OWN STILLs.

The 6-view character sheets are gone, so the training images now come from
the character's rendered stills (images/chNNN_sNN_*.png) — the same source
build_edvyn_dataset.py already used for Edvyn. Each image is cropped to
1024px and captioned with the character's danbooru_tags.

    python _jobs/stage_dataset_from_stills.py unknown_man

Refuses to touch an existing dataset unless it has at least 3 images to
stage: the old sheet-based scripts wiped the folder FIRST and then staged
nothing when the sheets were missing.
"""
import json
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parent.parent
MIN_IMAGES = 3


def main(key):
    bible = json.loads((root / "characters/characters.json").read_text(encoding="utf-8"))["characters"]
    entry = bible.get(key)
    if not entry:
        print(f"ABORT: {key} is not in characters.json")
        return 1
    tags = entry["danbooru_tags"].strip()

    # Every still that has this character on camera.
    srcs = []
    for scene_file in sorted(p for p in (root / "scenes").glob("ch*.json")
                             if not p.name.endswith(".meta.json")):
        try:
            scenes = json.loads(scene_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(scenes, list):  # director/canon-shaped dicts are not scene lists
            continue
        for s in scenes:
            if key not in (s.get("characters") or []):
                continue
            num = s.get("scene_number", 0)
            for c in sorted((root / "images").glob(f"ch*_s{num:02d}_*.png")):
                if f"_s{num:02d}b_" in c.name or f"_s{num:02d}c_" in c.name:
                    continue
                srcs.append(c)
    srcs = list(dict.fromkeys(srcs))
    if len(srcs) < MIN_IMAGES:
        print(f"ABORT: only {len(srcs)} still(s) of {key} found "
              f"(need >= {MIN_IMAGES}) - the existing dataset is untouched")
        return 1

    from PIL import Image
    dst = root / "dataset" / f"{key}_lora"
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*"):
        old.unlink()
    n = 0
    for i, src in enumerate(srcs):
        with Image.open(src) as image:
            im = image.convert("RGB")
        sc = max(1024 / im.width, 1024 / im.height)
        im = im.resize((int(im.width * sc + 0.5), int(im.height * sc + 0.5)), Image.LANCZOS)
        x, y = (im.width - 1024) // 2, (im.height - 1024) // 2
        out = dst / f"{key}_{i:02d}.png"
        im.crop((x, y, x + 1024, y + 1024)).save(out)
        out.with_suffix(".txt").write_text(tags + "\n", encoding="utf-8")
        n += 1
    print(f"staged {n} image(s) -> {dst}")

    toml = f"""# Qwen-Image LoRA dataset - {key}
# The character's own rendered stills, cropped to 1024px, each captioned with
# the character's danbooru_tags from characters.json.

[general]
resolution = [1024, 1024]
caption_extension = ".txt"
batch_size = 1
enable_bucket = true
bucket_no_upscale = true

[[datasets]]
image_directory = "{str(dst).replace(chr(92), '/')}"
cache_directory = "{str(root / 'dataset' / ('cache_' + key)).replace(chr(92), '/')}"
num_repeats = 1
"""
    (root / "dataset" / f"{key}.toml").write_text(toml, encoding="utf-8")
    print(f"wrote {root / 'dataset' / (key + '.toml')}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1].lower().replace(" ", "_")))
