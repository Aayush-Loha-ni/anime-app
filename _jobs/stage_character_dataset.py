"""Stage a CHARACTER LoRA dataset for a novel from that novel's own stills.

    python _jobs/stage_character_dataset.py alaric_zoroast lotm [--novel-scoped]

Same recipe as stage_dataset_from_stills.py, but novel-aware: reads
<novel>/characters/characters.json, <novel>/scenes/ch*.json and
<novel>/images/ch*_sNN_*.png, captions every still with the character's
danbooru_tags (that is exactly the caption the trainer's fallback writes),
and lands in BOTH <novel>/dataset/<key>_lora/ (canonical) and
ROOT/dataset/<key>_lora/ (what the standalone trainer reads) — same image,
same caption, two homes, zero drift.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MIN_IMAGES = 3

# every scene file in the novel; scene numbers repeat across files, so a
# set dedupes for us.
def main(key, novel_id, novel_scoped):
    novel = ROOT / "novels" / novel_id
    if not novel.is_dir():
        print(f"ABORT: novel {novel_id!r} has no folder")
        return 1
    bible_path = novel / "characters" / "characters.json"
    try:
        bible = json.loads(bible_path.read_text(encoding="utf-8"))["characters"]
    except (OSError, json.JSONDecodeError, KeyError) as e:
        print(f"ABORT: cannot read {bible_path}: {e}")
        return 1
    entry = bible.get(key)
    if not entry:
        print(f"ABORT: {key} is not in {bible_path}")
        return 1
    tags = str(entry.get("danbooru_tags") or "").strip()
    if not tags:
        print(f"ABORT: {key} has no danbooru_tags in the bible")
        return 1

    scenes_path = novel / "scenes"
    nums = set()
    for f in sorted(scenes_path.glob("ch*.json")):
        if not f.stem[2:].isdigit():  # skip chNNN_audio_plan.json & co.
            continue
        try:
            scenes = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for s in scenes:
            if key in (s.get("characters") or []):
                nums.add(int(s.get("scene_number", 0)))

    srcs = []
    for n in sorted(nums):
        for p in sorted((novel / "images").glob(f"ch*_s{n:02d}_*.png")):
            if f"_s{n:02d}b_" in p.name or f"_s{n:02d}c_" in p.name:
                continue
            srcs.append(p)
    # de-dupe on identical files (scenes re-globbed from multiple files are already unique)
    srcs = list(dict.fromkeys(srcs))
    if len(srcs) < MIN_IMAGES:
        print(f"ABORT: only {len(srcs)} still(s) of {key} in {novel}/images (need >= {MIN_IMAGES})")
        return 1

    from PIL import Image
    dsts = [novel / "dataset" / f"{key}_lora"]
    if not novel_scoped:
        dsts.append(ROOT / "dataset" / f"{key}_lora")
    for dst in dsts:
        dst.mkdir(parents=True, exist_ok=True)
        for old in dst.glob("*"):
            if old.is_file():
                old.unlink()
        count = 0
        for i, src in enumerate(srcs):
            with Image.open(src) as image:
                im = image.convert("RGB")
            scale = max(1024 / im.width, 1024 / im.height)
            im = im.resize((int(im.width * scale + 0.5), int(im.height * scale + 0.5)),
                           Image.LANCZOS)
            x, y = (im.width - 1024) // 2, (im.height - 1024) // 2
            out = dst / f"{key}_{i:02d}.png"
            im.crop((x, y, x + 1024, y + 1024)).save(out)
            out.with_suffix(".txt").write_text(tags + "\n", encoding="utf-8")
            count += 1
        print(f"staged {count} image(s) -> {dst}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1].lower().replace(" ", "_"),
                  sys.argv[2].lower().replace(" ", "_"),
                  "--novel-scoped" in sys.argv))
