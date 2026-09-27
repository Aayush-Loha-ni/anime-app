"""Assemble Edvyn LoRA dataset: 6 sheet views + 9 diverse episode stills, 1024px, pruned captions."""
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT = ROOT / "dataset" / "edvyn_lora"
TRIG = "edvyn_crael"


def build_dataset(items, out=OUT):
    from PIL import Image
    from train_edvyn import refresh_training_data

    if not items:
        raise ValueError("No Edvyn images selected; keeping the existing dataset")
    out.mkdir(parents=True, exist_ok=True)
    names = set()
    for i, (src, cap) in enumerate(items):
        with Image.open(src) as source:
            im = source.convert("RGB")
        sc = max(1024 / im.width, 1024 / im.height)
        im = im.resize((int(im.width * sc + 0.5), int(im.height * sc + 0.5)), Image.LANCZOS)
        x, y = (im.width - 1024) // 2, (im.height - 1024) // 2
        image = out / f"edvyn_{i:02d}.png"
        caption = image.with_suffix(".txt")
        im.crop((x, y, x + 1024, y + 1024)).save(image)
        caption.write_text(cap, encoding="utf-8")
        names.update((image.name, caption.name))
    for pattern in ("edvyn_*.png", "edvyn_*.txt"):
        for path in out.glob(pattern):
            if path.name not in names:
                path.unlink()
    refresh_training_data(out)
    return len(items)


def main():
    items = []
    views = ["front", "threequarter", "profile", "back", "fullbody", "closeup"]
    for v in views:
        src = ROOT / "characters" / "sheets" / f"edvyn_crael_{v}.png"
        if src.exists():
            items.append((src, f"{TRIG}, {v} view, plain gray background, neutral expression"))

    scenes = json.loads((ROOT / "scenes" / "ch001.json").read_text(encoding="utf-8"))
    want_shots = ["close-up", "medium", "wide", "close-up", "medium", "wide", "close-up", "medium", "wide"]
    picked = []
    for s in scenes:
        if len(picked) >= 9:
            break
        if s.get("shot_size") != want_shots[len(picked)]:
            continue
        if "edvyn_crael" not in s.get("characters", []):
            continue
        num = s.get("scene_number")
        cands = sorted((ROOT / "images").glob(f"ch001_s{num:02d}_*.png"))
        cands = [c for c in cands if f"s{num:02d}b_" not in c.name]
        if not cands:
            continue
        picked.append((s, cands[-1]))

    if len(picked) < 9:
        used = {p for _, p in picked}
        for s in scenes:
            if len(picked) >= 9:
                break
            if "edvyn_crael" not in s.get("characters", []):
                continue
            num = s.get("scene_number")
            for c in sorted((ROOT / "images").glob(f"ch001_s{num:02d}_*.png")):
                if f"s{num:02d}b_" not in c.name and c not in used:
                    picked.append((s, c))
                    used.add(c)
                    break

    for s, src in picked:
        mood = s.get("mood", "")
        cap = f"{TRIG}, {s.get('shot_size', '')} shot, {s.get('angle', '')} angle"
        if mood:
            cap += f", {mood} mood"
        items.append((src, cap))

    print(f"DATASET_DONE {build_dataset(items)} images")


if __name__ == "__main__":
    main()
