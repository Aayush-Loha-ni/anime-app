"""Train the Qwen-Image-2.1 identity LoRA for a character and install it.

Thin wrapper around episode_producer.train_character_lora so the training
can be launched detached (it blocks for the whole run) with the log in
videos/lora_<key>.log - the same file the pipeline writes.

    python _jobs/train_lora.py lena_ovrik
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Dev layout (root hermes-skill/) and installed layout (vendored under
# anime_app/) both work; shipped packages only have the vendored tree.
for _cand in (ROOT / "anime_app" / "hermes-skill" / "scripts",
              ROOT / "hermes-skill" / "scripts"):
    if (_cand / "episode_producer.py").is_file():
        sys.path.insert(0, str(_cand))
        break
import episode_producer as ep  # noqa: E402


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    key = sys.argv[1].lower().replace(" ", "_")
    # Training images are STAGED now (the character sheets are gone):
    # drop captioned PNGs into dataset/<key>_lora/ first, e.g. with
    #   python _jobs/stage_dataset_from_stills.py <key>
    ds = ROOT / "dataset" / f"{key}_lora"
    have = [p for p in ds.glob("*.png")
            if p.with_suffix(".txt").is_file()] if ds.is_dir() else []
    if len(have) < 3:
        print(f"ABORT: {key} has {len(have)} captioned training image(s) in "
              f"{ds} - need >=3 (stage them first)")
        return 1
    print(f"training {key} from {len(have)} images", flush=True)
    installed = ep.train_character_lora(key)
    for p in installed:
        print(f"installed: {p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
