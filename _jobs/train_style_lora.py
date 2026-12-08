"""Train a NOVEL's style LoRA from its own stills, inside that novel.

The character trainer (`_jobs/train_lora.py`) runs against the project root;
a style LoRA belongs to a BOOK, so its dataset, its log and its config must
all live inside that novel's folder.

    python _jobs/train_style_lora.py lotm_style lotm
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
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    key = sys.argv[1].lower().replace(" ", "_")
    novel = sys.argv[2].lower().replace(" ", "_")
    with ep._novel_context(novel):
        ds = ep._asset("dataset") / f"{key}_lora"
        have = [p for p in ds.glob("*.png") if p.with_suffix(".txt").is_file()]
        if len(have) < 3:
            print(f"ABORT: {key} has {len(have)} captioned training image(s) in "
                  f"{ds} - need >=3 (stage them with "
                  f"_jobs/stage_style_dataset.py {key} {novel})")
            return 1
        print(f"training {key} for novel {novel} from {len(have)} images",
              flush=True)
        installed = ep.train_character_lora(key)
        for p in installed:
            print("installed:", p, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
