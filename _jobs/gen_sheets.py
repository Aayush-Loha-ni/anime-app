"""Generate character model sheets for given keys (default: ch1 cast + box man)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "hermes-skill" / "scripts"))
import episode_producer as ep

keys = sys.argv[1:] or ["edvyn_crael", "the_man_with_the_box"]
ep.ensure_character_sheets(keys)
for k in keys:
    p = ep.ROOT / "characters" / "sheets" / f"{k}_sheet.png"
    print(f"SHEET_{k} {'OK ' + str(round(p.stat().st_size/1024)) + 'KB' if p.exists() else 'FAIL'}", flush=True)
print("SHEETS_DONE")
