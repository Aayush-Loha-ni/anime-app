#!/usr/bin/env python3
"""Regenerate the vendored pipeline copy (anime_app/hermes-skill/scripts/)
from the canonical root tree (hermes-skill/scripts/).

Root is the source of truth (it carries the test suites). The vendored
tree is a generated copy used by the shipped app; the ONLY intended
differences are the project-root depth lines below (vendored sits one
directory deeper) — everything else must be byte-identical.

    python hermes-skill/sync_vendored.py           # regenerate vendored
    python hermes-skill/sync_vendored.py --check   # verify, exit 1 on drift

Exclusions (never copied):
  test_*.py            root-only test suites
  config.json          machine-local per tree (vendored copy is gitignored)
  config.yaml          vendored copy is __HOME__-tokenized for shipping; root
                       copy holds the dev machine's real paths
  config.template.json vendored-only; regenerated into staging by
                       installer/make_installer.ps1 from the root config
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "scripts"
DST = HERE.parent / "anime_app" / "hermes-skill" / "scripts"

EXCLUDE_NAMES = {"config.json", "config.yaml", "config.template.json"}

# Exact-string depth transforms, root form -> vendored form. Each must occur
# exactly once in its file; the script fails loudly otherwise.
TRANSFORMS = {
    "episode_producer.py": [
        (b"ROOT = Path(__file__).parent.parent.parent  # Anime Series root",
         b"ROOT = Path(__file__).parent.parent.parent.parent  # Anime Series root (vendored: +1 level)"),
    ],
    "pipeline_server.py": [
        (b"ROOT = Path(__file__).parent.parent.parent",
         b"ROOT = Path(__file__).parent.parent.parent.parent"),
    ],
    "render_supervisor.py": [
        (b"ROOT = Path(__file__).parent.parent.parent",
         b"ROOT = Path(__file__).parent.parent.parent.parent"),
    ],
    "pipeline/novels.py": [
        (b"return Path(__file__).resolve().parent.parent.parent.parent",
         b"return Path(__file__).resolve().parent.parent.parent.parent.parent"),
    ],
    "pipeline/asset_library.py": [
        (b"ROOT = Path(__file__).resolve().parent.parent.parent.parent",
         b"ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent"),
        (b'config_path = self.root / "hermes-skill" / "scripts" / "config.json"',
         b'config_path = self.root / "anime_app" / "hermes-skill" / "scripts" / "config.json"'),
    ],
    "pipeline/config.py": [
        (b"root = scripts.parent.parent  # <project-root>",
         b"root = scripts.parent.parent.parent  # <project-root> (vendored: +1 level)"),
    ],
    "pipeline/config_loader.py": [
        (b"mod_root = here.parents[3] if len(here.parents) > 3 else here.parent",
         b"mod_root = here.parents[4] if len(here.parents) > 4 else here.parent"),
        (b'if (mod_root / "hermes-skill" / "scripts" / "pipeline" / "config.yaml").exists():',
         b'if (mod_root / "anime_app" / "hermes-skill" / "scripts" / "pipeline" / "config.yaml").exists():'),
        (b'if (p / "hermes-skill" / "scripts" / "pipeline" / "config.yaml").exists():',
         b'if (p / "anime_app" / "hermes-skill" / "scripts" / "pipeline" / "config.yaml").exists():'),
        (b'path = Path(config_path) if config_path else root / "hermes-skill" / "scripts" / "pipeline" / "config.yaml"',
         b'path = Path(config_path) if config_path else root / "anime_app" / "hermes-skill" / "scripts" / "pipeline" / "config.yaml"'),
    ],
    "pipeline/preflight.py": [
        (b'config_path = root / "hermes-skill" / "scripts" / "config.json"',
         b'config_path = root / "anime_app" / "hermes-skill" / "scripts" / "config.json"'),
        (b"root = Path(__file__).parent.parent.parent.parent",
         b"root = Path(__file__).parent.parent.parent.parent.parent"),
    ],
    "pipeline/project_audit.py": [
        (b"root = root or Path(__file__).resolve().parent.parent.parent.parent",
         b"root = root or Path(__file__).resolve().parent.parent.parent.parent.parent"),
    ],
    "pipeline/script_reviewer.py": [
        (b"ROOT = Path(__file__).resolve().parent.parent.parent.parent",
         b"ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent"),
    ],
    "pipeline/tokens.py": [
        (b'return Path(__file__).parent.parent.parent.parent / "tokens.json"',
         b'return Path(__file__).parent.parent.parent.parent.parent / "tokens.json"'),
    ],
}


def generate(rel: Path) -> bytes:
    data = (SRC / rel).read_bytes()
    for old, new in TRANSFORMS.get(rel.as_posix(), []):
        n = data.count(old)
        if n != 1:
            raise SystemExit(
                f"transform anchor found {n}x (want 1) in {rel}: {old[:70]!r}")
        data = data.replace(old, new)
    return data


def wanted() -> list[Path]:
    out = []
    for p in sorted(SRC.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.name.startswith("test_") or p.name in EXCLUDE_NAMES:
            continue
        out.append(p.relative_to(SRC))
    return out


def main(check=False):
    drift = []
    for rel in wanted():
        want = generate(rel)
        dst = DST / rel
        have = dst.read_bytes() if dst.is_file() else None
        if have != want:
            drift.append(rel.as_posix())
            if not check:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(want)
    # vendored-only files that no longer exist in root are drift too
    known = {r.as_posix() for r in wanted()}
    for p in sorted(DST.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.name.startswith("test_") \
                or p.name in EXCLUDE_NAMES:
            continue
        rel = p.relative_to(DST).as_posix()
        if rel not in known:
            drift.append(f"{rel} (vendored-only)")
            if not check:
                p.unlink()
    if drift:
        print(("DRIFT:\n" if check else "updated:\n") + "\n".join(drift))
        return 1 if check else 0
    print("vendored tree in sync with root" + (" (check)" if check else ""))
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(check="--check" in sys.argv))
