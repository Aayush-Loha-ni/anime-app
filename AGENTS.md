# AGENTS.md — working rules for this repo (humans + AI agents)

Anime Creator: Tauri desktop shell + embedded Python (`anime_app/`, FastAPI
:8010) driving a pipeline staged at build time into
`anime_app/hermes-skill/scripts/` from its source of truth
`hermes-skill/scripts/`. Producer orchestrates
llama.cpp → ComfyUI → Qwen3-TTS → ffmpeg as subprocesses.

## Trees and staging (non-negotiable)

- Edit **root** `hermes-skill/scripts/` only. There is no checked-in copy
  under `anime_app/`; builds stage one with
  `python hermes-skill/stage_pipeline.py <dest>` (depth transforms applied
  by the script) — the installer and sidecar builds run it automatically.
- Staging-only by design: `config.template.json` (generated into the
  installer staging tree by `installer/make_installer.ps1` from the root
  `config.json`); tokenized `config.yaml` (staged from root, then
  tokenized in the installer staging tree).
- Root-only: all `test_*.py`, live `config.json`.

## Refactor discipline (pure moves)

- One seam per commit. A move commit contains **zero** behavior edits and
  **zero** assertion edits — the only test changes allowed are mechanical
  patch-target/source retargets to the moved code's new home.
- Move verbatim (AST-level identical body). If a move needs logic changes,
  stop: that's a separate, later commit.
- Commit or revert the seam: suites must pass before committing the seam.
- No new re-export shims as a permanent pattern. Transitional re-exports
  ship with their deletion commit identified. Internal callers use
  qualified calls (`httpio.http_get(...)`); patch at the definition site
  (`pipeline.httpio.http_get`). Producer-defined names stay patchable via
  the `ep` namespace — `pipeline/comfy_workflows.py` and
  `pipeline/quality_evolve.py` resolve `ep` at call time for exactly this.
- Module names by concern, never `helpers`/`utils` buckets. Keep the
  import graph acyclic; a cycle means the seam is wrong, extract a leaf.
- Seam order: leaves first (pure builders), orchestrator last. Done so
  far: `pipeline/httpio.py`, `pipeline/comfy_workflows.py`,
  `_finish_episode` (producer tail), `_register_static_setup_routes`
  (server), `_load_settings_ui` (nicegui_dashboard).
- Deliberately NOT seams: ffmpeg argv inside `assemble_video_v2` (argvs
  interleave with staging/fallback state; no pure builder — revisit only
  if it changes independently).

## Guards that exist (don't bypass, don't weaken)

- `python -m unittest discover -s anime_app -t anime_app -p "test_*.py"` — 218 tests.
- `python -m unittest discover -s hermes-skill/scripts -t hermes-skill/scripts` — 849 tests.
- `python hermes-skill/stage_pipeline.py <tempdir>` + import smoke of the staged copy — staging gate (CI + release, fail-fast first step).
- Coverage floor in `pyproject.toml` [tool.coverage] — measured, then ratcheted only upward with the commit that raises it.
- Version stamps must agree at release: `APP_VERSION` in `anime_app/server.py`,
  `desktop-tauri/src-tauri/tauri.conf.json`, `desktop-tauri/src-tauri/Cargo.toml`,
  sidebar footer in `anime_app/static/index.html` (CI verifies).

## Dependencies

- Direct deps are capped (`installer/requirements.txt`) at the highest
  verified line. Raise a cap only after installing the new line in a
  fresh venv and passing both suites there.
- Never pin-stack transitive deps into requirements; evidence-based caps only.

## Comments

- Keep one-line *why* comments and `shortcut: <limit>, <when to upgrade>`
  notes at the code. Multi-paragraph essays belong in the nearest doc;
  replace with a one-line pointer. Triage long comments only when touched.

## Safety invariants (from the audit history — do not regress)

- Services bind 127.0.0.1 only. Verified-owner kills only (never by port alone).
- The app supervisor stands down while a fresh `watchdog.lock` heartbeat
  exists (`WATCHDOG_STALE_S` must equal watchdog.bat's `WD_INTERVAL*4+60`).
- Dashboard boot must not relaunch VRAM-evicted services mid-render
  (`render_alive()` fence, chunked re-check).
- `jobs.stop()` signals then kills process trees synchronously — a
  shutdown must never orphan a producer holding `render.lock`.
- Fresh installs get no phantom legacy novel: listing is gated on real
  legacy material; `get_novel("sinners_world")` still resolves.
- `llm_*`/`*_api_key`/publish config never ships: the installer tokenizes
  paths and strips `*_api_key`/`publish_*` keys from the template.
