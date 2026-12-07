# Standalone audit — can anime_app work if we delete the pipeline?

*2026-12-07. Method: (1) exhaustive static dependency audit (imports, subprocesses, HTTP, filesystem, supervisor, installer staging — every claim file:line-verified in code), (2) controlled runtime experiment: pipeline server on :8000 killed while the app stayed up, all key endpoints re-probed, recovery timed.*

## Short answer

| Delete this | App still works? |
|---|---|
| **A. The old dashboard web page only** (`nicegui_dashboard.py`, the :8000/v3 UI) | **Yes, fully (10/10).** The app never references it (0 iframes, 0 `/v3` URLs). The API server even tolerates the missing mount (try/except at startup). |
| **B. The pipeline server/API on :8000** (producer scripts remain) | **Yes, degraded (7/10).** Rendering, jobs, novels, storyboard reads, kits, publish, wizard all work (verified live). Settings, Readiness checks, director approval, scene-style edits and scene redo die with clean error messages. (Post-audit fixes: rights approval + Studio services button now use native endpoints.) |
| **C. The whole `hermes-skill/` pipeline** (producer + modules + server) | **No (2/10; 3/10 in dev layout).** The shell boots, but rendering — the app's core job — is dead, along with novel creation, board sheets, publish, rights approval, and the settings wizard. On a fresh-install layout the novels registry is even empty (shim legacy miss). |

Fresh installs were **never standalone**: the installer stages the entire `hermes-skill/scripts/` tree (minus live config) alongside `anime_app/` (`installer/make_installer.ps1`). Deleting it from an installed copy is exactly scenario C.

## Runtime evidence (scenario B, measured)

Killed only the :8000 listener; app on :8010 never died (same pid throughout).

| Endpoint | Pipeline up | Pipeline down | Verdict |
|---|---|---|---|
| `/api/health` | 200 (~5s) | 200 (~7s) | Works (probes model services directly) |
| `/api/novels`, `/chapters` | 200 | 200 | Works (filesystem) |
| `/api/outputs` | 200 | 200 | Works |
| `/` page load | 200, 0 iframes | 200, identical | Works |
| `/api/pipeline/settings` | 200 | **502 in ~2.2s**, clear message | Clean failure |
| `/api/pipeline/preflight` | 200 | **502 in ~2.2s** | Clean failure |
| Scene edit POST | — | not exercised (no script on probed chapter); code path raises the same clean 502 | Inferred |

**Supervisor self-healing:** :8000 was back on its own in ~15–32s (new pid), no manual restart. No hangs, no 500 stack traces, no app crash in the down window.

## What breaks, per gap

**Scenario B (no :8000 API) — degraded list:**
- Settings tab dead (form can't load; saves/presets/per-character speeds/pronunciations all proxy through :8000) — `server.py` proxy 502s cleanly
- Readiness preflight dead; director approval dead (rights approval works via the app's native endpoint; **post-audit fixes:** Studio buttons for both now call native endpoints, incl. a new director-approve route — only preflight itself remains proxy-bound)
- Scene style edits + scene redo dead (both route through :8000; redo has a producer snippet path `produce_episode(redo_scene_num=…)` that could replace it — the CLI `--redo` is a lock-probe no-op when busy)
- Problems panel degrades to error lines (native "Resolve blocking issues" still works)
- Music-track dropdown never fills beyond "Automatic" on fresh load (keeps stale options mid-session); quality selection **silently ignored** (jobs render at stale `config.json` quality — job line does flag "quality not applied"). **Post-audit fix applied:** worker falls back to injecting quality into the producer subprocess CONFIG when the applier is unreachable.
- Supervisor retries the missing dashboard every 120s **silently** (no logger exists; starter verdicts were discarded — post-audit fix adds per-service failure backoff so a permanently missing service stops being respawned at full rate)

**Scenario C (no `hermes-skill/`) — additionally dead:**
- **All rendering/continuing** — the job worker shells out to `episode_producer.py` (`jobs.py:292-340`); the file is the pipeline
- New-novel creation, board regeneration, direct publish (rights load), rights approval (pipeline modules loaded by path) — kits of pre-existing episodes survive
- Novels registry falls back to a local shim — **completed post-audit** (dir methods, root-layout legacy, folder scan, no process-life latch): listing/reads work, but rendering is still dead
- Setup wizard apply fails (now a clear 503 naming the missing scripts dir); llama auto-start now checks the launcher exists instead of falsely reporting "started"
- Token gate: fail-open if disabled (fine), fail-closed if enabled in app config

**Survivors in C:** UI shell, health (with default URLs), outputs/kits of already-rendered episodes, TTS preview + voice prep (cosy-server is outside `hermes-skill/`), native issue resolution, CLI/MCP clients (they just call the app).

## To make it truly standalone (scenario C → works)

Move the pipeline **into** `anime_app/hermes-skill/scripts/` preserving `scripts/` + `pipeline/` structure, then patch the depth-derived roots — moving files alone breaks them:

- **Core set (28 files incl. `pipeline/__init__.py`, ~826 KB):** `episode_producer.py` (549 KB), `json_util.py`, `reference_selector.py`, `best_image_selector.py`, `launch_llm.py`, hermes `supervisor.py`, `config.json` (or template), and `pipeline/`: novels, rights_manifest, schemas, tokens, config, viral_narration, release_package, publisher, quality_evolve, director_package, audio_planner, subtitle_generator, release_report, analytics_log, narration_direction, passage, script_reviewer, captioner, config_loader, config.yaml, `__init__.py`
- **Root patches required:** `episode_producer.py:75` (ROOT; `:76` CONFIG_FILE is file-relative — no patch), `pipeline/novels.py:41-43` (`project_root()`), `pipeline/tokens.py:37`, `pipeline/config.py:50-51`, `pipeline/config_loader.py:35` (+ hardcoded `hermes-skill/scripts` segments at `:36,:40,:50`), `pipeline/script_reviewer.py:64`, hermes `supervisor.py:36`; plus anime_app's own path constants: `jobs.py:34` SCRIPTS (+ inline sites `:239,267`), `clients.py:26-27`, `ledger.py:139`, and `setup.py`'s inline `root/"hermes-skill"/"scripts"` sites (`:67,152,289,476` — the `SCRIPTS` constant at `setup.py:38` is dead code). Full-parity tier additionally: `pipeline_server.py:35`, `pipeline/preflight.py:376`, `pipeline/project_audit.py:82`, `pipeline/asset_library.py:15`.
- **Full parity additionally:** vendor `pipeline_server.py` (+100 KB and its 8 support modules) so the proxy API (settings/preflight/redo/scene-update) works without :8000 — or re-implement those few endpoints natively (redo via producer CLI already exists)

## Recommended cheap resilience fixes (independent of the move decision)

1. Studio rights-approval button → call the app's native `/api/novels/{id}/rights/approve` (already exists) so rights work in scenario B today.
2. Create-novel: catch `OSError` like board generation does (missing script dir currently surfaces as an unhandled 500).
3. Shim gaps: guard scenes/import/delete against missing shim methods with a clear 503 instead of AttributeError 500s — or delete the shim fiction and fail fast at boot with a precise message.
4. Supervisor: stop retrying a permanently-missing dashboard after N failures (log once).

*Skipped: live scenario-C test (static tracing only — deleting the tree to test would destroy the working install; scenario B was exercised live). Risk: the B-degraded list is exact today; any new proxy-backed feature added to the UI silently joins the dead-in-B list.*
