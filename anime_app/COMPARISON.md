# App comparison — reference projects vs anime_app

Verified 2026-12-06 via the GitHub API (stars at check time).

| Project | ★ | App form | App highlights |
|---|---|---|---|
| MoneyPrinterTurbo | 147,831 | Desktop app (Win/macOS/Linux downloads) + Streamlit WebUI + FastAPI + CLI | One-page creator, voice/subtitle/music controls w/ previews, batch variants, task history, import/export settings, publish (YT/TikTok/IG) |
| Pixelle-Video | 30,745 | Streamlit WebUI (`web/`, `start_web.bat`) + `api/` + Docker | ComfyUI workflows as swappable "atomic capabilities", visual templates, per-sentence image/video, BGM library |
| Toonflow | 23,791 | Desktop app (Electrobun, `apps/`) + Docker | Infinite canvas, @-mention assets, 3D previs, MCP + plugins, cross-platform client |
| AutoClip | 22,553 | Desktop app (Tauri, `src-tauri/`) + web frontend/backend + MCP server + Docker | Quick-output job model, platform templates catalog, covers/copy/kits, MCP tools for agents |
| ArcReel | 7,204 | Self-hosted web workspace (`frontend/` + `server/`, Docker) | Asset library (characters/scenes/props), storyboard per shot, review-first (edit/redo single shots), cost tracking, batch admission check, style templates w/ thumbnails, Jianying draft export, provider settings UI |
| **anime_app (ours)** | — | Local web app (FastAPI :8010 + vanilla page) over the existing producer | Novel+chapter → episode job, live stage/progress/log, voice preview, publish kit ZIP, service health pills |

## What they have that we didn't

| Capability | MPT | Pixelle | Toonflow | AutoClip | ArcReel | Ours (before) |
|---|---|---|---|---|---|---|
| Batch (range/variants) | ✓ | ✓ | ✓ | ✓ sequential | ✓ + admission check | ✗ single chapter |
| Storyboard / per-scene status | ✗ | ~ templates | ✓ canvas | ✗ (clips) | ✓ per-shot | ✗ |
| Per-scene retry/redo | ✗ | ~ | ✓ | ✗ | ✓ | ✗ (dashboard only) |
| History with reuse | ✓ | ~ | ✓ | ✓ | ✓ | watch-only |
| Presets / templates | ✓ import/export | ✓ templates | ✓ | ✓ catalog | ✓ style thumbs | ✗ |
| Cost / duration visibility | ~ | ✗ | ~ | ✗ | ✓ cost tracking | ✗ |
| Provider/model settings UI | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ (dashboard owns config) |
| Desktop packaging | ✓ | ✗ | ✓ | ✓ | ~ (web, brand-swappable) | ✗ (`run.bat`) |
| MCP / agent surface | ~ skill doc | ✗ | ✓ | ✓ MCP server | ✓ agent-first | ✗ (REST only) |
| Publish kit / direct publish | ✓ direct | ✗ | ~ | ✓ kits | ✓ Jianying draft | ✓ kit ZIP |

## Improvements implemented from this comparison

- **Batch chapter range** (MPT/AutoClip/ArcReel): `POST /api/jobs` accepts
  `end_chapter`; one queued job per existing chapter in range, capped at 25
  with a 422 that states the count (ArcReel's cost-before-execution, lite).
- **Storyboard view** (ArcReel/Toonflow): `GET /api/novels/{id}/chapters/{ch}/scenes`
  mirrors the dashboard's own `/api/scenes/status` globs (still/clip/voice per
  scene) plus the newest still served path-safely; page shows thumbnails,
  line, shot/mood, artifact dots.
- **Per-scene redo** (ArcReel review-first): `POST /api/scenes/redo` proxies
  the dashboard's `/api/redo` (the producer's own redo path); clear 502 when
  the dashboard is down, local novel/chapter/scene validation before proxying
  (the dashboard re-checks, but its submit is rate-limited), and a 409 while
  this app's own render queue is active. A dashboard 200 `{started: false}`
  passes through with its reason.
- **History reuse + duration** (MPT): history rows can refill the form;
  elapsed time shown per finished job.
- **Kit `?refresh=1`** (quality-pass QoL): rebuilds a kit whose llama/ffmpeg
  gaps were baked in.
- **Presets** (MPT settings import/export, lite): named novel+quality presets
  in `localStorage`.
- **Novel style shown** (ArcReel style templates, lite): novels API reports
  `art_direction.style`; the page displays it under the novel picker.

## Deliberate skips (and why)

- **Desktop packaging** (Tauri/Electron): a rewrite of the shell for a
  localhost single-user tool; `run.bat` + browser is the same UX here.
- **Infinite canvas / 3D previs** (Toonflow): the :8000 dashboard workbench
  already covers scene editing; duplicating it in :8010 would drift.
- **Provider settings UI** (ArcReel/MPT): `config.json` has one authoritative
  writer (the dashboard); a second writer in this app would fight it.
- **MCP server** (AutoClip/Toonflow): the REST job API is the same shape
  (`start`/`poll`/`kit`); wrap it in MCP later if agents need it.
- **Direct publishing**: kits stay manual-upload by design (rights manifest
  gates publishing in the producer/dashboard).
