# Anime App — novel → YouTube episode creator

AutoClip-style creator page on the existing pipeline: pick a novel + chapter,
one job renders the full episode with the proven producer, poll progress,
watch/download the result, or grab a publish kit ZIP. Local only, no auth.

Design reference: **MoneyPrinterTurbo** (147,831★, MIT — the most-starred
similar app on GitHub): params left, staged progress + preview + history
right. Job model (immediate `job_id`, `poll_after_sec`, stage/progress,
publish kits) follows AutoClip. See `PLAN.md` for the full rationale.

## Run

```bat
run.bat
```

or manually:

```bash
python -m uvicorn server:app --host 127.0.0.1 --port 8010
```

Then open `http://127.0.0.1:8010/`. Services (llama :8080, ComfyUI :8188,
Qwen3-TTS :5003) are the pipeline's own — start them with the repo-root
`watchdog.bat` as usual; the page header shows each one's status.

## How rendering connects (no re-implementation)

`episode_producer.py` already owns script breakdown, cache fingerprints,
LoRA/identity gates, ComfyUI stills+H3 clips+EchoMimic, TTS, FFmpeg assembly
and QA — so a job runs it as a subprocess:

```
python hermes-skill/scripts/episode_producer.py <chapter> --novel <id> --platform youtube
```

- Progress is mirrored from the producer's own `progress_live.json`
  (phase / percent / detail / ETA) + its stdout log tail.
- Cancel writes `stop.requested` (the producer's contract), escalating to a
  process-tree kill only after 60s.
- Output is the novel's `videos/chNNN_youtube.mp4`.
- Service URLs/model come from `hermes-skill/scripts/config.json`.
  Quality (fast/final) is applied through the dashboard's
  `/api/config/engine` by the worker just before it launches the producer
  (when :8000 is up); the job records whether it applied. Applying at
  launch — not at click time — matters because the config is global:
  a queued job must get *its* quality when *it* starts.
- Direct adapters exist only where they don't duplicate the producer:
  health probes (`/v1/models`, `/system_stats`, TTS `/health` incl. the
  producer's loaded/not-stale gate), TTS voice preview (`POST /cosy`), and
  best-effort publish copy via llama for the kit.

## API

| Route | Purpose |
|---|---|
| `GET /` | Creator page |
| `GET /api/health` | llama / ComfyUI / TTS / ffmpeg / dashboard status |
| `GET /api/novels` | Registry with chapter numbers + art style (via `pipeline/novels.py`) |
| `GET /api/novels/{id}/chapters` | Chapter numbers for one novel |
| `GET /api/novels/{id}/chapters/{ch}/scenes` | Storyboard: per-scene line/shot/mood + still/clip/voice status |
| `GET /api/novels/{id}/media/images/{file}` | A scene still (path-safe, images only) |
| `POST /api/scenes/redo` `{novel, chapter, scene}` | Redo one scene via the dashboard (:8000) |
| `POST /api/jobs` `{novel, chapter, end_chapter?, quality?}` | 202 → `{job_id, job_ids, poll_after_sec}`; `end_chapter` queues a batch (max 25) |
| `GET /api/jobs`, `GET /api/jobs/{id}` | Job list / status, stage, progress, log tail |
| `POST /api/jobs/{id}/cancel` | Graceful stop via `stop.requested` |
| `GET /api/jobs/{id}/video` | Stream the rendered episode |
| `GET /api/jobs/{id}/kit?refresh=1` | ZIP: mp4 + cover.jpg + copy.txt + subs.srt + script.json (as available); `refresh=1` rebuilds instead of serving the cache |
| `GET /api/outputs`, `GET /api/outputs/{novel}/{file}` | Finished episodes on disk |
| `POST /api/jobs/continue` | Resume interrupted episode(s) (`produce_episode(preserve=True)`, tracked as jobs) |
| `POST /api/jobs/cancel-all` | Cancel every queued/running job |
| `POST /api/novels` `{title}` | Create a novel folder (producer `--new-novel`) |
| `GET /api/novels/{id}/chapters/{ch}/board` | Storyboard contact sheet JPEG (producer `--board`) |
| `GET/POST/PUT/PATCH/DELETE /api/pipeline/{path}` | The full dashboard API, proxied untouched to :8000 (status/settings/workbench/pins/review/tokens/tuning/issues/approve/...) — 502 when the dashboard is down |
| `GET /api/setup/status` | Detect installed llama/ComfyUI/models/TTS deps on this machine |
| `POST /api/setup/apply` | Write `config.json` from the template (+ wizard paths; backup kept) |
| `POST /api/services/start` `{llama,tts,comfyui,dashboard}` | Start down services only (healthy ones skipped) |
| `POST /api/tts/preview` `{text, speed?}` | WAV of the cloned narrator voice |

Jobs live in SQLite (`jobs.db`, WAL) with one worker thread — one GPU renders one
episode at a time anyway. A job left `running` by a restart becomes
`interrupted`; its files on disk remain downloadable. If `jobs.db` is
corrupt at startup it is renamed to `jobs.db.corrupt-<timestamp>` and
recreated fresh (job history is lost; episode files are untouched).

## Full-pipeline parity

The app is the whole pipeline's front door now, in three layers:

- **Native creator flow** — jobs (render/resume/cancel/cancel-all, batch,
  platform youtube/landscape/tiktok), storyboard with grip/no-face,
  contact sheets, new-novel creation, publish kits, voice preview.
- **Embedded Studio dashboard** — the complete :8000 NiceGUI dashboard
  (workbench, settings, readiness/rights, tuning) framed into the page;
  the app supervises and auto-starts it like every other service.
- **`/api/pipeline/*` proxy** — every remaining dashboard API route,
  untouched, for anything the two UIs don't surface.

A supervisor loop inside the app replaces `watchdog.bat`: it restarts
downed services between jobs, recovers a dead ComfyUI port mid-render,
never resurrects llama/TTS while a render owns the GPU, and kills only
verified zombie llama-servers. Disable with `ANIME_APP_SUPERVISOR=0`.

## Install on a machine (installer)

`installer/make_installer.ps1` (repo root) builds `dist/AnimeApp-Portable.zip`
(and `AnimeApp-Setup.exe` where Inno Setup is installed). The package is
code-only — models are detected and connected on first run via the page's
**Connect models** panel (`/api/setup/status`, `/api/setup/apply`,
`/api/services/start`); see `installer/README-INSTALL.md`. Extract →
`install.bat` → `run_app.bat` → Detect → Apply → Start services.

## Tests

```bash
cd anime_app
python -m unittest test_anime_app -v
```

Uses a fake producer (same progress/output contracts) — no GPU or services
needed. Covers lifecycle, kit contents, cancel, path traversal, boot
recovery, and health degradation.

## v1 limits

YouTube-long is the default; landscape and vertical (9:16) renders are
supported per job. No auth/LAN binding (localhost only, by design). Novel
creation, chapter import, and rights approval all work natively in the app;
the embedded Studio dashboard covers the long tail. A real render takes as
long as the producer always has (reading + generation per scene) — the app
adds no extra passes. Known parity limits are tracked in `IMPROVEMENTS.md`
§7 (voice-change and LoRA training are dev-machine workflows; see
`../installer/README-INSTALL.md`).
