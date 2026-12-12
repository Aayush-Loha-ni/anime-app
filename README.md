# Anime Creator

Turn novel chapters into finished anime episodes — locally, with your own AI models.
One installable Windows app: create/import chapters → script → character stills →
voice acting → animated clips → assembled episode with captions, publish kit included.

![Creator app — light theme](docs/shots/creator-light.png)
![Creator app — dark theme](docs/shots/creator-dark.png)

## Made with Anime Creator

[![He Defeated Amon, Stole His Power, and Entered the World of Lord of Mysteries!](https://i.ytimg.com/vi/sbzHqebfJE8/hqdefault.jpg)](https://www.youtube.com/watch?v=sbzHqebfJE8)

**[He Defeated Amon, Stole His Power, and Entered the World of Lord of Mysteries!](https://www.youtube.com/watch?v=sbzHqebfJE8)** — [OtakuFictionTales](https://www.youtube.com/@OtakuFictionTales)

A full episode rendered locally with Anime Creator's own models — local LLM script,
Qwen-Image stills, MiniMax H3 animated clips, Qwen3-TTS voice. No cloud rendering.

## Download & install

Grab the latest from [Releases](https://github.com/Aayush-Loha-ni/anime-creator/releases):
`AnimeApp-Setup.exe` (installer) or `AnimeApp-Portable.zip` (extract anywhere).

**You need on the machine** (the app connects to these; models are never bundled — they're tens of GB):

- Windows 10/11 — the desktop app bundles its own Python runtime, so no Python install is needed
- [ffmpeg](https://ffmpeg.org/download.html) on PATH (`winget install Gyan.FFmpeg.Shared`)
- llama.cpp (`llama-server.exe`) with a script-model GGUF in `~/llama-server/models/`
- ComfyUI (Desktop recommended) with a Qwen-Image stills model + MiniMax H3 video model
- …or skip local models entirely with **hosted APIs** (Settings → APIs; one-click
  preset in Connect models — an OpenAI-compatible LLM plus fal-hosted stills/clips)
- Optional voice stack: run `install.bat --tts` once (several GB), then set your
  reference clip in **Connect models → Voice**

**Minimum hardware**

- **Local models (default):** Windows 10/11 64-bit; **16 GB VRAM NVIDIA GPU**
  (the pipeline's tested budget — 12 GB cards work via model offloading but
  MiniMax H3 clips get slow and memory-tight; CPU-only video is impractical);
  **16 GB RAM minimum, 32 GB recommended** (ComfyUI offloads weights to system
  RAM between phases); ~100 GB free disk for the local models + voice stack
  (each finished episode adds ~0.5–2 GB). Any modern quad-core CPU suffices —
  the GPU does the heavy lifting.
- **Hosted APIs instead:** no GPU needed at all — a modern dual-core machine
  with 8 GB RAM and an internet connection (plus ffmpeg). Pick the
  **Use hosted APIs** preset in Connect models, then add your keys.

**First run:** launch Anime Creator from its shortcut (or `AnimeCreator.exe` in the
folder) — a native desktop window opens on the local app at <http://127.0.0.1:8010/>.
In **Connect models**: Detect → Apply settings → Start services.
Status dots turn green as each model loads (1–4 min cold). Then create a novel, add
chapters, and press **Generate**.

## Features

- **Create** — novels (create / rename / delete), multi-file chapter upload or paste,
  batch rendering, episode presets, per-render overrides (quality, platform 16:9/9:16,
  captions, voice speed, music), publish-kit download and direct publish behind a rights gate.
- **Storyboard** — every scene with its still, hook score and status; edit lines/shot/mood,
  set a per-scene animation style, redo individual scenes, contact sheet.
- **History** — job queue with All/Running/Completed/Failed filters and search, distinct
  cancel-current / cancel-all, plus finished episodes as thumbnail cards
  (Watch / Download / Re-run with same settings / make a 9:16↔16:9 variant).
- **Studio** — Episode, Progress (phase steps + live log), Scenes table, Readiness
  (one-click preflight with rights/director approvals), and Problems diagnostics
  with one-click native resolution. Left sub-menu jumps between panels.
- **Settings** — all pipeline settings grouped (Video/Voice/Audio/Look/Advanced/APIs/Publish/Expert)
  with search, one-click presets (Fast draft / Balanced / Best quality), per-character
  voice speeds and pronunciations, and a **visual animation-style picker
  (horizontal scroll strip — scroll sideways, click to apply)**.
- **Animation styles (12)** — Cinematic, Retro 90s cel, Painterly, Dark gothic, Ink noir,
  Soft watercolor, **Chibi cute**, **Pixar-style 3D**, **Stickman**, **Flat vector explainer**,
  **Claymation**, and **Pixel art 16-bit** — each with a reference thumbnail (the original
  seven rendered by the pipeline itself); hover any thumbnail in Create/Storyboard/Studio/Settings to see it big.
  Styles are picked from a horizontally scrolling thumbnail strip in Settings and Create.
- **Stable characters on long scenes** — long narration renders as ~5-second shots
  (front → medium close-up → faceless detail insert → three-quarter angle), each
  re-anchored to the scene's approved keyframe, so faces hold across cuts instead
  of drifting through one long generation.
- **Connect models** — first-run detection wizard for llama.cpp/ComfyUI/TTS, model
  downloads, voice preview and narrator-voice change, cost tracking, update checks.
- **Desktop app** — native window (Tauri) with an embedded Python runtime; attaches to a
  running instance or starts its own, and stops it when the window closes. Renders keep
  the machine awake (top-bar toggle) so overnight jobs aren't slept through.
- **Hosted APIs (optional)** — Settings → APIs swaps any service to a hosted provider:
  OpenAI-compatible LLM, fal/OpenAI-compatible stills + clips, hosted TTS. One-click
  presets in Connect models; keys stay in your local config and render as password fields.
- **Publish** — Settings → Publish (off by default, rights-gated): YouTube, Instagram and
  TikTok natively; Facebook and X via an Upload-Post account you link. Sign-in tokens live
  in `~/.anime_pipeline_publish.json`, never in the app.
- Light/dark themes (follows your OS on first run), `Ctrl+K` command palette,
  keyboard shortcuts `1–7`, one scrolling layout on every view (no blank gaps),
  fully local by default — nothing leaves your machine except an
  optional update check, hosted APIs you opt into, and whatever *you* publish.

## How it works

```
Desktop window / browser (:8010) ── anime_app server (jobs, queue, supervisor, SQLite)
                                        │        the whole UI is native — Studio and
                                        │        Settings are built into the app
                                        ├─ pipeline (anime_app/hermes-skill/, staged at build)
                                        │    producer + pipeline API (:8000, internal, auto-started)
                                        └─ llama.cpp :8080 · ComfyUI :8188 · Qwen3-TTS :5003
                                           (or the hosted APIs from Settings → APIs)
```

The pipeline (producer, style registry, ComfyUI workflows, pipeline API) is
**staged inside the app at build time** from the repo-root `hermes-skill/` tree,
so an install is fully self-contained — no separate
pipeline folder to set up. One episode renders at a time (single GPU); batch jobs queue.

Data lives next to the install:

```
novels/<slug>/        one folder per book: chapters/ scenes/ images/ voice/ videos/
anime_app/jobs.db     job queue + history        anime_app/logs/   render logs
anime_app/hermes-skill/scripts/config.json      pipeline config (written by the wizard)
```

## Development

```bash
cd anime_app
python -m uvicorn server:app --host 127.0.0.1 --port 8010
python -m unittest discover -s . -p "test_*.py"     # app tests
# from repo root: python -m unittest discover -s hermes-skill/scripts -t hermes-skill/scripts   # pipeline tests
```

- A fresh clone has no novel data: `chapters/` and `novels/` are gitignored
  local state (the app tolerates their absence — create a novel in the UI, or
  drop chapter `.txt` files into `chapters/`).
- The repo-root `hermes-skill/` tree is the single source of truth for the pipeline
  (it carries the test suites; the live `config.json` is machine-local and
  untracked — the tracked seed is `config.example.json`, which builds and the
  loader fall back to); there is no checked-in
  copy inside `anime_app/` — builds stage one into their staging tree with
  `python hermes-skill/stage_pipeline.py <dest>` (the installer and sidecar
  builds do this automatically; depth lines for the staged location are applied
  by the script).
- Pipeline internals: `hermes-skill/SKILL.md`.
- Releases: tag `vX.Y.Z` → GitHub Actions runs the test suites, builds
  `AnimeApp-Setup.exe` + `AnimeApp-Portable.zip` + checksums, and publishes them.
  Bump all five version stamps to match: `APP_VERSION` in `anime_app/server.py`,
  `desktop-tauri/src-tauri/tauri.conf.json`, `desktop-tauri/src-tauri/Cargo.toml`,
  the sidebar footer in `anime_app/static/index.html`, and `installer/AnimeApp.iss`
  (CI verifies all five; keep `desktop-tauri/Cargo.lock` in sync too).

## License

MIT — see [LICENSE](LICENSE). Bring your own models; respect the licenses of the
novels, voices, and models you use with it.
