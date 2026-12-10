# Anime Creator — install & first run

This package contains the **code** (creator app + full anime pipeline +
TTS server). It does **not** contain the AI models — those stay where they
are installed on the machine and get *connected* in step 3. (The models are
tens of GB: script LLM GGUF, Qwen-Image stills, MiniMax H3 clips, TTS.)

You need on the machine:

- Windows 10/11
- Python 3.11+ **only for the .bat launchers** (https://www.python.org/downloads/
  — tick "Add python.exe to PATH"): the Tauri desktop build
  (`AnimeCreator.exe`, the Setup.exe shortcut when present) bundles its own
  embedded Python runtime and needs no system Python
- ffmpeg on PATH (`winget install Gyan.FFmpeg.Shared`)
- llama.cpp (the `llama-server.exe` build) with a script-model GGUF in
  `~/llama-server/models/`
- ComfyUI (Comfy Desktop recommended) with the pipeline's model files
  (Qwen-Image-2.1 stills, MiniMax H3 Ref2VA video)
- Optional, for voice: `install.bat --tts` (torch Qwen3-TTS stack, several
  GB) + your reference clip/transcript in `cosy-server/ref.json`
  (copy from `ref.json.example`, and put the clip at `cosy-server/ref.wav`
  — the example's `wav` path is relative to the install root)
- Optional, for lip-synced talking heads (EchoMimic): NOT installed by
  this package — the app skips talking heads when it is absent. To enable
  it, clone https://github.com/BadToBest/ComfyUI_EchoMimic into ComfyUI's
  `custom_nodes`, install `librosa decord pyloudnorm facenet-pytorch
  accelerate` into ComfyUI's venv, and place these ~12 GB from the
  [BadToBest/EchoMimic](https://huggingface.co/BadToBest/EchoMimic) repo
  into `models/echo_mimic/`: `unet/config.json`,
  `unet/diffusion_pytorch_model.bin`, `audio_processor/whisper_tiny.pt`,
  `reference_unet.pth`, `face_locator.pth`, `motion_module_acc.pth`,
  `denoising_unet_acc.pth` (the pack's own downloader points at a dead
  repo and fails). Also put `sd-vae-ft-mse.safetensors` in `models/vae/`
  (from `stabilityai/sd-vae-ft-mse`, file
  `diffusion_pytorch_model.safetensors`, renamed).

## Install

1. Extract the ZIP anywhere (short path, no special chars — e.g.
   `C:\AnimeApp`), or run Setup.exe.
2. If `AnimeCreator.exe` is present (Setup.exe / Tauri portable builds),
   just launch it — the embedded Python runtime needs no `install.bat`
   and no system Python. Run `install.bat` only if you want the `.bat`
   launchers or the `--tts` voice stack (it creates `.venv`, installs
   dependencies, and puts an "Anime Creator" shortcut on the Desktop);
   `run_app.bat` then prefers `.venv` and falls back to the bundled
   `python\python.exe`.
3. Browser path: run `run_app.bat` → http://127.0.0.1:8010/
4. In the page's **Connect models** panel: **Detect** (fills in your
   llama/ComfyUI paths), **Apply settings**, then **Start services**.
   The status pills at the top turn green as each model comes up
   (cold model loads take 1–4 minutes).
5. Create a novel and add chapters right in the app (Episode panel), or
   drop `.txt`/`.md` files into a novel's `chapters\` folder, then pick
   novel + chapter and **Generate**.

Layout after install (same relative structure the pipeline expects):

```
AnimeApp/
  anime_app/            creator app (:8010)     <- run_app.bat runs this
  anime_app/hermes-skill/scripts/ pipeline engine + dashboard (:8000)
  cosy-server/          Qwen3-TTS voice server (:5003)
  rules/                studio rules the script prompts follow
  chapters/ videos/ …   your novels' working folders (start empty)
  novels/               per-novel folders (start empty)
  .venv/                created by install.bat
```

## Releases (GitHub)

Maintainer repo: `Aayush-Loha-ni/anime-creator`. Each release attaches
`AnimeApp-Setup.exe` (Inno Setup), `AnimeApp-Portable.zip`, and
`SHA256SUMS.txt`. Verify any download against the sums file — e.g. in
PowerShell, `(Get-FileHash .\AnimeApp-Setup.exe).Hash.ToLower()` should
match the `AnimeApp-Setup.exe` line in `SHA256SUMS.txt`. Maintainers cut
a release by pushing a `v*` tag (procedure in `.github/workflows/release.yml`
in the repo); a manual workflow dispatch builds the same artifacts
without publishing.

Setup.exe installs per-user (no admin) to
`%LOCALAPPDATA%\Programs\AnimeApp`; the optional post-install steps run
`install.bat` (and `--tts` variant). Uninstall removes the program files
and `.venv`; your novels, chapters and rendered videos are **not** deleted.

## Notes:

- Settings live in `anime_app/hermes-skill/scripts/config.json`, generated from
  `config.template.json` by the wizard (previous file kept as
  `config.json.bak-animeapp`). Paths use `__HOME__`/`__ROOT__` tokens in
  the template — never edit the template, use the wizard or the dashboard.
- LoRA training is a dev-machine workflow and ships **descoped** from
  installed copies (`lora_training.enabled: false` in the template): the
  dataset-staging scripts are included under `_jobs\`, but ai-toolkit and
  its training venv are not bundled, so training itself runs only where
  you install ai-toolkit yourself and hand-set `lora_training.enabled`
  in `config.json`. Per-novel bible tags render fine without any LoRA.
- Changing the narrator voice: use the app's Voice panel (Prepare →
  Install) — it runs the bundled `cosy-server` prep/install tooling and
  validates before swapping, keeping your previous reference as backup.
- One episode renders at a time (single GPU). The creator app queues jobs;
  the producer also auto-starts llama/TTS when a render needs them.
- Everything binds `127.0.0.1` only. No accounts, no telemetry.
- Uninstalling (Setup.exe) removes the program files and `.venv`, but
  keeps your working folders and `config.json` in place. Delete the
  install folder manually to reclaim everything.
