# Anime Series

Local anime episode pipeline: chapter text → script → images → clips → voice → assembly → QA → `videos/chNNN_youtube.mp4`.

## Quick start

1. From the project root, run `watchdog.bat`, then `Open Dashboard.bat`.
2. Dashboard: `http://localhost:8000/` (source: `hermes-skill/scripts/pipeline_server.py`).
3. Or CLI from `hermes-skill/`: `python scripts/episode_producer.py 63`.
4. Tests from `hermes-skill/`: `python -m unittest discover -s scripts -p "test*.py"`.

## Novels (more than one book)

Each book is a self-contained folder with its own chapters, scripts, stills, voice, videos
and cast. The engine (models, ComfyUI, the voice clone, the studio rules) is shared, and
only one episode renders at a time.

```
novels/index.json      registry
novels/<slug>/         one novel: chapters/ scenes/ images/ voice/ videos/ characters/ novel.json
novels/Sinner's World/ the built-in book (`sinners_world`) lives here too
```

The built-in `sinners_world` novel lives at `novels/Sinner's World/` — its chapters, stills,
voice, videos, characters, dataset, cast, pins and rights manifest all moved there together, so the
project root holds only the shared engine.

```bash
cd hermes-skill
python scripts/episode_producer.py --new-novel "My Novel"   # create novels/my_novel/
python scripts/episode_producer.py 1 --novel my_novel        # render chapter 1 of it
```

The dashboard has a Novel picker and a "New novel" button; every API route takes
`novel=<id>` and defaults to `sinners_world`.

Each novel also owns its **look**: `novel.json` → `art_direction` sets the still/motion/negative
prompt fragments (they replace the shared style's, and they reach the clip prompt too, so every
episode of a book matches), and `art_direction.lora` attaches a per-novel style LoRA underneath the
character's. The canon character designs live in that novel's `characters/characters.json`.

A novel's style LoRA is trained from the book's **own stills**:

```bash
python _jobs/stage_style_dataset.py lotm_style lotm     # stills -> dataset/<key>_lora/
python _jobs/train_style_lora.py lotm_style lotm        # ~2h, installs into ComfyUI
```

Then set `"lora": "lotm_style"` and `"trigger": "lotm_style"` in the novel's `art_direction`.

An episode's length follows its chapter, not a policy: the breakdown asks for ~280 chars/scene
(a scene per beat) and the only ceiling is what the LLM's answer fits in the context window, so
every essential beat of the chapter lands on screen.

Stack, config, and ownership notes: see `hermes-skill/README.md` and `hermes-skill/SKILL.md`.

## Anime Creator app (this pipeline as an installable app)

`anime_app/` is the whole pipeline behind one front door — creator UI,
embedded Studio dashboard, service supervisor, and first-run model-connection
wizard — shipped as `AnimeApp-Setup.exe` / portable ZIP from GitHub Releases
(`Aayush-Loha-ni/anime-app`). Install → connect your existing models →
novel chapter → episode, no watchdog/CLI needed.

![Creator app](docs/shots/creator.jpg)

![Embedded Studio dashboard](docs/shots/studio.jpg)
