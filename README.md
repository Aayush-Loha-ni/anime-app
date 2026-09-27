# Anime Series

Local anime episode pipeline: chapter text → script → images → clips → voice → assembly → QA → `videos/chNNN_youtube.mp4`.

## Quick start

1. From the project root, run `watchdog.bat`, then `Open Dashboard.bat`.
2. Dashboard: `http://localhost:8000/` (source: `hermes-skill/scripts/pipeline_server.py`).
3. Or CLI from `hermes-skill/`: `python scripts/episode_producer.py 63`.
4. Tests from `hermes-skill/`: `python -m unittest discover -s scripts -p "test*.py"`.

Stack, config, and ownership notes: see `hermes-skill/README.md` and `hermes-skill/SKILL.md`.
