#!/usr/bin/env python3
"""Anime Pipeline Dashboard — REST API + Web UI.

Features imported from DramaClaw:
  - Asset Library (characters, chapters, scenes with metadata)
  - Async Task Manager (status/progress/cancel/retry)
  - Script Review & Repair loops
  - Storyboard auto-generation
  - Modern dark-theme dashboard

Run: python pipeline_server.py  (then open http://localhost:8000/)
"""
import json
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import asyncio
import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

ROOT = Path(__file__).parent.parent.parent
os.environ["ANIME_NO_PROGRESS"] = "1"
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass
sys.path.insert(0, str(Path(__file__).parent))
import episode_producer as ep
import supervisor as sup

# Pipeline imports
sys.path.insert(0, str(Path(__file__).parent))
from pipeline.asset_library import AssetLibrary
from pipeline.task_manager import TaskManager, TaskStatus
from pipeline.script_reviewer import review_script
from pipeline.storyboard import generate_storyboard, save_storyboard, load_storyboard
from pipeline.project_audit import audit_project
from pipeline.beat_planner import beats_summary
from pipeline.camera_presets import all_presets, build_camera_modifiers
from pipeline import config as ini_config
from pipeline import utils as pipe_utils
from pipeline import captioner as captioner_mod
from pipeline import tokens as token_bucket
from pipeline import config_loader as yaml_config
# comfy_patch (426 lines) was imported here and never called — the live
# ComfyUI path builds workflows inline. The module is now deleted.
from pipeline.rights_manifest import load_rights_manifest, save_rights_manifest, preflight_rights_gate, _commercial_status
from pipeline.director_package import load_director_package, save_director_package
from pipeline.preflight import check_rights, check_director_package
from pipeline.viral_narration import scene_grip

app = FastAPI(title="Sinners World Studio")
limiter = Limiter(key_func=get_remote_address, default_limits=["60/minute"])
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Load YAML config (cascading: config.yaml → local.yaml → dev.yaml)
YAML_CFG = yaml_config.load_config()
library = AssetLibrary(ROOT)
tasks = TaskManager(max_concurrent=1)
storyboard_dir = ROOT / "scenes"
STOP_FILE = ROOT / "stop.requested"

def _auto_start_services():
    """Start LLM, ComfyUI, TTS in background on dashboard boot."""
    def _bg():
        try:
            ep.ensure_services(auto_start=True, wait_s=120)
        except Exception:
            pass
    threading.Thread(target=_bg, daemon=True).start()


# ---------------------------------------------------------------------------
# Background supervisor
# ---------------------------------------------------------------------------

def _supervisor_loop():
    while True:
        try:
            time.sleep(120)
            # fix=False here: the watchdog / `supervisor.py --loop` owns
            # recovery. This loop only keeps the ledger honest, and a stray
            # `import pipeline_server` (uvicorn, IDE indexer, a test) must
            # never be able to launch Comfy Desktop into a live render.
            sup.check(fix=False)
        except Exception as e:
            logging.getLogger("supervisor").warning("supervisor check failed: %s", e)


import threading

# Static mounts
for _mount, _dir in (("/videos", "videos"), ("/images", "images"),
                     ("/voice", "voice"), ("/characters", "characters")):
    try:
        app.mount(_mount, StaticFiles(directory=str(ROOT / _dir)), name=_mount.strip("/"))
    except Exception:
        pass


# ponytail: started from the startup hook, NOT at import. This used to be a
# bare module-level Thread().start() with fix=True, so importing this module
# booted ComfyUI / llama-server / cosy-server with no way to stop it.
@app.on_event("startup")
def _on_startup():
    _auto_start_services()
    threading.Thread(target=_supervisor_loop, daemon=True).start()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chapter_list():
    nums = set()
    for f in (ROOT / "chapters").glob("*.txt"):
        m = re.search(r"(\d+)", f.stem)
        if m:
            nums.add(int(m.group(1)))
    out = []
    for n in sorted(nums):
        vids = sorted((ROOT / "videos").glob(f"ch{n:03d}_*.mp4"))
        out.append({"chapter": n, "done": bool(vids),
                    "video": vids[-1].name if vids else None})
    return out


def _approval_hints(chapter: int):
    """Plain-English rights/director blockers for the given chapter."""
    hints = []
    try:
        r = check_rights(ROOT)
        if not r.get("ok"):
            blockers = r.get("blockers") or []
            if blockers:
                for b in blockers:
                    hints.append(str(b).replace("BLOCKER: ", "") + " — confirm below")
            else:
                hints.append("Rights not confirmed — approve below")
        dp = ROOT / "scenes" / f"ch{chapter:03d}_director.json"
        if dp.exists():
            d = check_director_package(ROOT, chapter)
            if not d.get("ok"):
                hints.append(f"Director package for Ch {chapter} not approved — approve below")
    except Exception:
        pass
    return hints


def _preflight_reason(chapter: int) -> str:
    """Actionable toast text when ep.preflight fails.

    ep.preflight stashes the exact problems in LAST_PREFLIGHT_PROBLEMS;
    naming the blocker beats "go read the log".
    """
    hints = _approval_hints(chapter)
    if hints:
        return "; ".join(hints)
    problems = list(getattr(ep, "LAST_PREFLIGHT_PROBLEMS", []) or [])
    if problems:
        return "; ".join(str(p) for p in problems[:3])
    return "Preflight failed — see System → Live Log for details"


def _last_progress_hint() -> str:
    """One-line 'last: <phase> <detail>' so a dead render's task error
    names the phase without opening the Live Log. Never raises."""
    try:
        lp = ep._read_progress() or {}
        if lp.get("phase"):
            return f" — last: {lp['phase']} {lp.get('detail', '')}".rstrip()
    except Exception:
        pass
    return ""

def _approve_rights_manifest(m, now):
    for key in ("novel_adaptation_rights", "voice"):
        if key in m:
            m[key]["owner_confirmation"] = True
            m[key]["commercial_use"] = "yes"
            m[key]["reviewer"] = "owner"
            m[key]["reviewed_at"] = now
    for cat in ("image_models", "video_models", "llm_models", "vlm_models",
                "loras", "music", "sfx", "character_references", "entries"):
        for e in m.get(cat) or []:
            allowed, _ = _commercial_status(e.get("commercial_use", ""))
            if not allowed:
                e["commercial_use"] = "yes"
                e["reviewer"] = "owner"
                e["reviewed_at"] = now
    save_rights_manifest(m, ROOT)

_svc_cache = {"ts": 0.0, "data": {"ok": False, "services": {"llm": False, "comfyui": False, "tts": False}}}
_svc_lock = threading.Lock()

async def _async_check_one(client, url, key, timeout=1.0):
    """Single service check — 1s timeout, returns (key, bool)."""
    try:
        r = await client.get(url, timeout=timeout)
        if key == "tts":
            data = r.json()
            return key, bool(data.get("status") == "ok" and data.get("loaded", False))
        return key, r.status_code == 200
    except Exception:
        return key, False

async def async_services_check(fast_check=True):
    """Parallel async health checks with 1s TTL cache. Returns {ok, services}."""
    now = time.time()
    with _svc_lock:
        if _svc_cache["data"] is not None and now - _svc_cache["ts"] < 3.0:
            return _svc_cache["data"]
    timeout = 1.0 if fast_check else 3.0
    llm_url = (ep.CONFIG.get("llm_url") or ep.CONFIG.get("ollama_url")
                or "http://127.0.0.1:8080").rstrip("/")
    comfy_url = ep.CONFIG.get("comfyui_url", "http://127.0.0.1:8188")
    tts_url = ep.CONFIG.get("tts_url", "http://127.0.0.1:5003")
    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(
            _async_check_one(client, f"{llm_url}/v1/models", "llm", timeout),
            _async_check_one(client, f"{comfy_url}/system_stats", "comfyui", timeout),
            _async_check_one(client, f"{tts_url}/health", "tts", timeout),
        )
    status = {k: v for k, v in results}
    ok = all(status.values())
    data = {"ok": ok, "services": status}
    with _svc_lock:
        _svc_cache.update(ts=time.time(), data=data)
    # share with ep's 2s cache so supervisor/preflight see this result too
    ep._svc_cache_ep.update(ts=time.time(), data=(ok, status))
    return data

def _services_sync():
    """Sync fallback for non-async contexts (supervisor, background tasks)."""
    now = time.time()
    with _svc_lock:
        if _svc_cache["data"] is not None and now - _svc_cache["ts"] < 2.0:
            return _svc_cache["data"]
    ok, status = ep.ensure_services(auto_start=False)
    data = {"ok": ok, "services": status}
    with _svc_lock:
        _svc_cache.update(ts=time.time(), data=data)
        return _svc_cache["data"]


_gpu_cache = {"ts": 0.0, "data": {}}

def _gpu_stats():
    now = time.time()
    # ponytail: cache the FAILURE too. `if _gpu_cache["data"]` was falsy for
    # {}, so a missing/slow nvidia-smi re-ran a 10s subprocess on every
    # /api/status poll, once per browser tab, in the default executor.
    if now - _gpu_cache["ts"] < 3.0 and "ts" in _gpu_cache:
        return _gpu_cache["data"]
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        parts = [x.strip() for x in out.split(",")]
        data = {"gpu_pct": float(parts[0]), "vram_used": float(parts[1]),
                "vram_total": float(parts[2]), "temp": float(parts[3]) if len(parts) > 3 else None}
    except Exception:
        data = {}
    with _svc_lock:
        _gpu_cache.update(ts=now, data=data)
    return data


def _render_alive():
    return ep.render_alive()


def _task_dict(task):
    data = task.to_dict()
    if (task.kind in ("render", "redo") and task.started_at is not None
            and task.finished_at is None and not task.is_cancelled):
        try:
            path = ROOT / "progress_live.json"
            if path.stat().st_mtime >= task.started_at:
                prog = json.loads(path.read_text(encoding="utf-8"))
                data.update(phase=prog.get("phase", data["phase"]),
                            detail=prog.get("detail", data["detail"]),
                            progress=max(0.0, min(100.0, float(prog.get("percent", 0)))))
        except (OSError, ValueError, TypeError, AttributeError) as e:
            logging.getLogger("task_dict").debug("progress read skipped: %s", e)
    if task.is_cancelled and task.finished_at is None:
        data.update(phase="stopping", detail="Stop requested; waiting for worker to exit")
    return data


def _crash_tail(n=8):
    try:
        lines = (ROOT / "render_crash.log").read_text(
            encoding="utf-8").strip().splitlines()
        return lines[-n:]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class StartReq(BaseModel):
    chapter: int


class RedoReq(BaseModel):
    chapter: int
    scene: int


class ReviewReq(BaseModel):
    chapter: int


class StoryboardReq(BaseModel):
    chapter: int


# ---------------------------------------------------------------------------
# API — Chapters & Status
# ---------------------------------------------------------------------------

@app.get("/api/chapters")
async def api_chapters():
    return {"chapters": _chapter_list()}


@app.get("/api/status")
@limiter.limit("30/minute")
async def api_status(request: Request):
    prog = {}
    try:
        with open(ROOT / "progress_live.json", encoding="utf-8") as f:
            prog = json.load(f)
    except Exception:
        pass
    loglines = prog.get("log", [])
    errors = [l for l in loglines
              if re.search(r"ERROR|FAIL|failed|error|WARN", l)][-8:]
    phase = prog.get("phase", "idle")
    # "stopped" is a clean user-initiated finish, not a stall — it was
    # missing here, so a deliberate Stop made the dashboard report
    # "stale: true" and render the whole step ladder as todo.
    stale = bool(phase not in ("idle", "done", "error", "starting", "stopped")
                 and not _render_alive()
                 and not tasks.active())

    PHASES = ["starting", "script", "sheets", "images", "clips",
              "cooling", "voice", "talking", "assembly", "done", "error"]
    order = {p: i for i, p in enumerate(PHASES)}
    cur = order.get(phase, -1)
    phases = [{"name": p,
               "state": ("done" if i < cur else "active" if i == cur else "todo")}
              for i, p in enumerate(PHASES)]

    vids = sorted((p for p in (ROOT / "videos").glob("ch*.mp4")
                   if ".candidate." not in p.name and not re.search(r"\.v\d+\.mp4$", p.name)),
                  key=lambda p: p.stat().st_mtime)

    # Active tasks
    active_tasks = [_task_dict(t) for t in tasks.active()]

    loop = asyncio.get_running_loop()
    svc, gpu = await asyncio.gather(
        async_services_check(fast_check=True),
        loop.run_in_executor(None, _gpu_stats),
    )

    return {
        "run": {"running": bool(tasks.active()), "alive": _render_alive()},
        "progress": prog,
        "services": svc,
        "videos": [v.name for v in vids[-10:]],
        "errors": errors,
        "crash": _crash_tail(),
        "gpu": gpu,
        "phases": phases,
        "stale": stale,
        "tasks": active_tasks,
        "task_history": tasks.history(10),
    }


# ---------------------------------------------------------------------------
# API — Asset Library
# ---------------------------------------------------------------------------

@app.get("/api/assets/summary")
async def api_assets_summary():
    library.invalidate()
    return library.summary()


@app.get("/api/assets/chapters")
async def api_assets_chapters():
    library.invalidate()
    chapters = library.load_chapters()
    return {"chapters": [ch.to_dict() for ch in chapters.values()]}


@app.get("/api/assets/chapter/{chapter}")
async def api_assets_chapter(chapter: int):
    library.invalidate()
    ch = library.get_chapter(chapter)
    if not ch:
        raise HTTPException(404, f"Chapter {chapter} not found")
    scenes = library.load_scenes(chapter)
    return {**ch.to_dict(), "scenes": [s.to_dict() for s in scenes]}


@app.get("/api/assets/characters")
async def api_assets_characters():
    library.invalidate()
    chars = library.load_characters()
    return {"characters": [c.to_dict() for c in chars.values()]}


@app.get("/api/assets/character/{key}")
async def api_assets_character(key: str):
    char = library.get_character(key)
    if not char:
        raise HTTPException(404, f"Character '{key}' not found")
    return char.to_dict()


# ---------------------------------------------------------------------------
# API — Tasks
# ---------------------------------------------------------------------------

@app.get("/api/tasks/active")
async def api_tasks_active():
    return {"tasks": [_task_dict(t) for t in tasks.active()]}


@app.get("/api/tasks/history")
async def api_tasks_history():
    return {"tasks": tasks.history(20)}


@app.get("/api/tasks/{task_id}")
async def api_tasks_get(task_id: str):
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(404, f"Task '{task_id}' not found")
    return _task_dict(task)


@app.post("/api/tasks/{task_id}/cancel")
@limiter.limit("10/minute")
async def api_tasks_cancel(request: Request, task_id: str):
    if tasks.cancel(task_id):
        try:
            STOP_FILE.write_text("stop")
        except OSError as e:
            tasks.uncancel(task_id)
            return {"cancelled": False, "reason": str(e)}
        return {"cancelled": True}
    raise HTTPException(404, "Task not found or not running")


@app.post("/api/tasks/cancel-all")
@limiter.limit("10/minute")
async def api_tasks_cancel_all(request: Request):
    if tasks.cancel_all():
        try:
            STOP_FILE.write_text("stop")
        except OSError as e:
            tasks.uncancel()
            return {"cancelled": False, "reason": str(e)}
    return {"cancelled": True}


# ---------------------------------------------------------------------------
# API — Render / Redo / Stop
# ---------------------------------------------------------------------------

@app.post("/api/start")
@limiter.limit("3/minute")
async def api_start(request: Request, req: StartReq):
    if tasks.active():
        return {"started": False, "reason": "a task is already running"}
    if not any(c["chapter"] == req.chapter for c in _chapter_list()):
        return {"started": False, "reason": "chapter not found"}
    # M9: server-side preflight gate
    pf = await asyncio.to_thread(ep.preflight, req.chapter)
    if not pf:
        return {"started": False, "reason": _preflight_reason(req.chapter)}
    # Require services to be up before starting render (no auto_start in handler)
    svc = await async_services_check(fast_check=True)
    if not svc["ok"]:
        down = [k for k, v in svc["services"].items() if not v]
        return {"started": False, "reason": f"services down: {', '.join(down)} — press Start first"}
    ok, bal = token_bucket.spend(ini_config.token_cost_render())
    if not ok:
        return {"started": False,
                "reason": f"Not enough tokens (balance {bal}). Ask the admin to grant more."}

    def _run(task):
        try:
            if task.is_cancelled:
                return
            result = ep.produce_episode(req.chapter)
            if result is None:
                if ep.should_stop():
                    return {"ok": False, "reason": "stopped by user"}
                failed_at = getattr(ep, "_LAST_ASSEMBLY", {}).get("failed_at")
                if failed_at:
                    return {"ok": False, "reason": f"assembly failed at {failed_at} — see Live Log"}
                return {"ok": False, "reason": f"produce_episode returned None (gate/preflight failure){_last_progress_hint()} — see Live Log"}
            return result if isinstance(result, dict) else {"ok": True}
        except Exception:
            import traceback
            crash = ROOT / "render_crash.log"
            with open(crash, "a", encoding="utf-8") as f:
                f.write(f"\n=== {req.chapter} {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
                f.write(traceback.format_exc())
            ep.set_progress("error", 0, 1, "crashed, see render_crash.log")
            raise

    try:
        STOP_FILE.unlink(missing_ok=True)
        t = tasks.submit("render", req.chapter, _run)
    except (RuntimeError, OSError) as e:
        # Refund: the charge above happened before the submit, and a
        # capacity/lock failure used to burn the owner's tokens for a
        # render that never started.
        try:
            token_bucket.grant(ini_config.token_cost_render())
        except Exception:
            pass
        return {"started": False, "reason": str(e)}
    return {"started": True, "chapter": req.chapter, "task_id": t.id}


@app.post("/api/continue")
@limiter.limit("3/minute")
async def api_continue(request: Request):
    if tasks.active():
        return {"started": False, "reason": "a task is already running"}
    try:
        chapter = int((ROOT / "render_chapter").read_text().strip())
    except Exception:
        return {"started": False, "reason": "no interrupted chapter found"}

    # Preflight gate: don't queue GPU work that will fail preflight again.
    pf = await asyncio.to_thread(ep.preflight, chapter)
    if not pf:
        return {"started": False, "reason": _preflight_reason(chapter)}
    svc = await async_services_check(fast_check=True)
    if not svc["ok"]:
        down = [k for k, v in svc["services"].items() if not v]
        return {"started": False, "reason": f"services down: {', '.join(down)} — press Start first"}
    ok, bal = token_bucket.spend(ini_config.token_cost_render())
    if not ok:
        return {"started": False,
                "reason": f"Not enough tokens (balance {bal}). Ask the admin to grant more."}

    def _run(task):
        try:
            if task.is_cancelled:
                return
            result = ep.produce_episode(chapter, preserve=True)
            if result is None:
                if ep.should_stop():
                    return {"ok": False, "reason": "stopped by user"}
                failed_at = getattr(ep, "_LAST_ASSEMBLY", {}).get("failed_at")
                if failed_at:
                    return {"ok": False, "reason": f"assembly failed at {failed_at} — see Live Log"}
                return {"ok": False, "reason": f"produce_episode returned None (gate/preflight failure){_last_progress_hint()} — see Live Log"}
            return result if isinstance(result, dict) else {"ok": True}
        except Exception:
            import traceback
            crash = ROOT / "render_crash.log"
            with open(crash, "a", encoding="utf-8") as f:
                f.write(f"\n=== {chapter} {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
                f.write(traceback.format_exc())
            ep.set_progress("error", 0, 1, "crashed, see render_crash.log")
            raise

    try:
        STOP_FILE.unlink(missing_ok=True)
        t = tasks.submit("render", chapter, _run)
    except (RuntimeError, OSError) as e:
        try:
            token_bucket.grant(ini_config.token_cost_render())
        except Exception:
            pass
        return {"started": False, "reason": str(e)}
    return {"started": True, "chapter": chapter, "task_id": t.id}


@app.post("/api/redo")
@limiter.limit("3/minute")
async def api_redo(request: Request, req: RedoReq):
    if tasks.active():
        return {"started": False, "reason": "a task is already running"}
    if not any(c["chapter"] == req.chapter for c in _chapter_list()):
        return {"started": False, "reason": "chapter not found"}
    try:
        with open(ROOT / "scenes" / f"ch{req.chapter:03d}.json", encoding="utf-8") as f:
            nscenes = len(json.load(f))
    except Exception:
        return {"started": False, "reason": "no script for chapter"}
    if not (1 <= req.scene <= nscenes):
        return {"started": False, "reason": f"scene out of range 1-{nscenes}"}
    # Preflight gate: redo does GPU work too.
    pf = await asyncio.to_thread(ep.preflight, req.chapter)
    if not pf:
        return {"started": False, "reason": _preflight_reason(req.chapter)}
    svc = await async_services_check(fast_check=True)
    if not svc["ok"]:
        down = [k for k, v in svc["services"].items() if not v]
        return {"started": False, "reason": f"services down: {', '.join(down)} — press Start first"}
    ok, bal = token_bucket.spend(ini_config.token_cost_redo())
    if not ok:
        return {"started": False,
                "reason": f"Not enough tokens (balance {bal}). Ask the admin to grant more."}

    def _run(task):
        try:
            if task.is_cancelled:
                return
            result = ep.redo_scene(req.chapter, req.scene)
            if result is None:
                if ep.should_stop():
                    return {"ok": False, "reason": "stopped by user"}
                return {"ok": False, "reason": "redo_scene returned None (gate/preflight failure) — see Live Log"}
            return result if isinstance(result, dict) else {"ok": True}
        except Exception:
            import traceback
            crash = ROOT / "render_crash.log"
            with open(crash, "a", encoding="utf-8") as f:
                f.write(f"\n=== redo {req.chapter}/{req.scene} {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
                f.write(traceback.format_exc())
            ep.set_progress("error", 0, 1, "redo crashed, see render_crash.log")
            raise

    try:
        STOP_FILE.unlink(missing_ok=True)
        t = tasks.submit("redo", req.chapter, _run, scene=req.scene)
    except (RuntimeError, OSError) as e:
        try:
            token_bucket.grant(ini_config.token_cost_redo())
        except Exception:
            pass
        return {"started": False, "reason": str(e)}
    return {"started": True, "chapter": req.chapter, "scene": req.scene, "task_id": t.id}


@app.post("/api/stop")
@limiter.limit("10/minute")
async def api_stop(request: Request):
    cancelled = tasks.cancel_all()
    if not cancelled and not ep.render_alive():
        # nothing running — don't leave a STOP_FILE that aborts the next run
        try:
            STOP_FILE.unlink(missing_ok=True)
        except OSError:
            pass
        return {"stopped": False, "reason": "nothing to stop"}
    try:
        STOP_FILE.write_text("stop")
    except Exception as e:
        return {"stopped": False, "reason": str(e)}
    return {"stopped": True}


# ---------------------------------------------------------------------------
# API — Script Review
# ---------------------------------------------------------------------------

@app.post("/api/review")
@limiter.limit("10/minute")
async def api_review(request: Request, req: ReviewReq):
    scenes_file = ROOT / "scenes" / f"ch{req.chapter:03d}.json"
    if not scenes_file.exists():
        raise HTTPException(404, f"No script for chapter {req.chapter}")
    try:
        scenes = json.loads(scenes_file.read_text("utf-8"))
    except Exception as e:
        raise HTTPException(400, f"Failed to parse script: {e}")

    # Get known characters
    chars = library.load_characters()
    known = set(chars.keys())

    live = bool(tasks.active()) or ep.render_alive()
    result = await asyncio.to_thread(review_script, scenes, req.chapter, known, persist=not live)
    # Beat layer: annotate arcs without mutating the saved script.
    beats = beats_summary(scenes)
    return {**result.to_dict(), "beats": beats}


# ---------------------------------------------------------------------------
# API — Storyboard
# ---------------------------------------------------------------------------

@app.post("/api/storyboard/generate")
@limiter.limit("5/minute")
async def api_storyboard_generate(request: Request, req: StoryboardReq):
    scenes_file = ROOT / "scenes" / f"ch{req.chapter:03d}.json"
    if not scenes_file.exists():
        raise HTTPException(404, f"No script for chapter {req.chapter}")
    try:
        scenes = json.loads(scenes_file.read_text("utf-8"))
    except Exception as e:
        raise HTTPException(400, f"Failed to parse script: {e}")

    sb = generate_storyboard(req.chapter, scenes)
    out = save_storyboard(sb, storyboard_dir)
    return {**sb.to_dict(), "saved": str(out)}


@app.get("/api/storyboard/{chapter}")
async def api_storyboard_get(chapter: int):
    sb = load_storyboard(chapter, storyboard_dir)
    if not sb:
        raise HTTPException(404, f"No storyboard for chapter {chapter}")
    return sb.to_dict()


# ---------------------------------------------------------------------------
# API — Pins (commit-to-series: mark good frames so redo skips them)
# ---------------------------------------------------------------------------

PINS_FILE = ROOT / "pinned.json"


class PinReq(BaseModel):
    chapter: int
    scene: int
    still: str = ""
    note: str = ""


class PinDelReq(BaseModel):
    chapter: int
    scene: int


def _read_pins():
    try:
        with open(PINS_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


_pins_lock = threading.Lock()


def _write_pins(data: dict):
    # ponytail: unique temp name (a fixed ".tmp" collides with a concurrent
    # writer) and no FileExistsError branch — os.replace() overwrites by
    # definition, so that branch was unreachable AND would have DELETED
    # pinned.json if it ever fired. Callers hold _pins_lock for the
    # read-modify-write.
    tmp = PINS_FILE.with_name(f"{PINS_FILE.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, PINS_FILE)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


@app.get("/api/pins")
async def api_pins(chapter: int | None = None):
    data = _read_pins()
    if chapter is not None:
        return {"pins": data.get(f"ch{chapter:03d}", {})}
    return {"pins": data}


@app.post("/api/pins")
async def api_pins_add(req: PinReq):
    # read-modify-write under one lock — two concurrent pins used to
    # clobber each other's entry.
    with _pins_lock:
        data = _read_pins()
        ch_key = f"ch{req.chapter:03d}"
        cur = data.get(ch_key)
        if not isinstance(cur, dict):
            cur = {}
            data[ch_key] = cur
        cur[str(req.scene)] = {
            "still": req.still,
            "note": req.note,
            "pinned_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        _write_pins(data)
    return {"pinned": True, "chapter": req.chapter, "scene": req.scene}


@app.delete("/api/pins")
async def api_pins_del(req: PinDelReq):
    with _pins_lock:
        data = _read_pins()
        ch_key = f"ch{req.chapter:03d}"
        if ch_key in data and str(req.scene) in data[ch_key]:
            del data[ch_key][str(req.scene)]
            if not data[ch_key]:
                del data[ch_key]
            _write_pins(data)
            return {"unpinned": True}
    return {"unpinned": False, "reason": "not pinned"}


# ---------------------------------------------------------------------------
# API — Scenes (legacy compat)
# ---------------------------------------------------------------------------

@app.get("/api/scenes")
async def api_scenes(chapter: int = 1):
    scenes = library.load_scenes(chapter)
    return {"scenes": [s.to_dict() for s in scenes]}


@app.get("/api/characters")
async def api_characters():
    chars = library.load_characters()
    return {"characters": [c.to_dict() for c in chars.values()]}


@app.get("/api/rules")
async def api_rules():
    rules = {}
    try:
        for p in sorted((ROOT / "rules").glob("*.md")):
            rules[p.stem] = p.read_text(encoding="utf-8")
    except Exception:
        pass
    return {"rules": rules}


@app.get("/api/quality")
async def api_quality():
    try:
        with open(ROOT / "quality_log.json", encoding="utf-8") as f:
            hist = json.load(f)
        last = hist[-1] if hist else {}
    except Exception:
        last = {}
    try:
        with open(ROOT / "cost_log.json", encoding="utf-8") as f:
            costs = json.load(f)
    except Exception:
        costs = []
    return {"latest": last, "renders": len(costs)}


@app.get("/api/issues")
@limiter.limit("6/minute")
async def api_issues(request: Request):
    # Use cached services check instead of supervisor.check() which blocks on HTTP
    svc = _services_sync()
    issues = sup.open_issues()
    return {"live": bool(tasks.active()), "services": svc, **issues}


@app.post("/api/issues/resolve")
@limiter.limit("10/minute")
async def api_issues_resolve(request: Request, symptom: str = ""):
    """Clear unresolved criticals so preflight stops blocking renders.

    The ledger was write-only before this route: ep.preflight refuses to
    render while any critical is unresolved, and nothing could ever mark
    one resolved, so a single crash blocked every future render
    permanently. Omit `symptom` to clear all of them.
    """
    cleared = sup.resolve_critical(symptom or None)
    return {"resolved": cleared,
            "message": (f"cleared {cleared} critical(s)" if cleared
                        else "no matching unresolved criticals")}


@app.get("/api/audit")
async def api_audit():
    """Plain-language 'what should I do next?' report (Xia Director style)."""
    return audit_project(ROOT).to_dict()


# ---------------------------------------------------------------------------
# API — Camera Presets (cinema lens/focal/aperture → prompt modifiers)
# ---------------------------------------------------------------------------

@app.get("/api/camera-presets")
async def api_camera_presets():
    return all_presets()


# ---------------------------------------------------------------------------
# API — Gallery (all takes per scene: stills + clips, for browsing/picking)
# ---------------------------------------------------------------------------

@app.get("/api/gallery")
async def api_gallery(chapter: int = 1, scene: int = 1):
    """List every still and clip for a scene, for the generations gallery."""
    img_dir = ROOT / "images"
    ch = f"ch{chapter:03d}"
    sn = f"s{scene:02d}"

    if not img_dir.is_dir():
        return {"chapter": chapter, "scene": scene, "stills": [], "clips": []}

    # All stills for this scene (including b_ and c_ variants)
    stills = sorted(img_dir.glob(f"{ch}_{sn}_*.png"))
    # All clips
    clips = sorted(img_dir.glob(f"{ch}_{sn}*_an*.mp4"))
    if not clips:
        clips = sorted(img_dir.glob(f"{ch}_echo{scene:02d}.mp4"))
    if not clips:
        clips = sorted(img_dir.glob(f"{ch}_h3{scene:02d}.mp4"))
    if not clips:
        clips = sorted(img_dir.glob(f"{ch}_ltx{scene:02d}.mp4"))
    if not clips:
        clips = sorted(img_dir.glob(f"{ch}_{sn}*.mp4"))

    def _info(p):
        name = p.name
        # Classify variant
        variant = "main"
        if f"{sn}b_" in name:
            variant = "alt-b"
        elif f"{sn}c_" in name:
            variant = "alt-c"
        # Extract seed from name like ch001_s01_00001_.png
        seed = ""
        parts = name.split("_")
        for part in parts:
            if part.isdigit() and len(part) >= 4:
                seed = part
                break
        return {"name": name, "variant": variant, "seed": seed,
                "size": p.stat().st_size, "mtime": p.stat().st_mtime}

    return {
        "chapter": chapter, "scene": scene,
        "stills": [_info(p) for p in stills],
        "clips": [_info(p) for p in clips],
    }


# ---------------------------------------------------------------------------
# API — Caption (BLIP auto-describe), Models (local scan), Tokens (bucket)
# ---------------------------------------------------------------------------

class CaptionReq(BaseModel):
    image: str = ""  # images-dir filename or absolute path


@app.post("/api/caption")
async def api_caption(req: CaptionReq):
    """Auto-describe a still via local BLIP. "" when captioner unavailable."""
    name = (req.image or "").strip()
    if not name:
        raise HTTPException(400, "image must be a filename or path")
    p = Path(name)
    if not p.is_absolute():
        p = ROOT / "images" / name
    if not p.is_file():
        raise HTTPException(404, f"Image not found: {name}")
    if not captioner_mod.available():
        return {"caption": "", "available": False}
    return {"caption": captioner_mod.describe_image(p), "available": True}


@app.get("/api/models")
async def api_models():
    """Local .safetensors checkpoints visible to the pipeline."""
    try:
        ckpt = str(ep.CONFIG.get("checkpoint", ""))
    except Exception:
        ckpt = ""
    seen: dict[str, None] = {}
    for folder in (ROOT / "models", Path(ckpt).parent if ckpt else None):
        if not folder:
            continue
        try:
            if Path(folder).is_dir():
                for m in pipe_utils.get_all_local_models(str(folder)):
                    seen[m] = None
        except Exception:
            pass
    return {"models": sorted(seen), "active_checkpoint": ckpt}


@app.get("/api/tokens")
async def api_tokens():
    return token_bucket.status()


class TokenGrantReq(BaseModel):
    n: int = 0
    reason: str = ""


@app.post("/api/tokens/grant")
@limiter.limit("5/minute")
async def api_tokens_grant(request: Request, req: TokenGrantReq):
    n = max(0, int(req.n or 0))
    if not n:
        n = ini_config.token_grant_new_image()
    return {"balance": token_bucket.grant(n, req.reason), "granted": n}


# ---------------------------------------------------------------------------
# API — Beginner-safe settings (curated subset of config.json)
# ---------------------------------------------------------------------------

SETTINGS_SCHEMA = [
    {"key": "platform", "group": "Video", "label": "Platform",
     "hint": "youtube = widescreen 1920x1080, vertical = 9:16 phone format",
     "type": "select", "options": ["youtube", "vertical"]},
    {"key": "video_engine", "group": "Video", "label": "Motion engine",
     "hint": "h3 = MiniMax H3 Ref2VA int8 (sole motion engine; fast draft / final via Quality below)",
     "type": "select", "options": ["h3"]},
    {"key": "h3_steps", "group": "Video", "label": "Motion quality steps",
     "hint": "8 = PDD distilled (recommended). Per-scene override possible.",
     "type": "int", "min": 4, "max": 20},
    {"key": "subtitles", "group": "Video", "label": "Burn in captions",
     "hint": "Word-by-word captions in the video. Needs a render to take effect.",
     "type": "bool"},
    {"key": "kinetic_captions", "group": "Video", "label": "Animated (pop) captions",
     "hint": "Bouncy word-by-word style for Shorts. Only matters with captions on.",
     "type": "bool"},
    {"key": "shorts_enabled", "group": "Video", "label": "Also make vertical Shorts cut",
     "hint": "Auto-builds a 9:16 version after each episode.",
     "type": "bool"},
    {"key": "voice_speed", "group": "Voice", "label": "Voice speed",
     "hint": "1.0 = natural. Above 1.1 sounds chipmunked — don't.",
     "type": "float", "min": 0.8, "max": 1.2},
    {"key": "narration_only", "group": "Voice", "label": "Single narrator voice",
     "hint": "ON = one consistent narrator (recommended). OFF = per-character dialogue voices.",
     "type": "bool"},
    {"key": "lipsync_engine", "group": "Voice", "label": "Lip-sync engine",
     "hint": "echo = animate still portrait to voice (default). latentsync = sync lips on existing video clip. s2v = speech-to-video fallback.",
     "type": "select", "options": ["echo", "latentsync", "s2v"]},
    {"key": "echo_enabled", "group": "Voice", "label": "Animate talking heads",
     "hint": "Takes a still close-up face + voice audio → talking video. Best for portrait shots. Skips automatically when no face detected.",
     "type": "bool"},
    {"key": "music_volume", "group": "Audio", "label": "Music bed volume",
     "hint": "0 = silent tails (by design). 0.15 = gentle bed under voice.",
     "type": "float", "min": 0.0, "max": 0.5},
    {"key": "animation_style", "group": "Look", "label": "Animation style",
     "hint": "Prompt-level look for stills + motion on the same local model. Changing it regenerates stills.",
     "type": "select", "options": ["cinematic", "retro-cel", "painterly", "gothic", "noir", "soft"]},
    {"key": "image_seed_base", "group": "Look", "label": "Visual take",
     "hint": "Same script + same number = same pictures. Bump for a fresh look (e.g. 2000 -> 3000).",
     "type": "int", "min": 0, "max": 999999},
    {"key": "image_cfg", "group": "Look", "label": "Style strength",
     "hint": "5-6 is the sweet spot. 7+ oversaturates colors.",
     "type": "float", "min": 4.0, "max": 8.0},
    {"key": "face_check_enabled", "group": "Look", "label": "Head-in-frame check",
     "hint": "Needs a staged vision model; currently checks are skipped (prompt head-lock is the real net).",
     "type": "bool"},
    {"key": "face_check_max_reframes", "group": "Look", "label": "Max face fixes per episode",
     "hint": "Ceiling on extra picture renders. 4 is plenty.",
     "type": "int", "min": 2, "max": 6},
    {"key": "motion_prompt_extend", "group": "Advanced", "label": "AI motion prompt expansion",
     "hint": "Uses the text LLM to enrich motion detail. Off = faster, still good.",
     "type": "bool"},
    {"key": "h3_continuity_relay", "group": "Look", "label": "Continuity relay",
     "hint": "Feed the previous shot's last frame to H3 as a second reference so "
             "the face, hair, wardrobe and lighting carry across cuts. ON = "
             "fewer identity jumps; OFF = slightly faster.",
     "type": "bool"},
]


def _read_disk_config():
    try:
        with open(ROOT / "hermes-skill" / "scripts" / "config.json", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


@app.get("/api/settings")
async def api_settings_get():
    disk = _read_disk_config()
    values = {s["key"]: disk.get(s["key"], ep.CONFIG.get(s["key"])) for s in SETTINGS_SCHEMA}
    return {"schema": SETTINGS_SCHEMA, "values": values}


class SettingsReq(BaseModel):
    key: str
    value: object = None


@app.post("/api/settings")
@limiter.limit("10/minute")
async def api_settings_set(request: Request, req: SettingsReq):
    spec = next((s for s in SETTINGS_SCHEMA if s["key"] == req.key), None)
    if not spec:
        raise HTTPException(400, f"Setting '{req.key}' is not dashboard-editable")
    v = req.value
    try:
        t = spec["type"]
        if t == "bool":
            if isinstance(v, str):
                v = v.lower() in ("1", "true", "yes", "on")
            v = bool(v)
        elif t == "int":
            v = int(v)
            v = max(spec["min"], min(spec["max"], v))
        elif t == "float":
            v = float(v)
            v = max(spec["min"], min(spec["max"], v))
        elif t == "select":
            if v not in spec["options"]:
                raise HTTPException(400, f"Must be one of {spec['options']}")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, f"Bad value for {req.key}")
    cfg_path = ROOT / "hermes-skill" / "scripts" / "config.json"
    try:
        disk = _read_disk_config()
        disk[req.key] = v
        ep._atomic_write_json(cfg_path, disk, indent=2)
    except Exception as e:
        raise HTTPException(500, f"Could not save config: {e}")
    live_applied = True
    if _live_render():
        live_applied = False  # disk saved; live render keeps its snapshot
    else:
        try:
            ep.CONFIG[req.key] = v  # live-update the running server
        except Exception:
            live_applied = False
    return {"saved": {req.key: v}, "live_applied": live_applied}


# ---------------------------------------------------------------------------
# API — YAML Config (two-tier model configs, ComfyUI patching)
# ---------------------------------------------------------------------------

@app.get("/api/config/yaml")
async def api_yaml_config():
    """Full merged YAML config (cascading files + env)."""
    return YAML_CFG


@app.get("/api/config/engine")
async def api_active_engine():
    """Active engine + quality tier with resolved model params."""
    return yaml_config.get_active_engine_config(YAML_CFG)


class EngineConfigReq(BaseModel):
    engine: str = "h3"  # h3 only (MiniMax H3 Ref2VA int8)
    quality: str = "fast"  # fast | final


@app.post("/api/config/engine")
async def api_set_engine(req: EngineConfigReq):
    """Switch active engine / quality tier for next render."""
    if req.engine not in ("h3",):
        raise HTTPException(400, "engine must be h3")
    if req.quality not in ("fast", "final"):
        raise HTTPException(400, "quality must be fast or final")
    YAML_CFG.setdefault("generation", {})["video_engine"] = req.engine
    YAML_CFG["generation"]["quality"] = req.quality
    # Persist to disk (first available yaml in cascade)
    for name in ("config.yaml", "local.yaml", "dev.yaml"):
        p = ROOT / "hermes-skill" / "scripts" / "pipeline" / name
        if p.exists():
            try:
                import yaml as _yaml
                data = _yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                data.setdefault("generation", {})["video_engine"] = req.engine
                data["generation"]["quality"] = req.quality
                p.write_text(_yaml.dump(data, sort_keys=False), encoding="utf-8")
                break
            except Exception:
                pass
    return {"video_engine": req.engine, "quality": req.quality}


# ---------------------------------------------------------------------------
# API — Preflight (beginner-readable render readiness)
# ---------------------------------------------------------------------------

@app.get("/api/preflight")
@limiter.limit("30/minute")
async def api_preflight(request: Request, chapter: int = 1):
    svc = await async_services_check(fast_check=True)
    ok, status = svc["ok"], svc["services"]
    txt = ROOT / "chapters" / f"Chapter_{chapter}.txt"
    if not txt.exists():
        alt = sorted((ROOT / "chapters").glob(f"*{chapter}*.txt"))
        txt = alt[0] if alt else None
    scenes_file = ROOT / "scenes" / f"ch{chapter:03d}.json"
    hints = []
    if not ok:
        down = [k for k, v in status.items() if not v]
        hints.append(f"These need starting: {', '.join(down)} — press 'Start all services'.")
    if not txt:
        hints.append(f"No chapter text found for Ch {chapter}.")
    if not scenes_file.exists():
        hints.append("No script yet — one will be written on first render (takes a few minutes).")
    pf = (await asyncio.to_thread(ep.preflight, chapter)) if (txt and ok) else False
    if txt and ok and not pf:
        approval = _approval_hints(chapter)
        if approval:
            hints.extend(approval)
        else:
            hints.append("Preflight found a problem — see Live Log / issues in System.")
    rights = check_rights(ROOT)
    director_path = ROOT / "scenes" / f"ch{chapter:03d}_director.json"
    director = check_director_package(ROOT, chapter) if director_path.exists() else {"ok": True, "detail": "will be generated on first render"}
    approvals = [
        {"item": "rights", "ok": bool(rights.get("ok")),
         "detail": rights.get("detail", ""),
         "blockers": rights.get("blockers", [])},
        {"item": "director", "ok": bool(director.get("ok")),
         "detail": director.get("detail", ""),
         "exists": director_path.exists()},
    ]
    rights_ok = bool(rights.get("ok"))
    director_ok = bool(director.get("ok"))
    ready = bool(txt and ok and pf and rights_ok and director_ok)
    return {"ready": ready, "services": status, "services_ok": ok,
            "chapter_text": bool(txt), "script_ready": scenes_file.exists(),
            "preflight_ok": pf, "hints": hints, "approvals": approvals,
            "rights_ok": rights_ok, "director_ok": director_ok}


class ApproveReq(BaseModel):
    item: str  # rights | director
    chapter: int = 1


@app.post("/api/approve")
@limiter.limit("10/minute")
async def api_approve(request: Request, req: ApproveReq):
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    if req.item == "rights":
        m = load_rights_manifest(ROOT)
        _approve_rights_manifest(m, now)
        ok, blockers, _ = preflight_rights_gate(m)
        return {"ok": ok, "item": "rights", "blockers": blockers}
    if req.item == "director":
        dp = ROOT / "scenes" / f"ch{req.chapter:03d}_director.json"
        pkg = load_director_package(ROOT / "scenes", req.chapter)
        if pkg is None:
            return {"ok": False, "reason": f"No director package for Ch {req.chapter} yet — render once to generate it"}
        if pkg.get("version") == "placeholder":
            return {"ok": False, "reason": "Director package is a placeholder — generate real content first"}
        pkg["owner_approved"] = True
        pkg["approved_by"] = "owner"
        pkg["approved_at"] = now
        save_director_package(pkg, ROOT / "scenes", req.chapter, force=True)
        return {"ok": True, "item": "director", "chapter": req.chapter}
    return {"ok": False, "reason": f"unknown approval item: {req.item}"}

class ApproveAllReq(BaseModel):
    chapters: list[int] = []

@app.post("/api/approve-all")
@limiter.limit("5/minute")
async def api_approve_all(request: Request, req: ApproveAllReq):
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    chapters = req.chapters or [d["chapter"] for d in _chapter_list()]
    approved_dirs = []
    m = load_rights_manifest(ROOT)
    _approve_rights_manifest(m, now)
    for chapter in chapters:
        dp = ROOT / "scenes" / f"ch{chapter:03d}_director.json"
        if not dp.exists():
            continue
        pkg = load_director_package(ROOT / "scenes", chapter)
        if pkg is None or pkg.get("version") == "placeholder":
            continue
        if not pkg.get("owner_approved"):
            pkg["owner_approved"] = True
            pkg["approved_by"] = "owner"
            pkg["approved_at"] = now
            save_director_package(pkg, ROOT / "scenes", chapter, force=True)
            approved_dirs.append(chapter)
    return {"ok": True, "approved_director": approved_dirs, "rights": True}

@app.post("/api/services/start")
@limiter.limit("2/minute")
async def api_services_start(request: Request):
    if tasks.active():
        return {"started": False, "reason": "a task is already running"}

    def _run(task):
        if task.is_cancelled:
            return
        ok, status = ep.ensure_services(auto_start=True)
        return {"ok": ok, "reason": "" if ok else "services unavailable",
                "services": status}

    try:
        t = tasks.submit("services", 0, _run)
    except (RuntimeError, OSError) as e:
        return {"started": False, "reason": str(e)}
    return {"started": True, "task_id": t.id}


# ---------------------------------------------------------------------------
# API — Scene status (per-scene artifacts + redo)
# ---------------------------------------------------------------------------

@app.get("/api/scenes/status")
async def api_scenes_status(chapter: int = 1):
    sf = ROOT / "scenes" / f"ch{chapter:03d}.json"
    if not sf.exists():
        raise HTTPException(404, f"No script for chapter {chapter}")
    try:
        scenes = json.loads(sf.read_text(encoding="utf-8"))
        if isinstance(scenes, dict):
            scenes = scenes.get("scenes", [])
    except Exception as e:
        raise HTTPException(400, f"Failed to parse script: {e}")
    out = []
    for i, s in enumerate(scenes):
        if not isinstance(s, dict):
            continue
        num = s.get("scene_number", i + 1)
        stills = [p for p in (ROOT / "images").glob(f"ch{chapter:03d}_s{num:02d}_*.png")
                  if f"s{num:02d}b_" not in p.name and f"s{num:02d}c_" not in p.name]
        clips = [p for p in (ROOT / "images").glob(f"ch{chapter:03d}_*an{num:02d}.mp4")]
        if not clips:
            clips = [p for p in (ROOT / "images").glob(f"ch{chapter:03d}_echo{num:02d}.mp4")]
        if not clips:
            clips = [p for p in (ROOT / "images").glob(f"ch{chapter:03d}_h3{num:02d}.mp4")]
        if not clips:
            clips = [p for p in (ROOT / "images").glob(f"ch{chapter:03d}_ltx{num:02d}.mp4")]
        voice = ROOT / "voice" / f"ch{chapter:03d}_s{num:02d}.wav"
        echofail = (ROOT / "images" / f"ch{chapter:03d}_echofail{num:02d}.flag").exists()
        line = s.get("narration") or s.get("dialogue") or ""
        out.append({"scene": num,
                    "has_still": bool(stills), "has_clip": bool(clips),
                    "has_voice": voice.exists(), "no_face": echofail,
                    "grip": scene_grip(str(line), num == 1),
                    "shot": s.get("shot_size", ""), "mood": s.get("mood", ""),
                    "characters": s.get("characters", []),
                    "line": str(line)[:120]})
    return {"chapter": chapter, "scenes": out}


# ---------------------------------------------------------------------------
# API — Workbench (Toonflow-style: plan → storyboard → production → output)
# ---------------------------------------------------------------------------

def _live_render():
    return bool(tasks.active()) or ep.render_alive()


def _canonical_videos(chapter):
    out = []
    for p in sorted((ROOT / "videos").glob(f"ch{chapter:03d}_*.mp4"),
                    key=lambda q: q.stat().st_mtime):
        if ".candidate." in p.name or re.search(r"\.v\d+\.mp4$", p.name):
            continue
        out.append(p.name)
    return out


SCENE_EDITABLE = {"narration", "dialogue", "image_prompt", "shot_size",
                  "camera_move", "mood", "angle", "animation_hint",
                  "animation_style", "camera_lens", "camera_focal", "camera_aperture"}


class SceneUpdateReq(BaseModel):
    chapter: int
    scene: int
    fields: dict = {}


@app.get("/api/workbench")
async def api_workbench(chapter: int = 1):
    sf = ROOT / "scenes" / f"ch{chapter:03d}.json"
    if not sf.exists():
        raise HTTPException(404, f"No script for chapter {chapter}")
    try:
        scenes = json.loads(sf.read_text(encoding="utf-8"))
        if isinstance(scenes, dict):
            scenes = scenes.get("scenes", [])
    except Exception as e:
        raise HTTPException(400, f"Failed to parse script: {e}")
    try:
        status = (await api_scenes_status(chapter))["scenes"]
    except Exception:
        status = []
    stat = {s["scene"]: s for s in status if isinstance(s, dict)}
    pins = _read_pins().get(f"ch{chapter:03d}", {})
    cards = []
    for i, s in enumerate(scenes):
        if not isinstance(s, dict):
            continue
        num = s.get("scene_number", i + 1)
        st = stat.get(num, {})
        stills = [p for p in (ROOT / "images").glob(f"ch{chapter:03d}_s{num:02d}_*.png")
                  if f"s{num:02d}b_" not in p.name and f"s{num:02d}c_" not in p.name]
        # filenames end in uuid4().hex, so sorted()[-1] is a RANDOM still.
        # Newest by mtime, same rule as the producer's _newest().
        newest = max(stills, key=lambda p: (p.stat().st_mtime, p.name)) if stills else None
        cards.append({"scene": num,
                      "narration": s.get("narration", ""), "dialogue": s.get("dialogue", ""),
                      "image_prompt": s.get("image_prompt", ""),
                      "shot_size": s.get("shot_size", ""), "camera_move": s.get("camera_move", ""),
                      "mood": s.get("mood", ""), "angle": s.get("angle", ""),
                      "animation_hint": s.get("animation_hint", ""),
                      "animation_style": s.get("animation_style", ""),
                      "camera_lens": s.get("camera_lens", ""),
                      "camera_focal": s.get("camera_focal", ""),
                      "camera_aperture": s.get("camera_aperture", ""),
                      "characters": s.get("characters", []),
                      "still": newest.name if newest else None,
                      "has_clip": bool(st.get("has_clip")), "has_voice": bool(st.get("has_voice")),
                      "no_face": bool(st.get("no_face")), "pinned": str(num) in pins})
    try:
        with open(ROOT / "quality_log.json", encoding="utf-8") as f:
            hist = json.load(f)
        quality = next((e for e in reversed(hist)
                        if isinstance(e, dict) and e.get("chapter") == chapter), {})
    except Exception:
        quality = {}
    return {"chapter": chapter, "scenes": cards,
            "pins": pins, "videos": _canonical_videos(chapter),
            "quality": quality, "live": _live_render(),
            "styles": sorted(ep.ANIMATION_STYLES)}


@app.post("/api/scene/update")
async def api_scene_update(req: SceneUpdateReq):
    if not isinstance(req.fields, dict) or not req.fields:
        raise HTTPException(400, "fields must be a non-empty object")
    bad = set(req.fields) - SCENE_EDITABLE
    if bad:
        raise HTTPException(400, f"Not editable: {sorted(bad)}")
    if _live_render():
        raise HTTPException(409, "A render is live — editing is disabled until it finishes")
    sf = ROOT / "scenes" / f"ch{req.chapter:03d}.json"
    if not sf.exists():
        raise HTTPException(404, f"No script for chapter {req.chapter}")
    try:
        scenes = json.loads(sf.read_text(encoding="utf-8"))
        if isinstance(scenes, dict):
            scenes = scenes.get("scenes", [])
    except Exception as e:
        raise HTTPException(400, f"Failed to parse script: {e}")
    if not isinstance(scenes, list):
        raise HTTPException(400, "Script root must be a scene list")
    target = next((s for s in scenes
                   if isinstance(s, dict) and s.get("scene_number") == req.scene), None)
    if target is None:
        raise HTTPException(404, f"Scene {req.scene} not found")
    for k, v in req.fields.items():
        if not isinstance(v, str) or len(v) > 4000:
            raise HTTPException(400, f"Bad value for {k}: must be a short string")
        if k == "animation_style" and v and v not in ep.ANIMATION_STYLES:
            raise HTTPException(400, f"Unknown animation_style: {v}")
        target[k] = v.strip()
    # ponytail: unique temp name — a fixed ".tmp" collides with a concurrent
    # writer, and os.replace() overwrites by definition so no unlink-retry
    # is needed (and none should exist: it would delete the script).
    tmp = sf.with_name(f"{sf.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(scenes, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, sf)
    except Exception as e:
        raise HTTPException(500, f"Could not save script: {e}")
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
    return {"updated": True, "chapter": req.chapter, "scene": req.scene}


# ---------------------------------------------------------------------------
# API — Self-improvement review (ledger + proposals)
# ---------------------------------------------------------------------------

def _load_json(name, default):
    try:
        p = ROOT / name
        if p.exists():
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return default
    except Exception:
        return default


@app.get("/api/tuning")
async def api_tuning():
    ledger = _load_json("tuning_ledger.json", [])
    props = _load_json("tuning_proposals.json", [])
    hist = _load_json("quality_log.json", [])
    trend = [{"chapter": e.get("chapter"), "score": e.get("score"),
              "image": e.get("avg_image"), "audio": e.get("avg_audio"),
              "at": e.get("timestamp")} for e in hist[-12:] if isinstance(e, dict)]
    pend_ledger = [e for e in ledger if isinstance(e, dict) and e.get("outcome") == "proposed"][-10:]
    recent = [e for e in ledger if isinstance(e, dict)][-10:]
    pend_props = [p for p in props if isinstance(p, dict) and p.get("status") == "pending"]
    return {"ledger_proposed": pend_ledger, "ledger_recent": recent,
            "proposals": pend_props, "trend": trend}


class TuningLedgerReq(BaseModel):
    render_idx: int
    param: str
    action: str = "accept"


@app.post("/api/tuning/ledger")
async def api_tuning_ledger(req: TuningLedgerReq):
    """Human gate for proposed GPU-spend knobs. Only face_budget is executable:
    writes face_check_max_reframes (bounded 2..6) into config + live CONFIG."""
    if req.param != "face_budget" or req.action != "accept":
        raise HTTPException(400, "Only face_budget proposals can be accepted here")
    ledger = _load_json("tuning_ledger.json", [])
    target = next((e for e in ledger
                   if isinstance(e, dict) and e.get("param") == "face_budget"
                   and e.get("render_idx") == req.render_idx
                   and e.get("outcome") == "proposed"), None)
    if not target:
        raise HTTPException(404, "Proposal not found or already handled")
    new = max(2, min(6, int(target.get("new", 4))))
    cfg_path = ROOT / "hermes-skill" / "scripts" / "config.json"
    try:
        disk = _read_disk_config()
        disk["face_check_max_reframes"] = new
        ep._atomic_write_json(cfg_path, disk, indent=2)
    except Exception as e:
        raise HTTPException(500, f"Could not save config: {e}")
    try:
        ep.CONFIG["face_check_max_reframes"] = new
    except Exception:
        pass
    target["outcome"] = "accepted"
    try:
        ep._atomic_write_json(ROOT / "tuning_ledger.json", ledger[-200:], indent=2)
    except Exception:
        pass
    return {"accepted": {"face_check_max_reframes": new}}


class TuningProposalReq(BaseModel):
    key: str
    action: str = "dismiss"


@app.post("/api/tuning/proposal")
async def api_tuning_proposal(req: TuningProposalReq):
    """Acknowledge a text proposal (accept = 'I did it', dismiss = 'not now').
    Neither auto-changes the pipeline — that is the point."""
    if req.action not in ("accept", "dismiss"):
        raise HTTPException(400, "action must be accept or dismiss")
    props = _load_json("tuning_proposals.json", [])
    target = next((p for p in props
                   if isinstance(p, dict) and p.get("key") == req.key
                   and p.get("status") == "pending"), None)
    if not target:
        raise HTTPException(404, "Proposal not found or already handled")
    target["status"] = "accepted" if req.action == "accept" else "dismissed"
    try:
        ep._atomic_write_json(ROOT / "tuning_proposals.json", props[-200:], indent=2)
    except Exception as e:
        raise HTTPException(500, f"Could not save: {e}")
    return {"updated": {req.key: target["status"]}}
# ---------------------------------------------------------------------------
# Web UI — v3 only (NiceGUI, mounted in __main__). "/" redirects there.
# ---------------------------------------------------------------------------

@app.get("/")
async def index():
    return RedirectResponse("/v3/", status_code=307)


if __name__ == "__main__":
    try:
        from nicegui_dashboard import mount_v3
        mount_v3(app)
        print("  [v3] combined dashboard at http://127.0.0.1:8000/v3/")
    except Exception as e:
        print(f"  [WARN] /v3 dashboard unavailable ({e})")
    uvicorn.run(app, host="127.0.0.1", port=8000)
