"""Anime app server -- AutoClip-style novel -> YouTube episode creator.

MoneyPrinterTurbo-style single page (params left, progress/preview/history
right) over a small job API. Rendering itself stays in episode_producer.py
(run as a subprocess by jobs.JobStore); this server only creates jobs,
reports health of llama/ComfyUI/TTS, serves results, and packs publish kits.

Run:  python -m uvicorn server:app --host 127.0.0.1 --port 8010
      (from this folder, or double-click run.bat)
"""
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

import clients
import setup as setup_mod
from jobs import (SCRIPTS, JobStore, chapter_numbers, find_output,
                  novels_module)
from supervisor import Supervisor

HERE = Path(__file__).resolve().parent
STATIC_INDEX = HERE / "static" / "index.html"
KIT_DIR = HERE / "kits"
POLL_AFTER_SEC = 3


class CreateJobReq(BaseModel):
    novel: str
    chapter: int = Field(gt=0)
    end_chapter: int | None = None  # batch: every existing chapter in [chapter, end]
    quality: str | None = None  # "fast" | "final"; applied via dashboard
    platform: str = "youtube"  # youtube|landscape|tiktok|vertical|reels|shorts


PLATFORM_CHOICES = {"youtube", "landscape", "tiktok", "vertical",
                    "reels", "shorts"}


class CreateNovelReq(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class RedoReq(BaseModel):
    novel: str
    chapter: int = Field(gt=0)
    scene: int = Field(gt=0)


class PreviewReq(BaseModel):
    text: str = Field(min_length=1, max_length=600)
    speed: float = 1.0


class SetupApplyReq(BaseModel):
    # None (omitted) = keep the template value; explicit "" clears it.
    # The wizard JS omits blank fields, so first-run defaults survive.
    llama_exe: str | None = None
    llm_gguf: str | None = None
    llm_vlm_gguf: str | None = None
    llm_vlm_mmproj: str | None = None
    comfy_exe: str | None = None
    comfyui_input: str | None = None
    comfyui_output: str | None = None
    comfyui_output_fallback: str | None = None


class StartServicesReq(BaseModel):
    llama: bool = True
    tts: bool = True
    comfyui: bool = True
    dashboard: bool = False


def _get_novel_or_404(novel_id, root=None):
    novel = novels_module().get_novel(novel_id, root=root)
    if novel is None:
        raise HTTPException(404, f"unknown novel: {novel_id}")
    return novel


def _fallback_copy(title, chapter, excerpt):
    return {
        "title": f"{title} — Chapter {chapter} | Anime",
        "description": (f"Anime adaptation of {title}, chapter {chapter}.\n\n"
                        f"{excerpt[:600]}\n"),
        "hashtags": [title.replace(" ", ""), "anime", "lightnovel"],
    }


def _resolved_output(job, root=None):
    """(episode path, novel) if the job's file exists inside the novel's
    videos dir, else (None, None). The DB-stored path is ours, but verify
    containment anyway so a stale/tampered row can never serve arbitrary
    files (same rule /api/outputs already applies)."""
    output = Path(job["output"]) if job.get("output") else find_output(
        job["novel"], job["chapter"], root=root,
        platform=job.get("platform") or "youtube")
    if not output or not Path(output).is_file():
        return None, None
    novel = novels_module().get_novel(job["novel"], root=root)
    if novel is None:
        return None, None
    target = Path(output).resolve()
    if novel.videos_dir().resolve() not in target.parents:
        return None, None
    return target, novel


def build_kit(job, root=None, kit_dir=None, refresh=False):
    """ZIP: episode mp4 + cover.jpg + copy.txt + subs.srt? + script.json?.

    refresh=True bypasses the cache (a kit built while llama/ffmpeg were
    down keeps its gaps until an input file changes)."""
    output, novel = _resolved_output(job, root=root)
    if output is None:
        raise FileNotFoundError("no episode file for this job yet")
    kit_dir = Path(kit_dir or KIT_DIR)
    kit_dir.mkdir(parents=True, exist_ok=True)
    dest = kit_dir / f"{job['id']}.zip"
    srt = output.with_suffix(".srt")
    script = novel.scenes_dir() / f"ch{job['chapter']:03d}.json"
    # Cache is stale if ANY input is newer than the kit (mp4 alone missed
    # regenerated subs/scenes). A kit built while ffmpeg/llama were down
    # keeps its gaps until an input changes -- refresh=1 forces a rebuild.
    newest = output.stat().st_mtime
    for extra in (srt, script):
        if extra.is_file():
            newest = max(newest, extra.stat().st_mtime)
    if not refresh and dest.is_file() and dest.stat().st_mtime >= newest:
        return dest

    chapter_file = novel.chapter_file(job["chapter"])
    excerpt = ""
    if chapter_file:
        try:
            excerpt = chapter_file.read_text(encoding="utf-8", errors="replace")
        except Exception:
            pass
    copy = clients.llm_publish_copy(novel.title, excerpt) or _fallback_copy(
        novel.title, job["chapter"], excerpt)
    copy_txt = (f"TITLE\n{copy['title']}\n\nDESCRIPTION\n{copy['description']}\n\n"
                f"HASHTAGS\n" + " ".join(
                    "#" + h.lstrip("#").replace(" ", "")
                    for h in copy["hashtags"] if h.strip()) + "\n")

    ffmpeg = shutil.which("ffmpeg")
    missing = []
    # Unique tmp per build: concurrent kit requests for the same job must
    # not share one scratch file (fixed name + Windows replace = WinError 32).
    tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.tmp")
    with tempfile.TemporaryDirectory() as td:
        cover = None
        if ffmpeg:
            cand = Path(td) / "cover.jpg"
            try:
                r = subprocess.run(
                    [ffmpeg, "-y", "-ss", "5", "-i", str(output), "-frames:v", "1",
                     "-vf", "scale=1280:720:force_original_aspect_ratio=increase,"
                            "crop=1280:720", "-q:v", "3", str(cand)],
                    capture_output=True, timeout=120)
            except Exception:
                r = None  # hung/crashed ffmpeg degrades to "no cover", not a 500
            if r is not None and r.returncode == 0 and cand.is_file():
                cover = cand
        if cover is None:
            missing.append("cover.jpg (ffmpeg frame extract failed)")
        if not srt.is_file():
            missing.append("subs.srt (no sidecar written by the producer)")
        if not script.is_file():
            missing.append("script.json (no scenes file)")
        manifest = "".join(f"missing: {m}\n" for m in missing)
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(output, arcname=output.name)
            if cover:
                z.write(cover, arcname="cover.jpg")
            if srt.is_file():
                z.write(srt, arcname="subs.srt")
            if script.is_file():
                z.write(script, arcname="script.json")
            z.writestr("copy.txt", copy_txt + ("\n" + manifest if manifest else ""))
    # Atomic publish; a reader streaming the previous kit can block the
    # replace on Windows -- retry briefly, then fall back to the old kit.
    try:
        for attempt in range(4):
            try:
                tmp.replace(dest)
                break
            except PermissionError:
                if attempt == 3:
                    if dest.is_file():
                        return dest
                    raise
                time.sleep(0.3)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
    return dest


_grip_fn = None
_grip_tried = False
_grip_lock = threading.Lock()


def _scene_grip(line, first):
    """pipeline.viral_narration.scene_grip, loaded by path (stdlib-only
    module; same trick as novels.py). None when unavailable -- the
    storyboard degrades to no grip score instead of failing."""
    global _grip_fn, _grip_tried
    if not _grip_tried:
        # Lock + recheck: concurrent first calls (threadpool) must not
        # exec the module twice or observe the half-loaded state. The
        # flag is set only under the lock, after the attempt finished.
        with _grip_lock:
            if not _grip_tried:
                _grip_tried = True
                try:
                    import importlib.util
                    import sys as _sys
                    path = SCRIPTS / "pipeline" / "viral_narration.py"
                    spec = importlib.util.spec_from_file_location(
                        "anime_viral", path)
                    mod = importlib.util.module_from_spec(spec)
                    _sys.modules[spec.name] = mod
                    spec.loader.exec_module(mod)
                    _grip_fn = mod.scene_grip
                except Exception:
                    _grip_fn = None
    if _grip_fn is None:
        return None
    try:
        return _grip_fn(str(line), bool(first))
    except Exception:
        return None


def _redo_detail(body):
    """Human text from a dashboard redo body of unknown shape: FastAPI
    {"detail": ...}, slowapi {"error": ...}, redo {"reason": ...}, a
    validation list, or a non-dict JSON value. Capped for the UI."""
    if isinstance(body, dict):
        detail = body.get("detail", body.get("error", body.get("reason")))
    else:
        detail = body
    if isinstance(detail, list):
        detail = "; ".join(str(x.get("msg") or x) if isinstance(x, dict)
                            else str(x) for x in detail)
    return str(detail)[:500] if detail else ""


def create_app(store=None, root=None, kit_dir=None, service_starter=None,
               supervisor_enabled=None):
    # Lazy default store: merely importing this module (uvicorn server:app,
    # or the test suite) must not open the production jobs.db -- JobStore's
    # boot recovery would mark a genuinely running job "interrupted".
    holder = {"store": store}
    injected_store = store is not None
    sup_holder = {"sup": None}

    def get_store():
        if holder["store"] is None:
            holder["store"] = JobStore(root=root,
                                       quality_applier=clients.apply_quality)
            app.state.store = holder["store"]
        return holder["store"]

    def get_supervisor():
        if sup_holder["sup"] is None:
            sup_holder["sup"] = Supervisor(store=get_store(), root=root)
        return sup_holder["sup"]

    def supervisor_on():
        # Real runs (uvicorn server:app, no injected store) supervise by
        # default; tests inject a store and stay quiet unless they ask.
        # ANIME_APP_SUPERVISOR=0/1 overrides either way.
        if supervisor_enabled is not None:
            return bool(supervisor_enabled)
        env = os.environ.get("ANIME_APP_SUPERVISOR")
        if env is not None:
            return env != "0"
        return not injected_store

    @asynccontextmanager
    async def lifespan(app):
        get_store().start()
        if supervisor_on():
            get_supervisor().start()
        yield
        if sup_holder["sup"] is not None:
            sup_holder["sup"].stop()
        get_store().stop()

    app = FastAPI(title="Anime App", lifespan=lifespan)
    app.state.store = holder["store"]
    app.state.root = root
    app.state.kit_dir = kit_dir

    @app.get("/")
    def index():
        return FileResponse(STATIC_INDEX, media_type="text/html")

    @app.get("/api/health")
    def health():
        return clients.health()

    @app.get("/api/setup/status")
    def setup_status():
        return setup_mod.detect(root=root)

    @app.post("/api/setup/apply")
    def setup_apply(req: SetupApplyReq):
        fields = {k: v for k, v in req.model_dump().items() if v is not None}
        try:
            cfg, warnings = setup_mod.apply(root=root, fields=fields)
        except Exception as e:
            raise HTTPException(500, f"applying settings failed: {e}")
        return {"applied": True, "warnings": warnings,
                "quality": cfg.get("quality", "fast")}

    @app.post("/api/services/start")
    def services_start(req: StartServicesReq):
        want = req.model_dump()
        if service_starter is not None:
            return service_starter(want)
        return setup_mod.start_services(root=root, want=want)

    @app.get("/api/novels")
    def novels():
        out = []
        for n in novels_module().list_novels(root=root):
            art = n.art_direction if isinstance(
                getattr(n, "art_direction", None), dict) else {}
            out.append({"id": n.id, "title": n.title, "legacy": bool(n.legacy),
                        "style": str(art.get("style") or ""),
                        "chapters": chapter_numbers(n)})
        return out

    @app.get("/api/novels/{novel_id}/chapters")
    def chapters(novel_id: str):
        return chapter_numbers(_get_novel_or_404(novel_id, root=root))

    @app.get("/api/novels/{novel_id}/chapters/{chapter}/scenes")
    def chapter_scenes(novel_id: str, chapter: int):
        """Storyboard status, mirroring pipeline_server /api/scenes/status
        globs exactly (still = newest A-still, clip = an/echo/h3, voice wav).
        Read-only: state comes from the producer's own files, so the view is
        correct whether or not the dashboard is up."""
        novel = _get_novel_or_404(novel_id, root=root)
        sf = novel.scenes_dir() / f"ch{chapter:03d}.json"
        if not sf.is_file():
            raise HTTPException(404, f"no script for chapter {chapter} yet "
                                     "(render it once, or start a job)")
        try:
            scenes = json.loads(sf.read_text(encoding="utf-8"))
            if isinstance(scenes, dict):
                scenes = scenes.get("scenes", [])
        except Exception as e:
            raise HTTPException(400, f"unparsable script for chapter {chapter}: {e}")
        # One directory listing for the whole chapter (the dashboard globs
        # per scene; the globs are the parity contract, the rescans are not).
        # fnmatch.fnmatch normcases on Windows like Path.glob, so matching
        # stays case-insensitive there and sensitive elsewhere, as before.
        idir = novel.images_dir()
        try:
            names = [p.name for p in idir.iterdir()]
        except OSError:
            names = []
        out = []
        for i, s in enumerate(scenes if isinstance(scenes, list) else []):
            if not isinstance(s, dict):
                continue
            # scene_number is producer-written JSON: "abc"/null/-2/a dict
            # must degrade to the positional number, never 500 (int() cast).
            raw_num = s.get("scene_number", i + 1)
            try:
                num = int(raw_num)
                if isinstance(raw_num, bool) or num < 1:
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                num = i + 1
            still_cands = [nm for nm in names
                           if fnmatch.fnmatch(
                               nm, f"ch{chapter:03d}_s{num:02d}_*.png")
                           and f"s{num:02d}b_" not in nm
                           and f"s{num:02d}c_" not in nm]
            still_name = None
            if still_cands:
                scored = []
                for nm in still_cands:
                    try:
                        # (mtime, name): dashboard workbench tie-break;
                        # mtime alone left ties to glob order.
                        scored.append(((idir / nm).stat().st_mtime, nm))
                    except OSError:
                        pass  # vanished mid-scan; others still usable
                still_name = max(scored)[1] if scored else still_cands[0]
            has_clip = any(
                fnmatch.fnmatch(nm, pat)
                for pat in (f"ch{chapter:03d}_*an{num:02d}.mp4",
                            f"ch{chapter:03d}_echo{num:02d}.mp4",
                            f"ch{chapter:03d}_h3{num:02d}.mp4",
                            f"ch{chapter:03d}_ltx{num:02d}.mp4")
                for nm in names)
            # characters arrives as list | space-joined string | junk
            # (null/int/dict all seen in hand-edited scripts) -- only the
            # first two are iterable-ish; anything else is "none".
            chars = s.get("characters", [])
            if isinstance(chars, str):
                chars = chars.split()
            elif isinstance(chars, (list, tuple)):
                chars = [str(c) for c in chars]
            else:
                chars = []
            full_line = str(s.get("narration") or s.get("dialogue") or "")
            out.append({
                "scene": num,
                "line": full_line[:240],
                "grip": _scene_grip(full_line, num == 1),
                "no_face": f"ch{chapter:03d}_echofail{num:02d}.flag" in names,
                "shot": str(s.get("shot_size") or ""),
                "mood": str(s.get("mood") or ""),
                "characters": chars,
                "has_still": bool(still_cands), "still": still_name,
                "has_clip": has_clip,
                "has_voice": (novel.voice_dir()
                              / f"ch{chapter:03d}_s{num:02d}.wav").is_file(),
            })
        return {"novel": novel_id, "chapter": chapter, "scenes": out}

    @app.get("/api/novels/{novel_id}/media/images/{filename}")
    def novel_image(novel_id: str, filename: str):
        novel = _get_novel_or_404(novel_id, root=root)
        if Path(filename).name != filename or ".." in filename \
                or "\x00" in filename \
                or not filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            raise HTTPException(404, "invalid filename")
        idir = novel.images_dir().resolve()
        target = (idir / filename).resolve()
        if idir not in target.parents or not target.is_file():
            raise HTTPException(404, "file not found")
        return FileResponse(target, filename=filename)

    @app.post("/api/tts/preview")
    def tts_preview(req: PreviewReq):
        if not (0.05 <= req.speed <= 8.0):
            raise HTTPException(422, "speed must be within 0.05..8.0")
        try:
            wav = clients.tts_synth(req.text, speed=req.speed)
        except Exception as e:
            raise HTTPException(502, f"TTS server error: {e}")
        return Response(content=wav, media_type="audio/wav")

    def _enqueue(req: CreateJobReq, kind: str):
        if req.quality not in (None, "fast", "final"):
            raise HTTPException(422, "quality must be 'fast' or 'final'")
        platform = str(req.platform or "youtube").lower()
        if platform not in PLATFORM_CHOICES:
            raise HTTPException(
                422, f"platform must be one of {sorted(PLATFORM_CHOICES)}")
        # Range shape (422) before existence (404): a reversed/oversized
        # range is malformed whatever the novel holds. The cap counts the
        # span, not just existing chapters -- a typo'd end must not queue
        # a season overnight (existing-only counting would let 1..1000
        # through a sparse novel). Missing chapters inside an accepted
        # range are skipped; the start chapter itself must exist (404).
        if req.end_chapter is not None:
            if req.end_chapter < req.chapter:
                raise HTTPException(422, "end_chapter is before chapter")
            wanted = req.end_chapter - req.chapter + 1
            if wanted > 25:
                raise HTTPException(
                    422, f"batch of {wanted} chapters is too large (max 25)")
        novel = _get_novel_or_404(req.novel, root=root)
        if novel.chapter_file(req.chapter) is None:
            raise HTTPException(404, f"chapter {req.chapter} not found in {req.novel}")
        # Batch range (AutoClip sequential / MPT batch): one queued job per
        # existing chapter in [chapter, end_chapter].
        targets = [req.chapter]
        if req.end_chapter is not None:
            have = set(chapter_numbers(novel))
            targets = [c for c in range(req.chapter, req.end_chapter + 1)
                       if c in have]
            if not targets:  # chapter files deleted between the checks above
                raise HTTPException(
                    404, f"no chapters in {req.novel} {req.chapter}..{req.end_chapter}")
        # Default quality reads THIS root's config (clients.engine_config
        # is pinned to clients.py's own tree -- identical in the shipped
        # layout, wrong for an injected/custom root).
        _cfg = (setup_mod._root_config(Path(root)) if root
                else clients.engine_config())
        quality = req.quality or _cfg.get("quality") or "fast"
        # Quality is applied by the worker at launch time (config.json is
        # global -- applying at click time would let a later click rewrite
        # an earlier queued job's quality). quality_applied updates then.
        # One transaction, deduped against active jobs (atomic create_many):
        # re-submitting a chapter that is already queued/running returns the
        # existing job instead of queueing a second identical render.
        jobs, deduped = get_store().create_many(
            [(req.novel, c, quality, platform, kind) for c in targets])
        return {"job_id": jobs[0]["id"], "job_ids": [j["id"] for j in jobs],
                "deduplicated": deduped, "kind": kind, "platform": platform,
                "poll_after_sec": POLL_AFTER_SEC, "job": jobs[0], "jobs": jobs}

    @app.post("/api/jobs", status_code=202)
    def create_job(req: CreateJobReq):
        return _enqueue(req, "render")

    @app.post("/api/jobs/continue", status_code=202)
    def continue_job(req: CreateJobReq):
        """Resume interrupted episode(s): producer preserve=True semantics
        (dashboard /api/continue parity), tracked as app jobs."""
        return _enqueue(req, "continue")

    @app.post("/api/jobs/cancel-all")
    def cancel_all_jobs():
        return get_store().cancel_all()

    @app.get("/api/jobs")
    def list_jobs():
        return get_store().list()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = get_store().get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {job_id}")
        return job

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        job = get_store().cancel(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {job_id}")
        return job

    @app.get("/api/jobs/{job_id}/video")
    def job_video(job_id: str):
        job = get_store().get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {job_id}")
        target, _novel = _resolved_output(job, root=root)
        if target is None:
            raise HTTPException(404, "episode file not ready")
        return FileResponse(target, media_type="video/mp4", filename=target.name)

    @app.post("/api/scenes/redo")
    def redo_scene(req: RedoReq):
        """Per-scene redo through the dashboard (the producer's own redo
        path, render lock and all) -- this app never renders scenes itself.

        Cheap local validation first (novel/chapter/scene range -- the
        dashboard re-checks all of it, but each proxied call spends its
        3/min rate limit and a preflight). A 200 {started: false, reason}
        from the dashboard passes through untouched: it is a successful
        *answer*, and the page renders the reason. Any other non-200 is
        re-raised with its status sanitized to a real 4xx/5xx so a stray
        dashboard 201/302 can never confuse our clients."""
        novel = _get_novel_or_404(req.novel, root=root)
        if novel.chapter_file(req.chapter) is None:
            raise HTTPException(
                404, f"chapter {req.chapter} not found in {req.novel}")
        sf = novel.scenes_dir() / f"ch{req.chapter:03d}.json"
        if not sf.is_file():
            raise HTTPException(
                404, f"no script for chapter {req.chapter} yet (render it once)")
        try:
            script = json.loads(sf.read_text(encoding="utf-8"))
        except Exception as e:
            raise HTTPException(
                422, f"unparsable script for chapter {req.chapter}: {e}")
        if isinstance(script, dict):
            script = script.get("scenes", [])
        nscenes = len(script) if isinstance(script, list) else 0
        if not 1 <= req.scene <= nscenes:
            raise HTTPException(
                422, f"scene {req.scene} out of range 1-{nscenes} "
                     f"for chapter {req.chapter}")
        # Our own worker and a dashboard redo must never render at once:
        # the producer's cross-process render.lock stops the second launch
        # but only *after* the dashboard answered started:true (and its
        # submit unlinks stop.requested, which can revive our cancel).
        # Check-then-proxy is still racy against our worker claiming the
        # next queued job in between; the producer lock backstops it.
        if get_store().has_active():
            raise HTTPException(
                409, "a render job is queued or running in this app -- "
                     "wait for it (or cancel it) before redoing a scene")
        try:
            status, body = clients.redo_scene(req.novel, req.chapter, req.scene)
        except Exception as e:
            raise HTTPException(502, "dashboard :8000 not responding "
                                     f"(scene redo runs through it): {e}")
        if status != 200:
            detail = _redo_detail(body) or f"unexpected dashboard status {status}"
            safe = status if 400 <= status <= 599 else 502
            raise HTTPException(safe, f"dashboard redo failed: {detail}")
        return body

    @app.get("/api/jobs/{job_id}/kit")
    def job_kit(job_id: str, refresh: bool = False):
        job = get_store().get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {job_id}")
        try:
            kit = build_kit(job, root=root, kit_dir=app.state.kit_dir,
                            refresh=refresh)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))
        return FileResponse(kit, media_type="application/zip",
                            filename=f"{job['novel']}_ch{job['chapter']:03d}_kit.zip")

    @app.get("/api/outputs")
    def outputs():
        out = []
        for n in novels_module().list_novels(root=root):
            vdir = n.videos_dir()
            if not vdir.is_dir():
                continue
            for p in vdir.glob("*_*.mp4"):
                # Anchored like jobs.find_output: a stray file merely
                # containing "ch<digits>_<platform>" ("snatch2_tiktok.mp4")
                # is not an episode.
                m = re.match(r"^ch(\d+)_(youtube|tiktok|landscape|reels|shorts|vertical)"
                             r"(?:\.v\d+)?$", p.stem)
                if not m:
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue  # deleted mid-scan (e.g. rotation); not fatal
                out.append({"novel": n.id, "title": n.title,
                            "chapter": int(m.group(1)), "platform": m.group(2),
                            "file": p.name,
                            "size": st.st_size, "mtime": st.st_mtime})
        return sorted(out, key=lambda x: x["mtime"], reverse=True)[:100]

    @app.get("/api/outputs/{novel_id}/{filename}")
    def output_file(novel_id: str, filename: str):
        novel = _get_novel_or_404(novel_id, root=root)
        if Path(filename).name != filename or ".." in filename \
                or "\x00" in filename:  # %00: resolve() raises ValueError, not OSError
            raise HTTPException(404, "invalid filename")
        vdir = novel.videos_dir().resolve()
        target = (vdir / filename).resolve()
        if vdir not in target.parents or not target.is_file():
            raise HTTPException(404, "file not found")
        return FileResponse(target, media_type="video/mp4", filename=filename)

    # -- Native producer-CLI parity (no dashboard needed) ------------------
    @app.post("/api/novels", status_code=201)
    def create_novel(req: CreateNovelReq):
        """Producer --new-novel as a subprocess (same create_novel code path
        as the dashboard's POST /api/novels). Rights approval for the new
        book still happens in the dashboard Readiness tab (or the
        /api/pipeline proxy below) before its first render."""
        title = req.title.strip()
        if not title:
            raise HTTPException(422, "title is required")
        mod = novels_module()
        try:
            before_ids = {n.id for n in mod.list_novels(root=root)}
        except Exception:
            before_ids = set()
        cmd = [sys.executable, str(SCRIPTS / "episode_producer.py"),
               "--new-novel", title]
        try:
            r = subprocess.run(cmd, cwd=str(SCRIPTS.parent),
                               capture_output=True, text=True, timeout=180,
                               encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            raise HTTPException(504, "creating the novel timed out")
        if r.returncode != 0:
            tail = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
            raise HTTPException(
                502, "producer --new-novel failed: "
                     + (" | ".join(tail[-3:]) if tail else f"exit {r.returncode}"))
        # Find the novel this call CREATED, not slugify(title): on a slug
        # collision create_novel suffixes the new id (<slug>_2), and
        # slugify would happily return the pre-existing novel as if it
        # were the one just created.
        novel = None
        try:
            fresh = [n for n in mod.list_novels(root=root)
                     if n.id not in before_ids]
        except Exception:
            fresh = []
        if fresh:
            novel = next((n for n in fresh if n.title == title), fresh[0])
        if novel is None:
            slug = mod.slugify(title) if hasattr(mod, "slugify") else title
            novel = mod.get_novel(slug, root=root)
        if novel is None:
            for n in mod.list_novels(root=root):
                if n.title == title:
                    novel = n
                    break
        if novel is None:
            raise HTTPException(
                500, f"novel folder created but {title!r} not found in the registry")
        return {"id": novel.id, "title": novel.title, "chapters": []}

    def _sheet_fresh(sheet, novel, chapter):
        """True when the sheet on disk is at least as new as every still it
        is built from -- then serving it beats a producer subprocess (and
        its threadpool thread) on every GET."""
        if not sheet.is_file():
            return False
        try:
            newest = sheet.stat().st_mtime
            for p in novel.images_dir().glob(f"ch{chapter:03d}_*.png"):
                try:
                    newest = max(newest, p.stat().st_mtime)
                except OSError:
                    pass
            return sheet.stat().st_mtime >= newest
        except OSError:
            return False

    @app.get("/api/novels/{novel_id}/chapters/{chapter}/board")
    def chapter_board(novel_id: str, chapter: int):
        """Storyboard contact sheet (producer --board): regenerated from the
        chapter's stills into the novel's videos dir and served."""
        novel = _get_novel_or_404(novel_id, root=root)
        sheet = novel.videos_dir() / f"ch{chapter:03d}_storyboard.jpg"
        if _sheet_fresh(sheet, novel, chapter):
            return FileResponse(sheet, media_type="image/jpeg",
                                filename=sheet.name)
        cmd = [sys.executable, str(SCRIPTS / "episode_producer.py"),
               "--board", str(chapter), "--novel", novel_id]
        try:
            r = subprocess.run(cmd, cwd=str(SCRIPTS.parent),
                               capture_output=True, text=True, timeout=900,
                               encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            raise HTTPException(504, "contact sheet generation timed out")
        except OSError as e:
            raise HTTPException(502, f"could not run board generator: {e}")
        # A producer that failed (or exited 0 having found no stills) must
        # not resurrect a STALE sheet from an earlier render as a 200.
        if sheet.is_file() and (r.returncode == 0
                                or _sheet_fresh(sheet, novel, chapter)):
            return FileResponse(sheet, media_type="image/jpeg",
                                filename=sheet.name)
        tail = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
        detail = ": " + " | ".join(tail[-2:]) if tail else (
            f": exit {r.returncode}" if r.returncode else "")
        raise HTTPException(
            404, f"no storyboard for chapter {chapter} (render stills first)"
                 + detail)

    # -- Full dashboard API parity, proxied (registered last) --------------
    @app.api_route("/api/pipeline/{path:path}",
                   methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"])
    async def pipeline_proxy(path: str, request: Request):
        """Every other pipeline_server route (status/settings/workbench/
        pins/review/tokens/tuning/issues/approve/...), proxied untouched to
        the bundled dashboard on :8000. The dashboard is a subprocess the
        supervisor keeps alive; when it is down this is a clear 502, never
        a silent empty answer. Specific /api/* routes above always win."""
        if ".." in re.split(r"[/\\]", path):
            raise HTTPException(404, "unknown pipeline route")
        url = f"{clients.DASHBOARD_URL}/api/{path}"
        body = await request.body()
        headers = {}
        if request.headers.get("content-type"):
            headers["content-type"] = request.headers["content-type"]
        try:
            async with httpx.AsyncClient(
                    timeout=httpx.Timeout(600, connect=10)) as cl:
                # multi_items(): a plain QueryParams mapping collapses
                # repeated keys to their LAST value in httpx.
                resp = await cl.request(
                    request.method, url,
                    params=list(request.query_params.multi_items()),
                    content=body or None, headers=headers)
        except httpx.HTTPError as e:
            raise HTTPException(
                502, "dashboard :8000 not responding (start it from "
                     f"Connect models): {e}")
        # set-cookie stays behind too: a dashboard cookie must not land on
        # this app's origin (the NiceGUI UI talks to :8000 directly).
        out_headers = {k: v for k, v in resp.headers.items()
                       if k.lower() not in ("content-length", "content-type",
                                            "transfer-encoding", "connection",
                                            "set-cookie")}
        return Response(content=resp.content, status_code=resp.status_code,
                        media_type=resp.headers.get("content-type"),
                        headers=out_headers)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1",
                port=int(os.environ.get("ANIME_APP_PORT", "8010")))
