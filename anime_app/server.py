"""Anime app server -- AutoClip-style novel -> YouTube episode creator.

MoneyPrinterTurbo-style single page (params left, progress/preview/history
right) over a small job API. Rendering itself stays in episode_producer.py
(run as a subprocess by jobs.JobStore); this server only creates jobs,
reports health of llama/ComfyUI/TTS, serves results, and packs publish kits.

Run:  python -m uvicorn server:app --host 127.0.0.1 --port 8010
      (from this folder)
"""
import fnmatch
import glob
import json
import logging
import math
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
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
try:
    from starlette.background import Background
except ImportError:  # starlette >= 0.37 renamed it
    from starlette.background import BackgroundTask as Background

import autoshutdown
import clients
import keepawake
import ledger as ledger_mod
import setup as setup_mod
import updater as updater_mod
import voice as voice_mod
import jobs
from jobs import (SCRIPTS, JobStore, chapter_numbers, find_output,
                  novels_module)
from supervisor import Supervisor

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
STATIC_INDEX = HERE / "static" / "index.html"
KIT_DIR = HERE / "kits"
POLL_AFTER_SEC = 3
APP_VERSION = "2.6.1"  # bump at release time; /api/update/check compares against this

_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "testserver", "::1", "tauri.localhost"}
_CLONE_ANALYZE_LOCK = threading.Lock()  # 1-slot: one yt-dlp analysis at a time


def _bare_host(host):
    host = (host or "").strip().lower()
    if host.startswith("["):
        return host[1:host.find("]")] if "]" in host else host
    return host.split(":")[0]


def _host_allowed(hostname):
    h = _bare_host(hostname).rstrip(".")
    return h in _ALLOWED_HOSTS or h == "127.1" or h.endswith(".localhost")


def _cross_site_get_blocked(request):
    """Side-effect GETs (kit build/delete, board producer spawn) must
    not be triggerable cross-site via <img>/link: block when the
    browser marks the fetch cross-site or sends a foreign Origin."""
    if request.headers.get("sec-fetch-site") == "cross-site":
        return True
    origin = request.headers.get("origin")
    return bool(origin) and not _host_allowed(urlparse(origin).hostname or "")


# Kit serve refcount: concurrent GETs of the same one-shot kit must not
# let the first finisher's background delete yank the file from peers.
_KIT_SERVE_LOCK = threading.Lock()
_KIT_SERVES = {}  # str(path) -> [active_serves, plain_get_seen]


def _kit_serve_done(path, consume):
    with _KIT_SERVE_LOCK:
        st = _KIT_SERVES.get(str(path))
        if not st:
            return
        st[0] -= 1
        if consume:
            st[1] = True
        if st[0] <= 0:
            del _KIT_SERVES[str(path)]
            if st[1]:
                _unlink_quiet(path)


class _LocalOnlyMiddleware:
    """Pure-ASGI guard: requests must be same-site/local -- Host (port
    stripped) is always checked, and any Origin hostname must be in
    {127.0.0.1, localhost, testserver}. The Host check applies to GETs
    too: under DNS rebinding a malicious page's Host still passes its
    own hostname, which is exactly how it would read local files."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            headers = {}
            for k, v in scope.get("headers", []):
                headers[k.decode("latin-1").lower()] = v.decode("latin-1")

            detail = None
            if not _host_allowed(headers.get("host")):
                detail = "Host header not allowed (local app only)"
            elif headers.get("origin") and not _host_allowed(
                    urlparse(headers["origin"]).hostname or ""):
                detail = "Origin not allowed (local app only)"
            if detail:
                body = json.dumps({"detail": detail}).encode()
                await send({"type": "http.response.start", "status": 403,
                            "headers": [(b"content-type", b"application/json"),
                                        (b"content-length",
                                         str(len(body)).encode())]})
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)

# pipeline_server imports pipeline.* + json_util from the scripts dir; put it
# on sys.path once so by-path pipeline modules (rights, publisher, release
# package) import as a normal package in this process.
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _pipeline_module(name):
    """pipeline.<name> via the scripts dir (docstring-only package __init__)."""
    import importlib
    return importlib.import_module(f"pipeline.{name}")


class CreateJobReq(BaseModel):
    novel: str
    chapter: int = Field(gt=0)
    end_chapter: int | None = None  # batch: every existing chapter in [chapter, end]
    quality: str | None = None  # "fast" | "final"; applied via dashboard
    platform: str = "youtube"  # youtube|landscape|tiktok|vertical|reels|shorts
    overrides: dict | None = None  # per-render settings, dashboard schema rules


# Per-render override schema DERIVED from pipeline_server.SETTINGS_SCHEMA
# (key -> (type, min, max, options)) -- the dashboard schema is the single
# source, so the two can't drift. Excluded: platform/quality (first-class
# job fields above) and the APIs/Publish groups (provider endpoints, API
# keys, publish tokens must never ride along in job rows). If the pipeline
# server can't import (broken pipeline tree), overrides fail closed to
# "unknown setting" 422s instead of taking the whole app down; the parity
# test in test_anime_app.py catches a broken derivation in CI.
def _derive_override_schema():
    try:
        import pipeline_server as _ps
        out = {}
        for spec in _ps.SETTINGS_SCHEMA:
            key = spec["key"]
            if key in ("platform", "quality") or spec.get("group") in ("APIs", "Publish"):
                continue
            out[key] = (spec["type"], spec.get("min"), spec.get("max"),
                        spec.get("options"))
        return out
    except Exception:
        return {}


OVERRIDE_SCHEMA = _derive_override_schema()
SCENE_EDITABLE = {"narration", "dialogue", "image_prompt", "shot_size",
                  "camera_move", "mood", "angle", "animation_hint",
                  "animation_style", "camera_lens", "camera_focal",
                  "camera_aperture"}


def validate_overrides(raw):
    """Clean per-render overrides with the dashboard's rules
    (_clean_setting_value + _clean_voice_speeds + _clean_tts_replacements):
    numerics clamped, bool-as-number rejected, selects checked, unknown
    keys 422. Returns the cleaned dict ({} when raw is None)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise HTTPException(422, "overrides must be an object of {setting: value}")
    clean = {}
    for key, v in raw.items():
        if key in ("platform", "quality"):
            raise HTTPException(
                422, f"overrides.{key} is a job field, not an override -- "
                     f"pass it as the top-level {key} instead")
        if key == "music_track":
            if not isinstance(v, str) or len(v) > 200:
                raise HTTPException(422, "music_track must be a string of at most 200 characters")
            clean[key] = v
            continue
        if key == "voice_speeds":
            if not isinstance(v, dict):
                raise HTTPException(422, "voice_speeds must be an object of {character: speed}")
            if len(v) > 200:
                raise HTTPException(422, "voice_speeds holds at most 200 entries")
            sub = {}
            for ch, sp in v.items():
                if not ch or len(str(ch)) > 200 or isinstance(sp, bool):
                    raise HTTPException(422, f"Bad voice_speeds entry for {ch!r}")
                try:
                    f = float(sp)
                    if not math.isfinite(f):
                        raise ValueError("non-finite")
                except (TypeError, ValueError, OverflowError):
                    raise HTTPException(422, f"Bad voice_speeds value for {ch!r}")
                sub[str(ch)] = max(0.5, min(2.0, f))
            clean[key] = sub
            continue
        if key == "tts_replacements":
            if not isinstance(v, dict):
                raise HTTPException(422, "tts_replacements must be an object of {written: spoken}")
            if len(v) > 200:
                raise HTTPException(422, "tts_replacements holds at most 200 entries")
            sub = {}
            for written, spoken in v.items():
                w, s = str(written), str(spoken)
                if not w.strip():
                    raise HTTPException(422, f"Bad tts_replacements entry for {written!r}")
                if len(w) > 200:
                    raise HTTPException(422, f"tts_replacements key for {written!r} is too long (max 200 characters)")
                if len(s) > 200:
                    raise HTTPException(422, f"tts_replacements value for {w!r} is too long (max 200 characters)")
                sub[w.strip()] = s
            clean[key] = sub
            continue
        spec = OVERRIDE_SCHEMA.get(key)
        if spec is None:
            raise HTTPException(422, f"unknown override setting: {key}")
        t, lo, hi, options = spec
        try:
            if t == "bool":
                v = (v.lower() in ("1", "true", "yes", "on")) if isinstance(v, str) else bool(v)
            elif t == "int":
                if isinstance(v, bool):
                    raise ValueError("bool is not int")
                v = max(lo, min(hi, int(v)))
            elif t == "float":
                if isinstance(v, bool):
                    raise ValueError("bool is not float")
                v = float(v)
                if not math.isfinite(v):
                    raise ValueError("non-finite")
                v = max(lo, min(hi, v))
            elif t == "select":
                if v not in options:
                    raise HTTPException(422, f"overrides.{key} must be one of {options}")
            elif t == "string":
                if not isinstance(v, str):
                    raise HTTPException(422, f"Bad value for overrides.{key}")
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(422, f"Bad value for overrides.{key}")
        clean[key] = v
    return clean


PLATFORM_CHOICES = {"youtube", "landscape", "tiktok", "vertical",
                    "reels", "shorts"}

# Timings labels: perf_log keys are note_phase numbers ("3", "2b", ...);
# progress_live phases are set_progress names ("images", "clips", ...).
_PERF_LABELS = {"0": "Preflight", "1": "Script", "1.5": "Director",
                "2": "Voice", "2b": "Timing", "3": "Stills", "4": "Clips",
                "6": "Subtitles", "7": "Assembly",
                "8": "Rating", "9": "Release", "done": "Finish"}
_PROGRESS_LABELS = {"script": "Script", "voice": "Voice", "images": "Stills",
                    "clips": "Clips",
                    "assembly": "Assembly", "characters": "Characters",
                    "cooling": "Cooling", "starting": "Starting",
                    "done": "Done", "stopped": "Stopped", "error": "Error"}


class CreateNovelReq(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class RenameNovelReq(BaseModel):
    title: str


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


class ImportChapterReq(BaseModel):
    text: str = ""
    filename: str | None = None


class SceneEditReq(BaseModel):
    fields: dict = {}


class PublishReq(BaseModel):
    job_id: str


class DownloadReq(BaseModel):
    item: str


class KeepAwakeReq(BaseModel):
    enabled: bool


class AutoShutdownReq(BaseModel):
    enabled: bool
    after: int = Field(default=1, ge=1, le=999)


class CloneAnalyzeReq(BaseModel):
    url: str
    include_frames: bool = False


class CloneSaveReq(BaseModel):
    template: dict


def _clone_module():
    """Lazy clone import (anime_app/clone.py may land separately); a
    missing/broken module is a clear 503, never an import-time crash."""
    try:
        import clone as clone_mod
    except Exception as e:
        raise HTTPException(503, f"clone module unavailable: {e}")
    return clone_mod


def _get_novel_or_404(novel_id, root=None):
    try:
        novel = novels_module().get_novel(novel_id, root=root)
    except RuntimeError as e:  # pipeline missing/broken (shims deleted)
        raise HTTPException(503, f"novel registry unavailable: {e}") from e
    if novel is None:
        raise HTTPException(404, f"unknown novel: {novel_id}")
    return novel


# -- Projects tab: each novel IS a project folder under novels/ ----------
_KNOWN_NOVEL_SUBDIRS = ("chapters", "scenes", "images", "videos", "voice",
                        "music", "sfx", "characters", "dataset")
_SKIP_DIR_NAMES = {"__pycache__", ".git"}


def _project_allowed_roots(novel, root):
    """(novel_root, [allowed roots]) for the Projects file browser.

    Normal novels live inside novels/: the whole folder is browsable.
    The legacy root-layout novel (root == project root) is confined to
    its known subdirs — never walk the whole repo."""
    nroot = Path(novel.root).resolve()
    novels_root = novels_module().novels_dir(root).resolve()
    if nroot == novels_root or novels_root in nroot.parents:
        return nroot, [nroot]
    allowed = [nroot / d for d in _KNOWN_NOVEL_SUBDIRS if (nroot / d).is_dir()]
    return nroot, allowed


def _open_in_file_manager(path):
    """Best-effort: open a folder in Explorer/Finder/xdg-open.

    Windows uses ShellExecute (os.startfile): it activates the new
    Explorer window in the foreground, whereas a bare explorer.exe
    spawn could open unseen behind the dashboard."""
    import os
    import subprocess
    import sys
    try:
        if sys.platform.startswith("win"):
            try:
                os.startfile(str(path))  # noqa: S606 - local desktop app, own folder only
            except OSError:
                subprocess.Popen(["explorer.exe", str(path)])
            _foreground_file_explorer(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except OSError as e:
        raise HTTPException(503, f"file manager unavailable: {e}") from e


def _foreground_file_explorer(path):
    """Bring the just-opened Explorer window to the front (best effort).

    ShellExecute opens the window, but as a background process the
    server cannot simply activate it — Windows foreground rules leave
    it buried behind the dashboard. Poll briefly for the window titled
    with this folder's name, then use the AttachThreadInput trick to
    legally SetForegroundWindow it."""
    import ctypes
    import time
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    name = Path(path).name
    target = None
    deadline = time.time() + 4
    while time.time() < deadline and target is None:
        found = []

        def _cb(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd):
                return True
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if buf.value.startswith(name + " - ") or buf.value == name:
                    found.append(hwnd)
            return True

        user32.EnumWindows(ctypes.WINFUNCTYPE(
            wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(_cb), 0)
        if found:
            target = found[0]
        else:
            time.sleep(0.25)
    if target is None:
        return
    me = ctypes.windll.kernel32.GetCurrentThreadId()
    pid = wintypes.DWORD()
    theirs = user32.GetWindowThreadProcessId(target, ctypes.byref(pid))
    attached = user32.AttachThreadInput(me, theirs, True)
    try:
        # A synthesized Alt press grants foreground rights (plain
        # SetForegroundWindow from a background process is refused),
        # then the window can actually be raised. Alt alone + release
        # is a no-op for the focused app beyond the menu flash.
        user32.keybd_event(0x12, 0, 0, 0)  # VK_MENU down
        try:
            user32.BringWindowToTop(target)
            user32.SetForegroundWindow(target)
        finally:
            user32.keybd_event(0x12, 0, 2, 0)  # VK_MENU up
    finally:
        if attached:
            user32.AttachThreadInput(me, theirs, False)


def _project_resolve(novel, root, rel):
    nroot, allowed = _project_allowed_roots(novel, root)
    target = (nroot / (rel or ".")).resolve()
    if not any(target == a or a in target.parents for a in allowed):
        raise HTTPException(400, "path escapes the novel folder")
    return target, nroot


def _dir_stats(path):
    files = size = 0
    base = path.resolve()
    try:
        for p in path.rglob("*"):
            if not p.is_file() or (_SKIP_DIR_NAMES & set(p.parts)):
                continue
            # A junction/symlink planted inside would leak the target's
            # stats (and its files are refused at open time). Files under
            # a linked ANCESTOR dir report is_symlink()==False themselves,
            # so check ancestors too; plain files pay no resolve().
            try:
                _anc = p.parent
                _linked = p.is_symlink()
                while not _linked and _anc != base and base in _anc.parents:
                    _linked = _anc.is_symlink()
                    _anc = _anc.parent
                if _linked and not p.resolve().is_relative_to(base):
                    continue
                size += p.stat().st_size
            except OSError:
                continue
            files += 1
    except OSError:
        pass
    return files, size


def _project_entry(novel, root):
    nroot, allowed = _project_allowed_roots(novel, root)
    inside = allowed == [nroot] and nroot.is_dir()
    if inside:
        dirs = sorted((p for p in nroot.iterdir()
                       if p.is_dir() and p.name not in _SKIP_DIR_NAMES
                       and p.resolve().is_relative_to(nroot)),
                      key=lambda p: p.name)
        root_files = [{"name": p.name, "size_bytes": p.stat().st_size}
                      for p in sorted(nroot.iterdir(), key=lambda x: x.name)
                      if p.is_file() and p.resolve().is_relative_to(nroot)]
    else:
        dirs = sorted(allowed, key=lambda p: p.name)
        root_files = []
    art = novel.art_direction if isinstance(
        getattr(novel, "art_direction", None), dict) else {}
    return {"id": novel.id, "title": novel.title, "legacy": bool(novel.legacy),
            "inside_novels": inside,
            "style": str(art.get("style") or ""), "folder": nroot.name,
            "chapters": len(chapter_numbers(novel)), "root_files": root_files,
            "dirs": [{"name": d.name, "files": c, "size_bytes": s}
                     for d in dirs for c, s in [_dir_stats(d)]]}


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


def _unlink_quiet(path):
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass  # a reader may still hold it open on Windows; sweep later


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

    def _contained(p, parent):
        # Sidecars are zipped by path as-is; a symlink escaping the novel
        # folder (e.g. from an extracted pack) must not smuggle outside
        # files (config.json with API keys) into the kit.
        try:
            return parent.resolve() in p.resolve().parents
        except OSError:
            return False

    srt_ok = srt.is_file() and _contained(srt, novel.videos_dir())
    script_ok = script.is_file() and _contained(script, novel.scenes_dir())
    # Cache is stale if ANY input is newer than the kit (mp4 alone missed
    # regenerated subs/scenes). A kit built while ffmpeg/llama were down
    # keeps its gaps until an input changes -- refresh=1 forces a rebuild.
    newest = output.stat().st_mtime
    for extra in (srt, script):
        if extra.is_file():
            newest = max(newest, extra.stat().st_mtime)
    if not refresh and dest.is_file() and dest.stat().st_mtime >= newest:
        # A kit built while ffmpeg/llama were down records its gaps as
        # "missing: ..." lines in copy.txt -- such a kit is stale even
        # when no input changed since, so the next request rebuilds
        # (recovers the cover/copy once the service is back).
        try:
            with zipfile.ZipFile(dest) as z:
                cached_copy = z.read("copy.txt").decode(
                    "utf-8", errors="replace")
            # Line-anchored: a prompt mentioning "missing:" mid-line in
            # the LLM copy must not force a rebuild on every request.
            # But a missing cover on a machine with NO ffmpeg can never
            # heal -- rebuilding every request would just re-pay the zip;
            # reuse the cached kit until ffmpeg exists.
            if not re.search(r"^missing:", cached_copy, flags=re.MULTILINE) \
                    or shutil.which("ffmpeg") is None:
                return dest
        except Exception:
            pass  # unreadable cache: rebuild below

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
        if not srt_ok:
            missing.append("subs.srt (no sidecar written by the producer)")
        if not script_ok:
            missing.append("script.json (no scenes file)")
        manifest = "".join(f"missing: {m}\n" for m in missing)
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            # Episode is already-compressed media: storing it avoids a
            # second full inflate/deflate pass over hundreds of MB.
            _info = zipfile.ZipInfo(output.name,
                                    date_time=time.localtime(output.stat().st_mtime)[:6])
            _info.compress_type = zipfile.ZIP_STORED
            with z.open(_info, "w", force_zip64=True) as _dst, \
                    open(output, "rb") as _src:
                shutil.copyfileobj(_src, _dst, 1024 * 1024)
            if cover:
                z.write(cover, arcname="cover.jpg")
            if srt_ok:
                z.write(srt, arcname="subs.srt")
            if script_ok:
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
                    path = jobs.SCRIPTS / "pipeline" / "viral_narration.py"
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


def _import_chapter_target(existing_names, filename=None):
    """(chapter number, stored filename) for an imported chapter. Pure;
    mirrors pipeline_server._import_chapter_target exactly: a client
    filename with a FREE number is kept, else chapter_{max+1}.txt, never
    overwriting an existing file; traversal names strip to basename."""
    existing = [str(n) for n in existing_names or []]

    def _num(name):
        m = re.search(r"(\d+)", Path(name).stem)
        return int(m.group(1)) if m else None

    nums = {n for n in (_num(name) for name in existing) if n is not None}
    keep = None
    number = None
    if filename:
        if "\x00" in str(filename):
            raise ValueError("That filename can't be used.")
        base = Path(str(filename).replace("\\", "/")).name
        if Path(base).suffix.lower() not in (".txt", ".md"):
            raise ValueError(
                "That file type can't be a chapter -- only .txt or .md files.")
        m = re.search(r"(\d+)", Path(base).stem)
        if m and int(m.group(1)) not in nums and base not in existing:
            number = int(m.group(1))
            keep = base
    if number is None:
        number = (max(nums) + 1) if nums else 1
        keep = f"chapter_{number}.txt"
    while keep in existing:
        number += 1
        keep = f"chapter_{number}.txt"
    return number, keep


def _build_release_package(*args, **kwargs):
    """Patch point for tests: pipeline.release_package.build_release_package."""
    return _pipeline_module("release_package").build_release_package(*args, **kwargs)


def _publish_package(pkg, publish_cfg, logs):
    """Patch point for tests: pipeline.publisher.publish_package."""
    pub = _pipeline_module("publisher")
    return pub.publish_package(pkg, publish_cfg,
                                log=lambda m: logs.append(str(m)))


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


def _register_static_setup_routes(app, root, service_starter):
    """Static index/fonts/styles, health, keepawake and the setup-wizard
    routes. Peeled verbatim out of create_app (behavior unchanged);
    called at the same position so route matching order is preserved."""
    @app.get("/")
    def index():
        # no-store: UI fixes must land immediately, not after a hard
        # refresh (stale cached JS made new buttons appear broken).
        return FileResponse(STATIC_INDEX, media_type="text/html",
                            headers={"Cache-Control": "no-store"})

    # Self-hosted fonts (Phase 2 item 18): explicit route with font/woff2 --
    # StaticFiles guesses octet-stream for .woff2 here, which some browsers
    # reject for @font-face.
    _FONTS = {"inter-var.woff2", "jetbrains-mono-400.woff2"}

    @app.get("/static/fonts/{name}")
    def font_file(name: str):
        if name not in _FONTS:
            raise HTTPException(404, "unknown font")
        return FileResponse(HERE / "static" / "fonts" / name,
                            media_type="font/woff2", filename=name)

    _STYLES = {"cinematic.jpg", "retro-cel.jpg", "painterly.jpg", "gothic.jpg",
               "noir.jpg", "soft.jpg", "chibi.jpg", "pixar3d.jpg",
               "stickman.jpg", "flat-vector.jpg", "claymation.jpg",
               "pixel.jpg"}

    @app.get("/static/styles/{name}")
    def style_image(name: str):
        if name not in _STYLES:
            raise HTTPException(404, "unknown style")
        return FileResponse(HERE / "static" / "styles" / name,
                            media_type="image/jpeg", filename=name)

    @app.get("/api/health")
    def health():
        return clients.health()

    @app.get("/api/settings/keepawake")
    def keepawake_get():
        return {"enabled": keepawake.is_enabled()}

    @app.post("/api/settings/keepawake")
    def keepawake_setting(req: KeepAwakeReq):
        keepawake.set_enabled(req.enabled)
        return {"enabled": keepawake.is_enabled()}

    @app.get("/api/settings/autoshutdown")
    def autoshutdown_get():
        return autoshutdown.state()

    @app.post("/api/settings/autoshutdown")
    def autoshutdown_setting(req: AutoShutdownReq):
        autoshutdown.configure(req.enabled, req.after)
        return autoshutdown.state()

    @app.post("/api/settings/autoshutdown/cancel")
    def autoshutdown_cancel():
        autoshutdown.cancel_pending()
        return autoshutdown.state()

    @app.get("/api/setup/status")
    def setup_status():
        return setup_mod.detect(root=root)

    @app.post("/api/setup/apply")
    def setup_apply(req: SetupApplyReq):
        fields = {k: v for k, v in req.model_dump().items() if v is not None}
        try:
            cfg, warnings = setup_mod.apply(root=root, fields=fields)
        except RuntimeError as e:
            raise HTTPException(503, f"applying settings failed: {e}")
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

    @app.get("/api/setup/manifest")
    def setup_manifest():
        return {"items": setup_mod.download_manifest(root=root)}

    @app.post("/api/setup/download")
    def setup_download(req: DownloadReq):
        try:
            return setup_mod.start_download(req.item, root=root)
        except KeyError:
            raise HTTPException(404, f"unknown download item: {req.item}")
        except ValueError as e:
            raise HTTPException(422, str(e))
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/setup/downloads")
    def setup_downloads():
        return {"downloads": setup_mod.download_statuses()}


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
            sup = get_supervisor()
            sup.start()
            # Eager start: the supervisor's first tick waits on the slow
            # health probe, so kick services now -- idle only, a live
            # render owns llama/TTS VRAM. Delegates to the supervisor's
            # starter seam (default setup.start_services); test doubles
            # without one (FakeSup wiring tests) stay inert.
            try:
                starter = service_starter or getattr(sup, "starter_fn", None)
                if starter is not None and not get_store().has_active() \
                        and not jobs.foreign_render_alive(root=root):
                    want = {"llama": True, "tts": True,
                            "comfyui": True, "dashboard": True}

                    def _eager():
                        try:
                            # Re-check inside the thread: a render (or the
                            # watchdog stand-down) may have begun after the
                            # lifespan pre-check, and double-spawning
                            # llama/TTS mid-render steals VRAM.
                            _owns = getattr(sup, "_watchdog_owns", None)
                            if get_store().has_active() \
                                    or jobs.foreign_render_alive(root=root) \
                                    or (_owns is not None and _owns()):
                                return
                            starter(want)
                        except Exception:
                            logger.exception("eager service start failed")

                    threading.Thread(target=_eager, daemon=True,
                                       name="anime-eager-start").start()
            except Exception:
                logger.exception("eager service start skipped")
        yield
        # Store first: it writes stop.requested and kills the producer
        # tree synchronously. The supervisor's stop can take up to its
        # 30s join budget, which must never starve that step (a desktop
        # exit at 10s would otherwise orphan the producer).
        get_store().stop()
        if sup_holder["sup"] is not None:
            sup_holder["sup"].stop()

    app = FastAPI(title="Anime App", lifespan=lifespan)
    app.add_middleware(_LocalOnlyMiddleware)
    app.state.store = holder["store"]
    app.state.root = root
    app.state.kit_dir = kit_dir

    _register_static_setup_routes(app, root, service_starter)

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

    @app.get("/api/projects")
    def projects():
        return [_project_entry(n, root)
                for n in novels_module().list_novels(root=root)]

    @app.get("/api/projects/{novel_id}/files")
    def project_files(novel_id: str, path: str = "", offset: int = 0,
                      limit: int = 200):
        novel = _get_novel_or_404(novel_id, root=root)
        base, nroot = _project_resolve(novel, root, path)
        if not base.is_dir():
            raise HTTPException(404, f"no such folder in {novel_id}: {path!r}")
        offset = max(0, offset)
        limit = max(1, min(500, limit))
        # Stable pagination needs the sorted path list, but resolve()
        # (canonicalization) and size stat only pay for the returned
        # page -- a 10k-file images dir must not resolve all of them
        # to serve 200 rows. Escaping junctions are still refused,
        # just at page-build time instead of pre-filter time.
        cands = []
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(nroot)
            if _SKIP_DIR_NAMES & set(rel.parts):
                continue
            # Escaping files under a linked ancestor dir are excluded
            # from candidates entirely, so `total` never counts them
            # (plain files pay only is_symlink() probes, no resolve()).
            _linked = any(nroot.joinpath(*rel.parts[:i]).is_symlink()
                          for i in range(1, len(rel.parts)))
            if _linked:
                try:
                    if not p.resolve().is_relative_to(nroot):
                        continue
                except OSError:
                    continue
            cands.append((p, rel))
        files = []
        for p, rel in cands[offset:offset + limit]:
            try:
                if not p.resolve().is_relative_to(nroot):
                    continue  # planted junction escaping the novel folder
            except OSError:
                continue
            try:
                size = p.stat().st_size
            except OSError:
                size = 0
            files.append({"path": rel.as_posix(), "size_bytes": size})
        return {"total": len(cands), "offset": offset, "limit": limit,
                "files": files}

    @app.get("/api/projects/{novel_id}/file")
    def project_file(novel_id: str, path: str):
        novel = _get_novel_or_404(novel_id, root=root)
        target, _nroot = _project_resolve(novel, root, path)
        if not target.is_file():
            raise HTTPException(404, f"no such file in {novel_id}: {path!r}")
        # Sandboxed: a downloaded novel pack's HTML/SVG must never run
        # script in the app origin (it would pass the local-only guard).
        return FileResponse(target, headers={
            "Content-Security-Policy": "sandbox",
            "X-Content-Type-Options": "nosniff"})

    @app.post("/api/projects/{novel_id}/open-folder")
    def project_open_folder(novel_id: str, path: str = ""):
        """Open the novel's folder (or a subfolder) in the OS file
        manager so files can be edited/viewed natively."""
        novel = _get_novel_or_404(novel_id, root=root)
        try:
            target, nroot = _project_resolve(novel, root, path)
        except HTTPException:
            if path and path != ".":  # explicit subpath must stay confined
                raise
            target = Path(novel.root).resolve()  # legacy root-layout
        if not target.is_dir():
            raise HTTPException(404, f"no such folder in {novel_id}: {path!r}")
        _open_in_file_manager(target)
        return {"ok": True, "path": str(target)}

    @app.get("/api/novels/{novel_id}/chapters")
    def chapters(novel_id: str):
        return chapter_numbers(_get_novel_or_404(novel_id, root=root))

    @app.get("/api/novels/{novel_id}/chapters/{chapter}/scenes")
    def chapter_scenes(novel_id: str, chapter: int):
        """Storyboard status, mirroring pipeline_server /api/scenes/status
        globs exactly (still = newest A-still, clip = an/h3, voice wav).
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
        name_set = set(names)
        # Basename -> mtime index, built once for this chapter's stills
        # (was: a stat per candidate per scene). Selection below keeps
        # the exact (mtime, name) newest-wins semantics; a candidate
        # whose stat failed at index time simply has no scored entry,
        # same as a vanished-mid-scan file before.
        still_mtime = {}
        for nm in names:
            if fnmatch.fnmatch(nm, f"ch{chapter:03d}_s*.png"):
                try:
                    still_mtime[nm] = (idir / nm).stat().st_mtime
                except OSError:
                    pass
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
                # (mtime, name): dashboard workbench tie-break; mtime
                # alone left ties to glob order.
                scored = [(still_mtime[nm], nm) for nm in still_cands
                          if nm in still_mtime]
                still_name = max(scored)[1] if scored else still_cands[0]
            has_clip = any(
                fnmatch.fnmatch(nm, pat)
                for pat in (f"ch{chapter:03d}_*an{num:02d}.mp4",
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
                "text_field": "narration" if s.get("narration") else "dialogue",
                "full_text": full_line,
                "grip": _scene_grip(full_line, num == 1),
                "shot": str(s.get("shot_size") or ""),
                "mood": str(s.get("mood") or ""),
                "animation_style": str(s.get("animation_style") or ""),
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
        overrides = validate_overrides(req.overrides)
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
            if wanted > 200:
                raise HTTPException(
                    422, f"batch of {wanted} chapters is too large (max 200)")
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
            [(req.novel, c, quality, platform, kind,
              json.dumps(overrides) if overrides else None) for c in targets])
        for j in jobs:  # rows carry overrides as JSON text; API returns objects
            if j.get("overrides"):
                try:
                    j["overrides"] = json.loads(j["overrides"])
                except Exception:
                    pass
        return {"job_id": jobs[0]["id"], "job_ids": [j["id"] for j in jobs],
                "deduplicated": deduped,
                "kind": jobs[0].get("kind") or kind,
                "platform": jobs[0].get("platform") or platform,
                "overrides": overrides or None,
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

    @app.get("/api/jobs/{job_id}/timings")
    def job_timings(job_id: str):
        job = get_store().get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {job_id}")
        base = Path(root) if root else HERE.parent
        try:
            started_f = float(job.get("started_at"))
        except (TypeError, ValueError):
            started_f = None
        try:
            finished_f = float(job.get("finished_at"))
        except (TypeError, ValueError):
            finished_f = None
        elapsed_s = 0
        if started_f is not None:
            elapsed_s = round((finished_f or time.time()) - started_f, 1)
        # Finished phases from perf_log.json (note_phase writes minute-
        # resolution "at", hence the 120s look-back from started_at).
        phases = []
        if started_f is not None:
            try:
                entries = json.loads(
                    (base / "perf_log.json").read_text(encoding="utf-8"))
                if isinstance(entries, dict):
                    entries = entries.get("entries", [])
                if isinstance(entries, list):
                    for e in entries:
                        if not isinstance(e, dict):
                            continue
                        try:
                            at = datetime.strptime(
                                str(e.get("at") or ""),
                                "%Y-%m-%d %H:%M").timestamp()
                        except (TypeError, ValueError):
                            continue
                        if at < started_f - 120:
                            continue
                        _end = finished_f or time.time()
                        if at > _end + 120:
                            continue  # later render's phases (perf_log keeps 200)
                        sec = e.get("seconds")
                        if isinstance(sec, bool) \
                                or not isinstance(sec, (int, float)):
                            try:
                                sec = float(sec)
                            except (TypeError, ValueError):
                                continue
                        phase = str(e.get("phase") or "")
                        phases.append({"phase": phase,
                                       "label": _PERF_LABELS.get(phase, phase),
                                       "seconds": sec})
                    phases = phases[-20:]
            except Exception:
                phases = []
        # Live current phase from progress_live.json (fresh heartbeat only).
        current = None
        if job.get("status") in ("running", "queued"):
            try:
                prog_path = base / "progress_live.json"
                if not prog_path.is_file():
                    alt = getattr(get_store(), "progress_file", None)
                    if alt:
                        prog_path = Path(alt)
                prog = json.loads(prog_path.read_text(encoding="utf-8"))
                if isinstance(prog, dict):
                    hb = float(prog.get("heartbeat") or 0)
                    phase = str(prog.get("phase") or "")
                    _age = time.time() - hb
                    # Long silent phases (clip waits poll ComfyUI for
                    # minutes with no beats): accept a 1200s-old heartbeat
                    # (render_alive's window) and extrapolate seconds.
                    if phase and hb and -60 <= _age <= 1200:
                        _base = prog.get("phase_elapsed_s")
                        _secs = (float(_base) + max(0.0, _age)) \
                            if isinstance(_base, (int, float)) and not isinstance(_base, bool) else 0
                        current = {
                            "phase": phase,
                            "label": _PROGRESS_LABELS.get(phase, phase),
                            "seconds": round(_secs, 1)}
            except Exception:
                current = None
        return {"job_id": job.get("id") or job_id,
                "status": job.get("status"),
                "started_at": job.get("started_at"),
                "finished_at": job.get("finished_at"),
                "elapsed_s": elapsed_s, "phases": phases,
                "current": current}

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
    def job_kit(request: Request, job_id: str, refresh: bool = False):
        job = get_store().get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {job_id}")
        if _cross_site_get_blocked(request):
            raise HTTPException(403, "cross-site kit request blocked (local app only)")
        try:
            kit = build_kit(job, root=root, kit_dir=app.state.kit_dir,
                            refresh=refresh)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))
        # The kit duplicates the episode (hundreds of MB): serve it
        # once, then delete the cached zip instead of accumulating
        # one per job on disk. A rebuild on the next request is cheap
        # compared to the disk it frees. Range probes are exempt:
        # they may be followed by more ranges of the same kit.
        _consume = "range" not in request.headers
        _key = str(kit)
        with _KIT_SERVE_LOCK:
            _KIT_SERVES.setdefault(_key, [0, False])[0] += 1
        return FileResponse(kit, media_type="application/zip",
                            filename=f"{job['novel']}_ch{job['chapter']:03d}_kit.zip",
                            background=Background(_kit_serve_done, kit, _consume))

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
        cmd = [sys.executable, str(jobs.SCRIPTS / "episode_producer.py"),
               "--new-novel", title]
        try:
            r = subprocess.run(cmd, cwd=str(jobs.SCRIPTS.parent),
                               capture_output=True, text=True, timeout=180,
                               encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            raise HTTPException(504, "creating the novel timed out")
        except OSError as e:
            raise HTTPException(502, f"could not start novel creation: {e}")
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

    @app.delete("/api/novels/{novel_id}")
    def delete_novel(novel_id: str):
        """Permanently delete a novel's folder (chapters, scenes, stills,
        voice, videos). Refused (409) while an app job for this novel is
        queued/running OR a foreign render is live for this root, and the
        resolved folder must sit directly under the novels root -- a
        wrong path refuses instead of deleting the wrong tree. The folder
        is first renamed to a trash sibling (same parent/filesystem) and
        the busy check re-runs: a render that started mid-delete gets its
        folder restored instead of having the tree pulled out from under
        it; otherwise the trash sibling is removed. Job history rows are
        kept (their video links will 404)."""
        novel = _get_novel_or_404(novel_id, root=root)
        store = get_store()

        def _busy():
            return store.has_active_for_novel(novel_id) \
                or jobs.foreign_render_alive(root=root)

        if _busy():
            raise HTTPException(
                409, "a render is queued or running -- "
                     "stop it before deleting a novel")
        target = novel.root.resolve()
        novels_root = novels_module().novels_dir(root).resolve()
        if target.parent != novels_root \
                or target == novels_root or not target.is_dir():
            raise HTTPException(
                500, f"refusing to delete unexpected path for {novel_id!r}")
        title = novel.title
        # Sweep trash stranded by a crash mid-delete (dot-folders are
        # skipped by novel discovery, but don't accumulate forever).
        for _stale in novels_root.glob(f".{glob.escape(target.name)}.trash-*"):
            shutil.rmtree(_stale, ignore_errors=True)
        trash = target.with_name(
            f".{target.name}.trash-{uuid.uuid4().hex[:8]}")
        try:
            target.rename(trash)
        except OSError as e:
            _unlink_quiet(trash)  # rename is atomic; nothing to clean up
            raise HTTPException(502, f"could not delete novel folder: {e}")
        if _busy():  # a render started between the pre-check and here
            try:
                trash.rename(target)  # restore: leave no trash behind
            except OSError:
                logger.warning("delete_novel: could not restore %s from "
                               "trash %s after render race", target, trash)
            raise HTTPException(
                409, "a render is queued or running -- "
                     "stop it before deleting a novel")
        try:
            shutil.rmtree(trash)
        except OSError as e:
            # Partial delete: put back whatever remains rather than
            # stranding a half-deleted trash sibling.
            if trash.is_dir() and not target.exists():
                try:
                    trash.rename(target)
                except OSError:
                    logger.warning("delete_novel: could not restore %s "
                                   "from trash %s after failed rmtree",
                                   target, trash)
            raise HTTPException(502, f"could not delete novel folder: {e}")
        return {"deleted": novel_id, "title": title}

    @app.post("/api/novels/{novel_id}/rename")
    def rename_novel_route(novel_id: str, req: RenameNovelReq):
        """Rename a novel's display title; folder and id are unchanged
        (ids are baked into job history)."""
        title = req.title.strip()
        if not title or len(title) > 120:
            raise HTTPException(422, "title must be 1-120 characters")
        _get_novel_or_404(novel_id, root=root)
        rename = getattr(novels_module(), "rename_novel", None)
        if rename is None:
            raise HTTPException(
                503, "novel rename unavailable (pipeline module missing)")
        try:
            novel = rename(novel_id, title, root=root)
        except KeyError:
            raise HTTPException(404, f"unknown novel: {novel_id}")
        except ValueError as e:
            raise HTTPException(422, str(e) or "title is required")
        return {"id": novel.id, "title": novel.title}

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
    def chapter_board(request: Request, novel_id: str, chapter: int):
        """Storyboard contact sheet (producer --board): regenerated from the
        chapter's stills into the novel's videos dir and served."""
        if _cross_site_get_blocked(request):
            raise HTTPException(403, "cross-site board request blocked (local app only)")
        novel = _get_novel_or_404(novel_id, root=root)
        sheet = novel.videos_dir() / f"ch{chapter:03d}_storyboard.jpg"
        if _sheet_fresh(sheet, novel, chapter):
            return FileResponse(sheet, media_type="image/jpeg",
                                filename=sheet.name)
        cmd = [sys.executable, str(jobs.SCRIPTS / "episode_producer.py"),
               "--board", str(chapter), "--novel", novel_id]
        _started = time.time()
        try:
            r = subprocess.run(cmd, cwd=str(jobs.SCRIPTS.parent),
                               capture_output=True, text=True, timeout=900,
                               encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            raise HTTPException(504, "contact sheet generation timed out")
        except OSError as e:
            raise HTTPException(502, f"could not run board generator: {e}")
        # A producer that failed (or exited 0 having found no stills / refused
        # on the render lock) must not resurrect a STALE sheet from an earlier
        # render as a 200: require a sheet written by THIS run or still-fresh.
        _fresh_now = False
        if sheet.is_file():
            try:
                _fresh_now = sheet.stat().st_mtime >= _started - 2
            except OSError:
                _fresh_now = False
        if sheet.is_file() and (_fresh_now
                                or _sheet_fresh(sheet, novel, chapter)):
            return FileResponse(sheet, media_type="image/jpeg",
                                filename=sheet.name)
        tail = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
        detail = ": " + " | ".join(tail[-2:]) if tail else (
            f": exit {r.returncode}" if r.returncode else "")
        raise HTTPException(
            404, f"no storyboard for chapter {chapter} (render stills first)"
                 + detail)

    # -- Native authoring / publishing parity ------------------------------
    @app.post("/api/novels/{novel_id}/chapters/import", status_code=201)
    def import_chapter(novel_id: str, req: ImportChapterReq):
        """Paste/upload chapter text natively (dashboard import semantics:
        <=2M chars, auto-numbered, never overwrites, atomic write)."""
        novel = _get_novel_or_404(novel_id, root=root)
        text = req.text or ""
        if not text.strip():
            raise HTTPException(
                400, "The chapter text is empty -- paste or upload some text first.")
        if len(text) > 2_000_000:
            raise HTTPException(
                400, "That chapter is too large to import here (over 2 million characters).")
        chapters_dir = novel.chapters_dir()
        chapters_dir.mkdir(parents=True, exist_ok=True)
        existing = [p.name for p in novel.chapter_files()]
        # Allocate the target and write under a UNIQUE tmp name (pid alone
        # collides between threads of this process), then publish with
        # os.link -- atomic and never overwriting. A concurrent import
        # (or a same-named directory) that wins the race just bumps us to
        # the next free number instead of clobbering its chapter.
        for _attempt in range(100):
            try:
                number, filename = _import_chapter_target(
                    existing, req.filename)
            except ValueError as e:
                raise HTTPException(400, str(e))
            dest = chapters_dir / filename
            if dest.is_dir():
                existing.append(filename)
                continue
            tmp = chapters_dir / f".{filename}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            try:
                tmp.write_text(text, encoding="utf-8")
            except OSError:
                tmp.unlink(missing_ok=True)
                raise
            try:
                os.link(tmp, dest)
            except FileExistsError:
                tmp.unlink(missing_ok=True)
                existing.append(filename)
                continue
            except OSError:
                # Filesystem without hardlinks: guarded replace only
                # while the destination is still absent.
                if dest.exists():
                    tmp.unlink(missing_ok=True)
                    existing.append(filename)
                    continue
                tmp.replace(dest)
            else:
                tmp.unlink(missing_ok=True)
            break
        else:
            raise HTTPException(
                409, "could not allocate a chapter filename (concurrent imports?)")
        return {"chapter": number, "filename": filename, "novel": novel.id}

    @app.post("/api/novels/{novel_id}/rights/approve")
    def approve_rights(novel_id: str):
        """Owner-confirm the rights manifest (dashboard /api/approve parity,
        via the pipeline's own rights module + lock). A non-commercial
        entry is NEVER flipped to yes -- rendering approval must not claim
        publication rights the owner does not hold."""
        novel = _get_novel_or_404(novel_id, root=root)
        try:
            rm = _pipeline_module("rights_manifest")
        except Exception as e:
            raise HTTPException(503, f"pipeline rights module unavailable: {e}")
        m = rm.load_rights_manifest(novel.root)
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        for key in ("novel_adaptation_rights", "voice"):
            if key in m:
                if not isinstance(m[key], dict):
                    m[key] = {}  # hand-edited junk: normalize, don't 500
                m[key]["owner_confirmation"] = True
                if not rm._is_non_commercial(m[key].get("commercial_use", "")):
                    m[key]["commercial_use"] = "yes"
                m[key]["reviewer"] = "owner"
                m[key]["reviewed_at"] = now
        for cat in ("image_models", "video_models", "llm_models", "vlm_models",
                    "loras", "music", "sfx", "character_references", "entries"):
            for e in m.get(cat) or []:
                if not isinstance(e, dict):
                    continue
                allowed, _ = rm._commercial_status(e.get("commercial_use", ""))
                if not allowed and not rm._is_non_commercial(e.get("commercial_use", "")):
                    e["commercial_use"] = "yes"
                    e["reviewer"] = "owner"
                    e["reviewed_at"] = now
        rm.save_rights_manifest(m, novel.root)
        ok, blockers, _w = rm.preflight_rights_gate(m)
        return {"ok": ok, "blockers": blockers}

    @app.post("/api/novels/{novel_id}/chapters/{chapter}/director/approve")
    def approve_director(novel_id: str, chapter: int):
        """Owner-confirm this chapter's director package (dashboard
        /api/approve item=director parity, native so it works without :8000)."""
        novel = _get_novel_or_404(novel_id, root=root)
        try:
            dp = _pipeline_module("director_package")
        except Exception as e:
            raise HTTPException(503, f"pipeline director module unavailable: {e}")
        pkg = dp.load_director_package(novel.scenes_dir(), chapter)
        if pkg is None:
            return {"ok": False, "reason": f"No director package for Ch {chapter} yet — render once to generate it"}
        if pkg.get("version") == "placeholder":
            return {"ok": False, "reason": "Director package is a placeholder — generate real content first"}
        pkg["owner_approved"] = True
        pkg["approved_by"] = "owner"
        pkg["approved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        dp.save_director_package(pkg, novel.scenes_dir(), chapter, force=True)
        return {"ok": True, "item": "director", "chapter": chapter}

    @app.post("/api/novels/{novel_id}/chapters/{chapter}/scenes/{scene}")
    def update_scene(novel_id: str, chapter: int, scene: int, req: SceneEditReq):
        """Edit scene fields through the dashboard's scene updater (single
        writer for the script file + its live-render 409 semantics), with
        local validation first so bad calls never spend dashboard checks."""
        novel = _get_novel_or_404(novel_id, root=root)
        if not isinstance(req.fields, dict) or not req.fields:
            raise HTTPException(422, "fields must be a non-empty object")
        bad = set(req.fields) - SCENE_EDITABLE
        if bad:
            raise HTTPException(422, f"Not editable: {sorted(bad)}")
        for k, v in req.fields.items():
            if not isinstance(v, str) or len(v) > 4000:
                raise HTTPException(422, f"Bad value for {k}: must be a short string")
            if k == "animation_style" and v and (OVERRIDE_SCHEMA.get("animation_style") or (None, None, None, None))[3] and v not in OVERRIDE_SCHEMA["animation_style"][3]:
                raise HTTPException(422, f"Unknown animation_style: {v}")
        if novel.chapter_file(chapter) is None:
            raise HTTPException(404, f"chapter {chapter} not found in {novel_id}")
        sf = novel.scenes_dir() / f"ch{chapter:03d}.json"
        if not sf.is_file():
            raise HTTPException(404, f"no script for chapter {chapter} yet (render it once)")
        try:
            script = json.loads(sf.read_text(encoding="utf-8"))
        except Exception as e:
            raise HTTPException(422, f"unparsable script for chapter {chapter}: {e}")
        if isinstance(script, dict):
            script = script.get("scenes", [])
        nums = [s.get("scene_number") for s in script if isinstance(s, dict)]
        if scene not in nums:
            raise HTTPException(404, f"scene {scene} not found in chapter {chapter}")
        if get_store().has_active():
            raise HTTPException(409, "a render job is queued or running in this app -- "
                                     "wait for it (or cancel it) before editing scenes")
        try:
            status, body = clients.dash_request(
                "POST", "scene/update",
                json_body={"chapter": chapter, "scene": scene,
                           "novel": novel_id,
                           "fields": {k: v.strip() for k, v in req.fields.items()}})
        except Exception as e:
            raise HTTPException(502, f"dashboard :8000 not responding (scene edits run through it): {e}")
        if status != 200:
            safe = status if 400 <= status <= 599 else 502
            raise HTTPException(safe, f"dashboard scene update failed: {_redo_detail(body)}")
        return body

    @app.post("/api/publish")
    def publish_episode(req: PublishReq):
        """Direct publish behind the rights gate. Kit remains the fallback;
        nothing publishes unless config publish.enabled AND the rights
        manifest passes the RELEASE gate (non-commercial never passes)."""
        job = get_store().get(req.job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {req.job_id}")
        # Only a completed job publishes. _resolved_output falls back to
        # whatever episode file is on disk, so without this a queued/
        # running (or failed) job could publish a PREVIOUS episode for
        # the chapter -- or race the live render building its package.
        if job.get("status") != "completed":
            raise HTTPException(
                409, f"episode not ready to publish: job status is "
                     f"{job.get('status')!r} -- only a completed job publishes")
        target, novel = _resolved_output(job, root=root)
        if target is None:
            raise HTTPException(404, "episode file not ready")
        # This root's config first (clients.engine_config is pinned to
        # clients.py's own tree); fall back to it when this root has none.
        root_cfg = setup_mod._root_config(Path(root)) if root else {}
        _full_cfg = root_cfg or clients.engine_config()
        try:
            pub_cfg = _pipeline_module("publisher").effective_publish_cfg(_full_cfg)
        except Exception:
            pub_cfg = _full_cfg.get("publish") or {}
        if not pub_cfg.get("enabled"):
            raise HTTPException(409, "publishing is disabled in config.json "
                                     "(publish.enabled=false) -- use the kit")
        try:
            rm = _pipeline_module("rights_manifest")
        except Exception as e:
            raise HTTPException(503, f"pipeline rights module unavailable: {e}")
        manifest = rm.load_rights_manifest(novel.root)
        try:
            ok, blockers, _w = rm.preflight_rights_gate(manifest, for_publish=True)
        except Exception as e:
            # A manifest shape the gate cannot read must fail CLOSED
            # (409), never 500-and-maybe-publish or silently pass.
            raise HTTPException(
                409, f"rights gate: rights manifest could not be checked "
                     f"({e}); failing closed")
        if not ok:
            raise HTTPException(409, "rights gate: " + "; ".join(blockers))
        sf = novel.scenes_dir() / f"ch{job['chapter']:03d}.json"
        try:
            scenes = json.loads(sf.read_text(encoding="utf-8")) if sf.is_file() else []
            if isinstance(scenes, dict):
                scenes = scenes.get("scenes", [])
        except Exception:
            scenes = []
        srt = target.with_suffix(".srt")
        vtt = target.with_suffix(".vtt")
        try:
            pkg = _build_release_package(
                job["chapter"], target, scenes, series_name=novel.title,
                rights_manifest=manifest,
                srt_path=str(srt) if srt.is_file() else None,
                vtt_path=str(vtt) if vtt.is_file() else None)
        except Exception as e:
            raise HTTPException(502, f"release package build failed: {e}")
        logs = []
        try:
            result = _publish_package(pkg, pub_cfg, logs)
        except Exception as e:
            raise HTTPException(502, f"publish step failed: {e}")
        return {"results": result.get("results") if isinstance(result, dict) else result,
                "package_dir": str(target.parent / "release_package"
                                   / f"ch{job['chapter']:03d}"),
                "log_tail": logs[-10:]}

    @app.get("/api/update/check")
    async def update_check():
        def _vt(t):
            parts = [int(x) for x in re.findall(r"\d+", str(t))[:3]]
            return (parts + [0, 0, 0])[:3]

        base = {"current": APP_VERSION, "latest": None, "update_available": False,
                "asset": None,
                "installable": updater_mod.packaged_app_dir() is not None}
        try:
            async with httpx.AsyncClient(
                    timeout=httpx.Timeout(10, connect=5)) as cl:
                r = await cl.get(updater_mod.API_LATEST,
                                 headers=updater_mod.auth_headers())
        except httpx.HTTPError as e:
            return {**base, "reason": f"GitHub unreachable: {e}"}
        if r.status_code != 200:
            return {**base, "reason": "repository is private or offline -- "
                                      "update checks work once it is public"}
        try:
            data = r.json()
        except ValueError:
            return {**base, "reason": "GitHub returned an unexpected response"}
        info = updater_mod.parse_release(data)
        latest = info["version"]
        return {**base, "latest": latest,
                "update_available": bool(latest) and _vt(latest) > _vt(APP_VERSION),
                "release_url": info["release_url"],
                "asset": info["setup"]}

    @app.post("/api/update/install")
    def update_install():
        """Download the latest release's Setup.exe (hash-verified), then
        restart into it. Refused mid-render: installing kills this process."""
        if get_store().has_active():
            raise HTTPException(409, "a render is in progress -- let it "
                                     "finish or cancel it, then update")
        if updater_mod.packaged_app_dir() is None:
            raise HTTPException(400, "update install is only available in "
                                     "the installed app -- dev builds "
                                     "update via git pull")
        try:
            info = updater_mod.install_latest()
        except updater_mod.UpdateError as e:
            raise HTTPException(502, f"update failed: {e}")
        return {"ok": True, "version": info["version"], "restarting": True}

    @app.post("/api/issues/resolve-native")
    def resolve_issues_native(request: Request):
        """Clear blocking criticals directly in issues.json under the
        ledger's own lock -- works even when :8000 is down (the proxy
        resolve 502s then, and a stale CRITICAL blocks renders)."""
        try:
            body = request.json()
        except Exception:
            body = {}
        symptom = body.get("symptom") if isinstance(body, dict) else None
        base = Path(root) if root else HERE.parent
        try:
            cleared = ledger_mod.resolve_native(base, symptom)
        except Exception as e:
            raise HTTPException(500, f"native resolve failed: {e}")
        return {"cleared": cleared}

    @app.get("/api/costs")
    def costs(novel: str = "", chapter: int = 0):
        base = Path(root) if root else HERE.parent
        path = base / "cost_log.json"
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            entries = []
        if isinstance(entries, dict):
            entries = entries.get("entries", [])
        if not isinstance(entries, list):
            entries = []
        matched = [e for e in entries if isinstance(e, dict)
                   and (not chapter or e.get("chapter") == chapter)
                   and (not novel or e.get("novel", "sinners_world") == novel)]
        return {"entries": list(reversed(matched))[:5], "count": len(matched)}

    # -- Clone (video -> template) endpoints; clone.py imported lazily --
    @app.post("/api/clone/analyze")
    def clone_analyze(req: CloneAnalyzeReq):
        # 1-slot: a second analysis (YouTube or TikTok) would race the
        # first for bandwidth/VLM; refuse fast instead of queueing.
        if not _CLONE_ANALYZE_LOCK.acquire(blocking=False):
            raise HTTPException(
                409, "clone analysis already in progress -- wait for it "
                     "to finish")
        try:
            clone_mod = _clone_module()
            try:
                return clone_mod.analyze(req.url, req.include_frames)
            except ValueError as e:
                raise HTTPException(400, str(e))
            except RuntimeError as e:
                raise HTTPException(502, str(e))
        finally:
            _CLONE_ANALYZE_LOCK.release()

    @app.post("/api/clone/save")
    def clone_save(req: CloneSaveReq):
        clone_mod = _clone_module()
        try:
            result = clone_mod.save_template(root, req.template)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if isinstance(result, (tuple, list)) and len(result) == 2:
            return {"name": str(result[0]), "path": str(result[1])}
        return result

    @app.get("/api/clone/templates")
    def clone_templates():
        return _clone_module().list_templates(root)

    @app.get("/api/clone/templates/{name}")
    def clone_template(name: str):
        if not name.strip() or "/" in name or "\\" in name \
                or ".." in name or "\x00" in name:
            raise HTTPException(404, f"unknown template: {name}")
        clone_mod = _clone_module()
        try:
            tpl = clone_mod.load_template(root, name)
        except (FileNotFoundError, KeyError, ValueError):
            raise HTTPException(404, f"unknown template: {name}")
        if tpl is None:
            raise HTTPException(404, f"unknown template: {name}")
        return tpl

    # Voice-change endpoints (prep/install/status) live in voice.py.
    voice_mod.register(app, root=root if root else str(HERE.parent))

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
        headers = {}
        for h in ("content-type", "range", "accept"):
            if request.headers.get(h):
                headers[h] = request.headers[h]
        # Streaming both ways: request body streams up, response streams
        # back (no whole-body buffering -- media/range-sized payloads and
        # slow dashboard endpoints no longer pin memory or first byte).
        client = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10))
        try:
            req = client.build_request(
                request.method, url,
                params=list(request.query_params.multi_items()),
                content=(request.stream()
                         if request.method not in ("GET", "HEAD") else None),
                headers=headers)
            resp = await client.send(req, stream=True)
        except httpx.HTTPError as e:
            # Close the client we just made: the page polls settings
            # through here, so every dashboard-down poll would otherwise
            # leak a connection pool.
            await client.aclose()
            raise HTTPException(
                502, "dashboard :8000 not responding (start it from "
                     f"Connect models): {e}")
        # set-cookie stays behind: a dashboard cookie must not land on
        # this app's origin (the NiceGUI UI talks to :8000 directly).
        # content-length/content-encoding go too: httpx may decode a
        # gzipped upstream body while streaming, and forwarding the
        # compressed length against decoded bytes truncates the response.
        out_headers = {k: v for k, v in resp.headers.items()
                       if k.lower() not in ("content-type",
                                            "transfer-encoding", "connection",
                                            "set-cookie", "content-length",
                                            "content-encoding")}

        async def _close():
            await resp.aclose()
            await client.aclose()

        async def _stream():
            # finally-close (not Background alone): on client disconnect
            # the generator is cancelled/closed here, which is the path
            # that must release the upstream response + client.
            try:
                async for chunk in resp.aiter_bytes():
                    yield chunk
            finally:
                await _close()

        return StreamingResponse(
            _stream(), status_code=resp.status_code,
            media_type=resp.headers.get("content-type"),
            headers=out_headers, background=Background(_close))

    # Sweep trash stranded by a delete whose process died mid-rename:
    # dot-folders are invisible to novel discovery, so without this they
    # leak disk forever.
    try:
        _novels_root = novels_module().novels_dir(root)
        for _stale in _novels_root.glob(".*.trash-*"):
            shutil.rmtree(_stale, ignore_errors=True)
    except Exception:
        pass

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1",
                port=int(os.environ.get("ANIME_APP_PORT", "8010")))
