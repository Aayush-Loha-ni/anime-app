"""Thin adapters for the three local model services.

URLs and model names come from hermes-skill/scripts/config.json (the single
source of truth the producer reads) -- never hard-coded here:

  llama.cpp  :8080  GET  /v1/models                 (llm_health in producer)
                      POST /v1/chat/completions        (llm_chat in producer)
  ComfyUI    :8188  GET  /system_stats               (ensure_comfyui probe)
                      render submit/poll stays in the producer: it owns the
                      workflow graphs (still/H3/EchoMimic) and cache keys.
  Qwen3-TTS  :5003  GET  /health {status, loaded, stale}
                      POST /cosy {text, speed} -> audio/wav
                      (cosy-server/server.py; voice clone ref is server-side
                      in cosy-server/ref.json, clients send no ref audio)
  Dashboard  :8000  POST /api/redo {chapter, scene, novel}
                      (pipeline_server.py -- the producer's own per-scene
                      redo path; this app never re-implements scene renders)
"""
import json
import shutil
import subprocess
from pathlib import Path

import httpx

SCRIPTS = Path(__file__).resolve().parent.parent / "hermes-skill" / "scripts"
CONFIG_PATH = SCRIPTS / "config.json"
DASHBOARD_URL = "http://127.0.0.1:8000"


def engine_config():
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _cfg_url(cfg, key, default):
    return cfg.get(key) or default  # key present-but-null must not build "None/..." URLs


def _probe(url, timeout=2.5):
    try:
        r = httpx.get(url, timeout=timeout)
        return r.status_code, r
    except Exception as e:
        return None, e


def health(cfg=None):
    """Probe every service; never raises. Down is a status, not an error."""
    cfg = engine_config() if cfg is None else cfg
    out = {}

    code, r = _probe(f"{_cfg_url(cfg, 'llm_url', 'http://127.0.0.1:8080')}/v1/models")
    model_ids = []
    if code == 200:
        try:
            model_ids = [m.get("id") for m in r.json().get("data", [])]
        except Exception:
            pass
    out["llm"] = {"ok": code == 200, "url": _cfg_url(cfg, 'llm_url', 'http://127.0.0.1:8080'),
                  "models": model_ids,
                  "detail": "" if code == 200 else f"GET /v1/models -> {code or 'unreachable'}"}

    code, r = _probe(f"{_cfg_url(cfg, 'comfyui_url', 'http://localhost:8188')}/system_stats")
    out["comfyui"] = {"ok": code == 200, "url": _cfg_url(cfg, 'comfyui_url', 'http://localhost:8188'),
                      "detail": "" if code == 200 else f"GET /system_stats -> {code or 'unreachable'}"}

    code, r = _probe(f"{_cfg_url(cfg, 'tts_url', 'http://localhost:5003')}/health")
    tts = {"ok": False, "url": _cfg_url(cfg, 'tts_url', 'http://localhost:5003'), "loaded": False, "stale": None,
           "detail": f"GET /health -> {code or 'unreachable'}"}
    if code == 200:
        try:
            body = r.json()
            tts["loaded"] = bool(body.get("loaded"))
            tts["stale"] = body.get("stale")
            tts["engine"] = body.get("engine")
            # Producer gate: status ok AND loaded AND not stale (ref changed).
            tts["ok"] = body.get("status") == "ok" and tts["loaded"] and not tts["stale"]
            tts["detail"] = "ok" if tts["ok"] else (
                "ref.json changed since TTS start (stale) -- restart TTS"
                if tts["stale"] else "TTS model not loaded yet")
        except Exception as e:
            tts["detail"] = f"/health unparsable: {e}"
    out["tts"] = tts

    ffmpeg = shutil.which(str(cfg.get("ffmpeg") or "ffmpeg"))
    detail = ""
    if ffmpeg:
        try:
            v = subprocess.run([ffmpeg, "-version"], capture_output=True,
                               text=True, timeout=10).stdout.splitlines()
            detail = v[0] if v else ffmpeg
        except Exception as e:
            detail = f"{ffmpeg} ({e})"
    out["ffmpeg"] = {"ok": bool(ffmpeg), "path": ffmpeg, "detail": detail}

    code, _ = _probe(f"{DASHBOARD_URL}/api/novels")
    out["dashboard"] = {"ok": code == 200, "url": DASHBOARD_URL,
                        "detail": "" if code == 200 else "pipeline dashboard :8000 not responding"}

    out["quality"] = cfg.get("quality", "fast")
    out["ok"] = out["llm"]["ok"] and out["comfyui"]["ok"] and out["tts"]["ok"] and out["ffmpeg"]["ok"]
    return out


def tts_synth(text, speed=1.0, cfg=None, timeout=300):
    """One preview line through the real TTS server. Returns WAV bytes."""
    cfg = engine_config() if cfg is None else cfg
    url = f"{_cfg_url(cfg, 'tts_url', 'http://localhost:5003')}/cosy"
    r = httpx.post(url, json={"text": text[:600], "speed": float(speed)},
                   timeout=httpx.Timeout(timeout, connect=10.0))
    r.raise_for_status()
    return r.content


def dash_request(method, path, json_body=None, params=None, timeout=120):
    """One synchronous call to the bundled dashboard API (/api/<path>).
    Returns (status, body) with body parsed JSON or {detail: text}.
    Raises httpx.HTTPError on transport failure for the caller to map."""
    r = httpx.request(method, f"{DASHBOARD_URL}/api/{path}",
                      json=json_body, params=params,
                      timeout=httpx.Timeout(timeout, connect=10))
    try:
        body = r.json()
    except Exception:
        body = {"detail": r.text[:500]}
    return r.status_code, body


def apply_quality(quality, cfg=None):
    """Best-effort: set fast/final via the dashboard's engine endpoint.

    The producer CLI has no quality flag; config.json is global, so the
    dashboard (its authoritative writer, returns applied truthfully) is the
    right door. Returns True only when it confirms applied.
    """
    if quality not in ("fast", "final"):
        return False
    try:
        r = httpx.post(f"{DASHBOARD_URL}/api/config/engine",
                       json={"engine": "h3", "quality": quality}, timeout=15)
        return bool(r.status_code == 200 and r.json().get("applied"))
    except Exception:
        return False


def redo_scene(novel, chapter, scene, timeout=30):
    """Ask the dashboard (:8000) to redo one scene. Returns (status, body).

    Raises httpx.HTTPError when the dashboard is unreachable; a non-200
    answer is returned, not raised, so the caller can surface its detail.
    """
    r = httpx.post(f"{DASHBOARD_URL}/api/redo",
                   json={"chapter": int(chapter), "scene": int(scene),
                         "novel": novel},
                   timeout=httpx.Timeout(timeout, connect=5.0))
    try:
        body = r.json()
    except Exception:
        body = {"detail": r.text[:500]}
    return r.status_code, body


def llm_publish_copy(title, chapter_excerpt, cfg=None, timeout=120):
    """Best-effort YouTube title/description/hashtags via llama. None on failure."""
    cfg = engine_config() if cfg is None else cfg
    prompt = (
        "Write YouTube publish copy for an anime episode adapted from a novel.\n"
        f"Series title: {title}\nChapter opening:\n{chapter_excerpt[:3000]}\n\n"
        "Reply with ONLY a JSON object: "
        '{"title": "...", "description": "...", "hashtags": ["...", ...]}')
    try:
        r = httpx.post(
            f"{_cfg_url(cfg, 'llm_url', 'http://127.0.0.1:8080')}/v1/chat/completions",
            json={"model": cfg.get("llm_model"), "stream": False,
                  "temperature": 0.7, "max_tokens": 600,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=httpx.Timeout(timeout, connect=10.0))
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        start, end = content.find("{"), content.rfind("}")
        data = json.loads(content[start:end + 1])
        return {"title": str(data.get("title") or ""),
                "description": str(data.get("description") or ""),
                "hashtags": [str(h) for h in data.get("hashtags", []) if h]}
    except Exception:
        return None
