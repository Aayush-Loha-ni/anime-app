"""Thin adapters for the three local model services.

URLs and model names come from hermes-skill/scripts/config.json (the single
source of truth the producer reads), with loopback defaults here when unset:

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
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

import jobs  # no cycle: jobs imports keepawake+stdlib only

SCRIPTS = jobs.pipeline_scripts_dir()
_DEFAULT_SCRIPTS = SCRIPTS
CONFIG_PATH = SCRIPTS / "config.json"
DASHBOARD_URL = "http://127.0.0.1:8000"


def engine_config():
    try:
        # Dynamic at call time, not the import-time CONFIG_PATH: honor a
        # redirected jobs.SCRIPTS, else re-probe the layout (1-2 stats/call).
        scripts = (jobs.SCRIPTS if jobs.SCRIPTS != _DEFAULT_SCRIPTS
                   else jobs.pipeline_scripts_dir())
        data = json.loads((scripts / "config.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _cfg_url(cfg, key, default):
    return cfg.get(key) or default  # key present-but-null must not build "None/..." URLs


def _llm_base_url(cfg):
    # Callers append /v1/...; hosted bases are pasted WITH /v1 — strip once.
    base = str(_cfg_url(cfg, 'llm_url', 'http://127.0.0.1:8080')).rstrip("/")
    return base[:-3] if base.endswith("/v1") else base


def _probe(url, timeout=2.5, headers=None):
    try:
        r = httpx.get(url, timeout=timeout, headers=headers)
        return r.status_code, r
    except Exception as e:
        return None, e


def _bearer(cfg, key="llm_api_key"):
    k = cfg.get(key) or ""
    return {"Authorization": f"Bearer {k}"} if k else None


_FFMPEG_DETAIL_CACHE = {}


def _ffmpeg_status(cfg):
    ffmpeg = shutil.which(str(cfg.get("ffmpeg") or "ffmpeg"))
    detail = ""
    if ffmpeg:
        if ffmpeg in _FFMPEG_DETAIL_CACHE:
            detail = _FFMPEG_DETAIL_CACHE[ffmpeg]
        else:
            try:
                v = subprocess.run([ffmpeg, "-version"], capture_output=True,
                                   text=True, timeout=3).stdout.splitlines()
                detail = v[0] if v else ffmpeg
                _FFMPEG_DETAIL_CACHE[ffmpeg] = detail  # cache successes only
            except Exception as e:
                detail = f"{ffmpeg} ({e})"
    return {"ok": bool(ffmpeg), "path": ffmpeg, "detail": detail}


def _probe_llm(cfg):
    base = _llm_base_url(cfg)
    code, r = _probe(f"{base}/v1/models",
                     headers=_bearer(cfg))
    model_ids = []
    if code == 200:
        try:
            model_ids = [m.get("id") for m in r.json().get("data", [])]
        except Exception:
            pass
    return {"ok": code == 200, "url": base,
            "models": model_ids,
            "detail": "" if code == 200 else f"GET /v1/models -> {code or 'unreachable'}"}


def _probe_comfy(cfg):
    url = _cfg_url(cfg, 'comfyui_url', 'http://localhost:8188')
    code, _r = _probe(f"{url}/system_stats")
    return {"ok": code == 200, "url": url,
            "detail": "" if code == 200 else f"GET /system_stats -> {code or 'unreachable'}"}


def _probe_tts(cfg):
    if str(cfg.get("tts_provider", "local") or "local") == "local":
        url = _cfg_url(cfg, 'tts_url', 'http://localhost:5003')
        code, r = _probe(f"{url}/health")
        tts = {"ok": False, "url": url, "loaded": False, "stale": None,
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
        return tts
    # Hosted TTS: probe the API's models listing with its own auth;
    # anything but a 200 is reported down (no silent ok from config).
    if str(cfg.get("tts_provider") or "") == "elevenlabs":
        probe_url = "https://api.elevenlabs.io/v1/models"
        headers = {"xi-api-key": cfg.get("tts_api_key") or ""} if cfg.get("tts_api_key") else None
    else:
        base = str(cfg.get("tts_api_url") or "").rstrip("/")
        probe_url = f"{base}/models" if base else ""
        headers = _bearer(cfg, "tts_api_key")
    if not probe_url:
        return {"ok": False, "url": "", "loaded": False, "stale": False,
                "detail": "tts_api_url not configured"}
    code, _r = _probe(probe_url, headers=headers)
    return {"ok": code == 200, "url": probe_url, "loaded": code == 200,
            "stale": False,
            "detail": "ok" if code == 200 else f"GET /models -> {code or 'unreachable'}"}


def _probe_dashboard(cfg):
    code, _ = _probe(f"{DASHBOARD_URL}/api/novels")
    return {"ok": code == 200, "url": DASHBOARD_URL,
            "detail": "" if code == 200 else "pipeline dashboard :8000 not responding"}


def health(cfg=None):
    """Probe every service concurrently; never raises. Down is a status,
    not an error. (Serial probes cost up to ~2.5s each when a service is
    down — the common case right when the UI/supervisor watch health.)"""
    cfg = engine_config() if cfg is None else cfg
    probes = {"llm": _probe_llm, "comfyui": _probe_comfy, "tts": _probe_tts,
              "ffmpeg": _ffmpeg_status, "dashboard": _probe_dashboard}
    out = {}

    def _timed(fn):
        # Time INSIDE the worker: stamping at submit and reading at
        # result() in dict order measures queue wait, so every probe
        # inherited the slowest probe's wall time.
        t0 = time.monotonic()
        res = fn(cfg)
        res["ms"] = round((time.monotonic() - t0) * 1000)
        return res

    with ThreadPoolExecutor(max_workers=len(probes)) as ex:
        futs = {key: ex.submit(_timed, fn) for key, fn in probes.items()}
        for key, fut in futs.items():
            try:
                out[key] = fut.result()
            except Exception as e:  # one bad probe must not take health down
                msg = f"probe error: {e}"
                out[key] = {
                    "llm": {"ok": False, "url": "", "models": [], "detail": msg},
                    "comfyui": {"ok": False, "url": "", "detail": msg},
                    "tts": {"ok": False, "url": "", "loaded": False,
                            "stale": None, "detail": msg},
                    "ffmpeg": {"ok": False, "path": None, "detail": msg},
                    "dashboard": {"ok": False, "url": DASHBOARD_URL,
                                  "detail": msg},
                }[key]
    out["quality"] = cfg.get("quality", "fast")
    # ComfyUI is required only when a still/video provider resolves to it
    # (both default there when unset, so local-default behavior is unchanged);
    # hosted fal/openai-compatible stills+video make a dead ComfyUI irrelevant.
    # The comfyui pill above still reports the raw probe either way.
    comfy_needed = (str(cfg.get("image_provider") or "comfyui") == "comfyui"
                    or str(cfg.get("video_provider") or "comfyui") == "comfyui")
    out["ok"] = (out["llm"]["ok"] and (out["comfyui"]["ok"] or not comfy_needed)
                 and out["tts"]["ok"] and out["ffmpeg"]["ok"])
    return out


def tts_synth(text, speed=1.0, cfg=None, timeout=300):
    """One preview line through the real TTS server. Returns WAV bytes."""
    cfg = engine_config() if cfg is None else cfg
    provider = str(cfg.get("tts_provider", "local") or "local")
    if provider == "openai-compatible":
        base = str(cfg.get("tts_api_url") or "").rstrip("/")
        if not base:
            raise ValueError("tts_api_url is not configured "
                             "(Settings -> APIs -> Voice API URL)")
        payload = {"model": cfg.get("tts_api_model") or "tts-1",
                   "input": text[:600],
                   "voice": cfg.get("tts_voice") or "alloy",
                   "response_format": "wav"}
        if "together" not in base.lower():
            payload["speed"] = float(speed)
        r = httpx.post(f"{base}/audio/speech", json=payload,
                       headers=_bearer(cfg, "tts_api_key"),
                       timeout=httpx.Timeout(timeout, connect=10.0))
    elif provider == "elevenlabs":
        voice = str(cfg.get("tts_voice") or "").strip()
        headers = {"xi-api-key": cfg.get("tts_api_key") or ""} if cfg.get("tts_api_key") else None
        r = httpx.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice}?output_format=wav_24000",
            json={"text": text[:600],
                  "model_id": cfg.get("tts_api_model") or "eleven_multilingual_v2",
                  "voice_settings": {"speed": float(speed)}},
            headers=headers, timeout=httpx.Timeout(timeout, connect=10.0))
    else:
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
            f"{_llm_base_url(cfg)}/v1/chat/completions",
            headers=_bearer(cfg),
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
