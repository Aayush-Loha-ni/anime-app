"""First-run model connection for installed copies.

The installer ships code, not models (the GGUFs + ComfyUI models are tens of
GB and machine-specific). This module is the "connect your models" half:

  detect(root, cfg, home)  -- find llama-server / GGUFs / ComfyUI Desktop /
                              shared folders / TTS deps on THIS machine
  apply(root, fields)      -- fill hermes-skill/scripts/config.json from
                              config.template.json (tokens __HOME__/__ROOT__),
                              merging wizard overrides; backs up the old one
  start_services(...)      -- one-shot detached launches, mirroring the
                              producer's own recipes exactly:
                              LLM  scripts/launch_llm.py (config-driven)
                              TTS  <this python> cosy-server/server.py
                              Comfy comfy_launch.ps1 replay, else the
                                    Comfy Desktop GUI exe
                              Dashboard scripts/pipeline_server.py
                              (the producer also auto-starts LLM/TTS during
                              renders; this is preflight convenience, and
                              healthy services are never relaunched)
"""
import glob as _glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import clients

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "hermes-skill" / "scripts"


def _first_existing(candidates, root=None):
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if p.is_file():
            return str(c)
        # A relative cfg path is relative to the install root, not to
        # whatever cwd the server happened to start in.
        if root is not None and not p.is_absolute():
            cand = Path(root) / p
            if cand.is_file():
                return str(cand)
    return ""


def _first_glob(pattern):
    # stdlib glob: Path(parent).glob(name) returns [] when the parent part
    # itself contains a wildcard (e.g. ComfyUI-Installs/*/ComfyUI/output).
    hits = sorted(_glob.glob(str(pattern)))
    return hits[0] if hits else ""


def _root_config(root):
    """Config under THIS root (not clients.py's module-global path)."""
    try:
        data = json.loads((root / "hermes-skill" / "scripts" / "config.json")
                          .read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _ref_ready(root):
    """Mirror cosy-server/server.py _get()'s loading order -- it is the
    loader, so its notion of 'ready' wins: finetuned checkpoint >
    narrator preset > saved hybrid prompt > wav+text clone. Relative
    paths resolve against ROOT (the server's HERE.parent), NOT against
    cosy-server/. (episode_producer._tts_fingerprint uses ref.parent --
    a pre-existing disagreement, reported not fixed here.)"""
    ref = root / "cosy-server" / "ref.json"
    if not ref.is_file():
        return False
    try:
        data = json.loads(ref.read_text(encoding="utf-8-sig"))
    except Exception:
        return False
    if not isinstance(data, dict):
        return False

    def _root_rel(v):
        p = Path(str(v or ""))
        return p if p.is_absolute() else root / p

    if data.get("finetuned_model"):
        return (_root_rel(data.get("finetuned_model")) / "config.json").is_file()
    nar = data.get("narrator")
    if isinstance(nar, dict) and nar.get("enabled"):
        return True
    if data.get("hybrid_prompt"):
        return _root_rel(data.get("hybrid_prompt")).is_file()
    return bool(str(data.get("text") or "").strip() and data.get("wav")) \
        and _root_rel(data.get("wav")).is_file()


def detect(root=None, cfg=None, home=None):
    root = Path(root) if root else ROOT
    home = Path(home) if home else Path.home()
    cfg = _root_config(root) if cfg is None else cfg
    local = home / "AppData" / "Local"
    models_dir = home / "llama-server" / "models"

    cfg_gguf_name = Path(str(cfg.get("llm_gguf") or "")).name
    ggufs = [p for p in sorted(models_dir.glob("*.gguf"))
             if not p.name.lower().startswith("mmproj")] \
        if models_dir.is_dir() else []
    vlm = [p for p in ggufs if "vl" in p.name.lower()]

    shared = local / "Comfy-Desktop" / "ComfyUI-Shared"
    installs = local / "Comfy-Desktop" / "ComfyUI-Installs"

    def spec(name):
        try:
            return importlib.util.find_spec(name) is not None
        except Exception:
            return False

    cfg_path = root / "hermes-skill" / "scripts" / "config.json"
    if not cfg_path.is_file():
        cfg_state = "missing"
    else:
        try:
            text = cfg_path.read_text(encoding="utf-8-sig")
            cfg_state = ("unresolved template tokens"
                         if "__HOME__" in text or "__ROOT__" in text
                         else "applied")
        except Exception:
            cfg_state = "unreadable"

    ref_ready = _ref_ready(root)

    return {
        "llama_exe": _first_existing([
            cfg.get("llm_exe"),
            home / "llama-server" / "llama-cpp" / "llama-server.exe",
            shutil.which("llama-server") or ""], root=root),
        "llm_gguf": _first_existing([
            cfg.get("llm_gguf"),
            models_dir / cfg_gguf_name if cfg_gguf_name else "",
            str(ggufs[0]) if ggufs else ""], root=root),
        "llm_vlm_gguf": _first_existing([
            cfg.get("llm_vlm_gguf"),
            str(vlm[0]) if vlm else "",
            _first_glob(str(models_dir / "*VL*.gguf"))], root=root),
        "llm_vlm_mmproj": _first_existing([
            cfg.get("llm_vlm_mmproj"),
            _first_glob(str(models_dir / "mmproj*.gguf"))], root=root),
        "comfy_exe": _first_existing([
            cfg.get("comfy_exe"),
            local / "Programs" / "Comfy Desktop" / "Comfy Desktop.exe"],
            root=root),
        "comfyui_input": str(shared / "input") if (shared / "input").is_dir()
                         else str(cfg.get("comfyui_input") or ""),
        "comfyui_output": str(shared / "output") if (shared / "output").is_dir()
                          else str(cfg.get("comfyui_output") or ""),
        "comfyui_output_fallback": _first_glob(
            str(installs / "*" / "ComfyUI" / "output"))
        or str(cfg.get("comfyui_output_fallback") or ""),
        "comfy_launch_cache": (root / ".comfy_launch.json").is_file(),
        "tts_deps": {"torch": spec("torch"), "qwen_tts": spec("qwen_tts"),
                     "soundfile": spec("soundfile")},
        "tts_ref_ready": ref_ready,
        "ffmpeg": shutil.which(str(cfg.get("ffmpeg") or "ffmpeg")) or "",
        "python": sys.version.split()[0],
        "config_state": cfg_state,
        "config_path": str(cfg_path),
    }


def _substitute(value, root, home):
    if isinstance(value, str):
        has_token = "__HOME__" in value or "__ROOT__" in value
        out = value.replace("__HOME__", str(home)).replace("__ROOT__", str(root))
        # Slash conversion is cosmetic for paths (Windows accepts both) and
        # ONLY safe on token-bearing strings: applied to every string it
        # mangled non-path values -- tts_model "Qwen/Qwen3-TTS-..." became
        # "Qwen\Qwen3-..." (verified against the live config).
        if has_token and os.name == "nt" and "://" not in out:
            out = out.replace("/", "\\")
        return out
    if isinstance(value, dict):
        return {(k if not isinstance(k, str) else _substitute(k, root, home)):
                _substitute(v, root, home) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, root, home) for v in value]
    return value


_apply_lock = threading.Lock()


def apply(root=None, fields=None, home=None):
    # Serializes concurrent wizard applies (double-click / two tabs):
    # without this they shared one tmp name and raced os.replace.
    with _apply_lock:
        return _apply_unlocked(root=root, fields=fields, home=home)


def _apply_unlocked(root=None, fields=None, home=None):
    """Write config.json from the template (+ wizard overrides).

    Returns (config, warnings). The previous config is backed up to
    config.json.bak-animeapp -- a single rolling backup of the immediate
    predecessor (a second apply replaces it; that is the undo-one-step
    semantics). Missing/empty model paths warn, never block -- the user
    may install them after applying. Field semantics: omitted/None keeps
    the template value, explicit "" clears it."""
    root = Path(root) if root else ROOT
    home = Path(home) if home else Path.home()
    scripts = root / "hermes-skill" / "scripts"
    template = scripts / "config.template.json"
    dest = scripts / "config.json"
    if template.is_file():
        base = json.loads(template.read_text(encoding="utf-8-sig"))
    elif dest.is_file():
        base = json.loads(dest.read_text(encoding="utf-8-sig"))
    else:
        base = {}
    cfg = _substitute(base, root, home)
    # Fields merge AFTER substitution, so a field value is never token-
    # expanded by this apply. None = omitted (keep template); "" clears.
    for k, v in (fields or {}).items():
        if v is not None:
            cfg[k] = v
    for d in ("chapters", "videos", "scenes", "images", "voice",
              "characters", "music", "sfx", "novels"):
        (root / d).mkdir(parents=True, exist_ok=True)
    index = root / "novels" / "index.json"
    if not index.is_file():
        index.write_text(json.dumps({"version": 1, "novels": []}, indent=2),
                         encoding="utf-8")
    if dest.is_file():
        shutil.copy2(dest, dest.with_name("config.json.bak-animeapp"))
    # Unique tmp per apply + cleanup: a fixed name made concurrent applies
    # share one scratch file (Windows replace then loses or corrupts).
    tmp = dest.with_name(f"config.json.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    try:
        tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        # A producer mid-read holds no FILE_SHARE_DELETE on Windows, so a
        # replace can briefly PermissionError; retry like the kit builder.
        for attempt in range(4):
            try:
                os.replace(tmp, dest)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.3)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
    warnings = []
    for key in ("llm_exe", "llm_gguf", "llm_vlm_gguf", "llm_vlm_mmproj",
                "comfy_exe", "comfyui_input", "comfyui_output"):
        val = str(cfg.get(key) or "")
        if not val:
            warnings.append(f"{key} is empty")
        elif not Path(val).exists():
            warnings.append(f"{key} not found: {val}")
    return cfg, warnings


_detached = []  # retain Popen objects: discarding a running one warns on GC


def spawn_detached(cmd, cwd, log_path):
    """Detached like the producer's _launch_detached, but logged to a file
    so a wizard-launched service that dies immediately explains itself."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Append-forever logs grow unbounded across restarts; rotate once past
    # 10 MB (previous run kept as <name>.log.1) instead of truncating the
    # crash log a user may be about to read.
    try:
        if log_path.is_file() and log_path.stat().st_size > 10_000_000:
            os.replace(log_path, log_path.with_name(log_path.name + ".1"))
    except OSError:
        pass
    lf = open(log_path, "ab")
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    else:
        kw["start_new_session"] = True
    try:
        popen = subprocess.Popen(cmd, cwd=str(cwd), stdin=subprocess.DEVNULL,
                                 stdout=lf, stderr=subprocess.STDOUT,
                                 close_fds=True, **kw)
    finally:
        # The child holds its own dup of the handle; closing the parent
        # copy deterministically (not at GC) frees log rotation/deletion.
        lf.close()
    _detached.append(popen)
    return popen


_start_lock = threading.Lock()


def start_services(root=None, want=None, cfg=None, spawn=None, health_fn=None):
    # Health-probe-then-spawn is check-then-act: two concurrent starts
    # (double-click, two tabs) would both see "down" and launch twice.
    # The lock serializes the whole probe+spawn sequence in-process.
    with _start_lock:
        return _start_services_locked(root=root, want=want, cfg=cfg,
                                      spawn=spawn, health_fn=health_fn)


def _svc_ok(health, name):
    svc = health.get(name) if isinstance(health, dict) else None
    return bool(svc.get("ok")) if isinstance(svc, dict) else False


def _start_services_locked(root=None, want=None, cfg=None, spawn=None,
                           health_fn=None):
    """Start the wanted down-services once. Healthy ones are skipped --
    never relaunch a serving model (the bind-race zombie lesson)."""
    root = Path(root) if root else ROOT
    cfg = clients.engine_config() if cfg is None else cfg
    spawn = spawn or spawn_detached
    health = (health_fn or clients.health)(cfg)
    want = want or {}
    log_dir = root / "anime_app" / "logs" / "services"
    result = {"started": [], "skipped": [], "errors": []}

    def run(name, cmd, cwd):
        try:
            spawn(cmd, cwd, log_dir / f"{name}.log")
            result["started"].append(name)
        except Exception as e:
            result["errors"].append({"service": name, "error": str(e)})

    scripts = root / "hermes-skill" / "scripts"
    if want.get("llama"):
        if _svc_ok(health, "llm"):
            result["skipped"].append({"service": "llama", "reason": "already serving"})
        elif Path(str(cfg.get("llm_exe") or "")).is_file() \
                and Path(str(cfg.get("llm_gguf") or "")).is_file():
            run("llama", [sys.executable, str(scripts / "launch_llm.py")], root)
        else:
            result["errors"].append({"service": "llama", "error":
                "llama-server.exe or model GGUF not found -- use Connect models first"})
    if want.get("tts"):
        if _svc_ok(health, "tts"):
            result["skipped"].append({"service": "tts", "reason": "already serving"})
        else:
            d = detect(root, cfg)
            deps = d["tts_deps"]
            missing = [k for k, ok in deps.items() if not ok]
            server = root / "cosy-server" / "server.py"
            if missing:
                result["errors"].append({"service": "tts", "error":
                    f"missing Python deps {missing} -- pip install -r requirements-tts.txt"})
            elif not server.is_file():
                result["errors"].append({"service": "tts", "error":
                    f"TTS server missing: {server}"})
            elif not d["tts_ref_ready"]:
                # Spawning anyway would load the model for minutes, then
                # die in lifespan on the missing reference -- say so now.
                result["errors"].append({"service": "tts", "error":
                    "TTS reference not set up -- create cosy-server/ref.json "
                    "from ref.json.example (your clip + its exact transcript, "
                    "or enable the narrator preset), then retry"})
            else:
                run("tts", [sys.executable, str(server)], server.parent)
    if want.get("comfyui"):
        if _svc_ok(health, "comfyui"):
            result["skipped"].append({"service": "comfyui", "reason": "already serving"})
        elif (root / ".comfy_launch.json").is_file() \
                and (root / "comfy_launch.ps1").is_file():
            run("comfyui", ["powershell", "-NoProfile", "-NonInteractive",
                            "-ExecutionPolicy", "Bypass", "-File",
                            str(root / "comfy_launch.ps1")], root)
        elif Path(str(cfg.get("comfy_exe") or "")).is_file():
            run("comfyui", [str(cfg["comfy_exe"])], root)
        else:
            result["errors"].append({"service": "comfyui", "error":
                "no recorded ComfyUI launch (.comfy_launch.json) and no Comfy "
                "Desktop exe -- install ComfyUI, launch it once, then retry"})
    if want.get("dashboard"):
        if _svc_ok(health, "dashboard"):
            result["skipped"].append({"service": "dashboard", "reason": "already serving"})
        elif (scripts / "pipeline_server.py").is_file():
            run("dashboard", [sys.executable, str(scripts / "pipeline_server.py")],
                scripts)
        else:
            result["errors"].append({"service": "dashboard", "error":
                f"dashboard missing: {scripts / 'pipeline_server.py'}"})
    return result
