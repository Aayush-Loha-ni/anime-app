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
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import clients
from jobs import pipeline_scripts_dir  # no cycle: jobs imports keepawake+stdlib only

ROOT = Path(__file__).resolve().parent.parent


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
        data = json.loads((pipeline_scripts_dir(root) / "config.json")
                          .read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _ref_check(root):
    """(ready, reason) mirroring cosy-server/server.py _get()'s loading
    order -- it is the loader, so its notion of 'ready' wins: finetuned
    checkpoint > narrator preset > saved hybrid prompt > wav+text clone.
    Relative paths resolve against ROOT (the server's HERE.parent), NOT
    against cosy-server/. (episode_producer._tts_fingerprint uses
    ref.parent -- a pre-existing disagreement, reported not fixed here.)
    Note there is NO fallback: a set hybrid_prompt whose file is missing
    makes the server die at startup (torch.load raises), hence the wizard
    refusing with this specific reason beats a doomed spawn+died-log."""
    ref = root / "cosy-server" / "ref.json"
    if not ref.is_file():
        return False, ("cosy-server/ref.json missing -- copy ref.json.example, "
                       "set your reference clip + its exact transcript")
    try:
        data = json.loads(ref.read_text(encoding="utf-8-sig"))
    except Exception as e:
        return False, f"cosy-server/ref.json is not valid JSON ({e})"
    if not isinstance(data, dict):
        return False, "cosy-server/ref.json is not a JSON object"

    def _root_rel(v):
        p = Path(str(v or ""))
        return p if p.is_absolute() else root / p

    # A truthy non-dict narrator kills the TTS server outright (it calls
    # narrator.get(...) in _narrator/_ref_fingerprint) whatever else is
    # configured -- mirror that instead of falling through to wav+text.
    if data.get("narrator") and not isinstance(data.get("narrator"), dict):
        return False, ("narrator must be an object like "
                       "{\"enabled\": true, ...} in cosy-server/ref.json "
                       f"(got {type(data.get('narrator')).__name__})")
    if data.get("finetuned_model"):
        cfg_path = _root_rel(data.get("finetuned_model")) / "config.json"
        return cfg_path.is_file(), ("" if cfg_path.is_file() else
                                     f"fine-tuned checkpoint config missing: {cfg_path}")
    nar = data.get("narrator")
    if isinstance(nar, dict) and nar.get("enabled"):
        return True, ""
    if data.get("hybrid_prompt"):
        p = _root_rel(data.get("hybrid_prompt"))
        return p.is_file(), ("" if p.is_file() else
                              f"hybrid prompt file missing: {p} (the TTS server loads "
                              "this exact file at startup; restore it, or remove "
                              "hybrid_prompt to clone from wav+text instead)")
    wav_ok = bool(data.get("wav")) and _root_rel(data.get("wav")).is_file()
    text_ok = bool(str(data.get("text") or "").strip())
    return bool(wav_ok and text_ok), ("" if wav_ok and text_ok else
                                       f"wav+text clone needs both a reference wav "
                                       f"(exists={wav_ok}) and its transcript (set={text_ok})")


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

    def torch_cuda():
        # CUDA build check WITHOUT importing torch (status is polled):
        # the wheel version string carries it ("2.x+cu128" vs "2.x+cpu").
        # A CPU wheel passes the presence check above while making voice
        # generation minutes-per-line — say so in the status payload.
        try:
            from importlib.metadata import version as _pkg_version
            return "+cu" in _pkg_version("torch")
        except Exception:
            return None

    cfg_path = pipeline_scripts_dir(root) / "config.json"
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

    ref_ready, ref_reason = _ref_check(root)

    # Headless cold-start candidate: a Comfy Desktop install carries its own
    # python next to ComfyUI/main.py (standalone-env). Spawning that pair
    # with --listen/--port is the recorded-launch recipe minus the GUI, and
    # unlike launching Comfy Desktop.exe it reliably brings :8188 up in a
    # non-interactive session (the pipeline learned that the hard way).
    comfy_headless = None
    if installs.is_dir():
        cands = []
        for inst in sorted(installs.glob("*/ComfyUI")):
            py = inst.parent / "standalone-env" / "python.exe"
            if (inst / "main.py").is_file() and py.is_file():
                cands.append({"python": str(py),
                              "main_py": str(inst / "main.py"),
                              "cwd": str(inst)})
        if cands:
            # Prefer the install the config already points at (its output
            # dir) over the alphabetically-first one -- with several
            # installs only one carries the user's models.
            comfy_headless = cands[0]
            wanted = set()
            for key in ("comfyui_output", "comfyui_output_fallback"):
                v = str(cfg.get(key) or "")
                if v:
                    wanted.add(str(Path(v).resolve()))
            for c in cands:
                # cwd is the install's ComfyUI dir itself.
                if str((Path(c["cwd"]) / "output").resolve()) in wanted:
                    comfy_headless = c
                    break
    if comfy_headless is None:
        # Portable layout (what the first-run downloader installs):
        # ~/ComfyUI/ComfyUI_windows_portable/{ComfyUI/main.py,
        # python_embeded/python.exe} -- same headless recipe, own python.
        for main_py in (home / "ComfyUI" / "ComfyUI_windows_portable"
                        / "ComfyUI" / "main.py",
                        home / "ComfyUI" / "ComfyUI" / "main.py"):
            py = main_py.parent.parent / "python_embeded" / "python.exe"
            if main_py.is_file() and py.is_file():
                comfy_headless = {"python": str(py),
                                  "main_py": str(main_py),
                                  "cwd": str(main_py.parent)}
                break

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
        "comfy_headless": comfy_headless,
        "tts_deps": {"torch": spec("torch"), "qwen_tts": spec("qwen_tts"),
                     "soundfile": spec("soundfile"), "cuda": torch_cuda()},
        "tts_ref_ready": ref_ready,
        "tts_ref_reason": ref_reason,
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
    scripts = pipeline_scripts_dir(root)
    if not scripts.is_dir():
        raise RuntimeError(
            f"pipeline scripts not found at {scripts} -- reinstall the full "
            "app (the pipeline ships inside it) or restore the hermes-skill folder")
    template = scripts / "config.template.json"
    dest = scripts / "config.json"
    example = scripts / "config.example.json"
    if template.is_file():
        base = json.loads(template.read_text(encoding="utf-8-sig"))
    elif dest.is_file():
        base = json.loads(dest.read_text(encoding="utf-8-sig"))
    elif example.is_file():
        base = json.loads(example.read_text(encoding="utf-8-sig"))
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
        tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n",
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


def _python_process_rows(name_filter="Name LIKE 'python%'"):
    """CIM rows (ProcessId/Name/CommandLine) matching a WQL name filter.
    [] on any failure -- callers must treat that as 'unknown', never as
    proof a process exists. (Canonical CIM fetch: supervisor delegates
    here instead of keeping a copy.)"""
    if os.name != "nt":
        return []
    ps = ("(Get-CimInstance Win32_Process -Filter \"%s\")"
          " | Select-Object ProcessId, Name, CommandLine"
          " | ConvertTo-Json -Compress") % name_filter
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive",
                            "-Command", ps],
                           capture_output=True, text=True, timeout=30)
        data = json.loads(r.stdout or "[]")
        if isinstance(data, dict):
            return [data]
        return data if isinstance(data, list) else []
    except Exception:
        return []


def comfy_process_exists(rows=None):
    """True if a python* process already runs ComfyUI (its command line
    carries ComfyUI + main.py -- watchdog.bat's match). A cold model scan
    (nothing listening on :8188 yet, past every cooldown) must stand
    down instead of double-spawning. `rows` injects CIM-shaped dicts for
    tests; None queries CIM for real. Any lookup failure reads False
    here, and callers spawn as before -- this guard only ever
    suppresses a spawn on positive evidence."""
    if rows is None:
        rows = _python_process_rows()
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        name = str(row.get("Name") or "").lower()
        cmd = str(row.get("CommandLine") or "")
        if name.startswith("python") \
                and re.search(r"comfyui", cmd, re.I) \
                and re.search(r"main\.py", cmd, re.I):
            return True
    return False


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


def start_services(root=None, want=None, cfg=None, spawn=None, health_fn=None,
                   home=None, comfy_exists_fn=None):
    # Health-probe-then-spawn is check-then-act: two concurrent starts
    # (double-click, two tabs) would both see "down" and launch twice.
    # The lock serializes the whole probe+spawn sequence in-process.
    with _start_lock:
        return _start_services_locked(root=root, want=want, cfg=cfg,
                                      spawn=spawn, health_fn=health_fn,
                                      home=home,
                                      comfy_exists_fn=comfy_exists_fn)


def _svc_ok(health, name):
    svc = health.get(name) if isinstance(health, dict) else None
    return bool(svc.get("ok")) if isinstance(svc, dict) else False


def _comfy_already(comfy_exists_fn):
    """Positive-evidence-only guard: True solely when the (injectable)
    exists-check returns True. Its failure reads False -> spawn as
    before, so a broken CIM query can never wedge startup."""
    fn = comfy_exists_fn or comfy_process_exists
    try:
        return bool(fn())
    except Exception:
        return False


def _start_services_locked(root=None, want=None, cfg=None, spawn=None,
                           health_fn=None, home=None, comfy_exists_fn=None):
    """Start the wanted down-services once. Healthy ones are skipped --
    never relaunch a serving model (the bind-race zombie lesson)."""
    root = Path(root) if root else ROOT
    # This root's config first (clients.engine_config is pinned to
    # clients.py's own tree: identical in the shipped layout, wrong for a
    # custom root); fall back to it only when this root has none.
    cfg = (_root_config(root) or clients.engine_config()) \
        if cfg is None else cfg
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

    scripts = pipeline_scripts_dir(root)
    if want.get("llama"):
        if _svc_ok(health, "llm"):
            result["skipped"].append({"service": "llama", "reason": "already serving"})
        elif Path(str(cfg.get("llm_exe") or "")).is_file() \
                and Path(str(cfg.get("llm_gguf") or "")).is_file() \
                and (scripts / "launch_llm.py").is_file():
            run("llama", [sys.executable, str(scripts / "launch_llm.py")], root)
        elif Path(str(cfg.get("llm_exe") or "")).is_file() \
                and Path(str(cfg.get("llm_gguf") or "")).is_file():
            result["errors"].append({"service": "llama", "error":
                f"llama launcher missing: {scripts / 'launch_llm.py'}"})
        else:
            result["errors"].append({"service": "llama", "error":
                "llama-server.exe or model GGUF not found -- use Connect models first"})
    if want.get("tts"):
        if _svc_ok(health, "tts"):
            result["skipped"].append({"service": "tts", "reason": "already serving"})
        else:
            d = detect(root, cfg, home=home)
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
                # die in lifespan on the missing reference -- say which
                # piece is missing instead of a generic refusal.
                result["errors"].append({"service": "tts", "error":
                    f"TTS reference not ready: {d.get('tts_ref_reason') or 'see Connect models'}"})
            else:
                run("tts", [sys.executable, str(server)], server.parent)
    if want.get("comfyui"):
        if _svc_ok(health, "comfyui"):
            result["skipped"].append({"service": "comfyui", "reason": "already serving"})
        elif _comfy_already(comfy_exists_fn):
            # Cold scan in flight (process up, port not listening yet):
            # spawning again would double-start ComfyUI. Stand down.
            result["skipped"].append({"service": "comfyui", "reason": "already starting"})
        elif (root / ".comfy_launch.json").is_file() \
                and (root / "comfy_launch.ps1").is_file():
            run("comfyui", ["powershell", "-NoProfile", "-NonInteractive",
                            "-ExecutionPolicy", "Bypass", "-File",
                            str(root / "comfy_launch.ps1")], root)
        elif (hl := detect(root, cfg, home=home).get("comfy_headless")) \
                and hl.get("python"):
            # No recorded recipe yet: the install's own bundled python +
            # main.py, headless. Reliable in a non-interactive session,
            # unlike launching the Comfy Desktop GUI exe.
            run("comfyui", [hl["python"], hl["main_py"],
                            "--listen", "127.0.0.1", "--port", "8188"], hl["cwd"])
        elif Path(str(cfg.get("comfy_exe") or "")).is_file():
            run("comfyui", [str(cfg["comfy_exe"])], root)
        else:
            result["errors"].append({"service": "comfyui", "error":
                "no recorded ComfyUI launch (.comfy_launch.json), no headless "
                "ComfyUI install found, and no Comfy Desktop exe -- install "
                "ComfyUI, launch it once, then retry"})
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


# ---------------------------------------------------------------------------
# First-run downloader (plan #17): pinned upstream sources, resumable,
# checksum-or-refuse. Models are downloaded into the dirs detect() already
# probes; nothing is bundled into release assets. Guide-only entries are
# for files whose canonical source could not be pinned confidently.
# ---------------------------------------------------------------------------
import hashlib
import posixpath
import zipfile

import httpx

_DOWNLOADS = {}
_DL_LOCK = threading.Lock()

_SCRIPT_MODEL_SHA256 = ("16ac77307f74d9a49b812b93018772cbeebf9e8b160ad85763"
                        "fc1eb61c1451e7")


def _shared_models_root(home):
    shared = home / "AppData" / "Local" / "Comfy-Desktop" / "ComfyUI-Shared"
    if (shared / "models").is_dir():
        return shared / "models"
    return home / "ComfyUI" / "ComfyUI_windows_portable" / "ComfyUI" / "models"


def download_manifest(root=None, cfg=None, home=None):
    root = Path(root) if root else ROOT
    home = Path(home) if home else Path.home()
    cfg = _root_config(root) if cfg is None else cfg
    models_dir = home / "llama-server" / "models"
    smodels = _shared_models_root(home)

    def _base(key, fallback):
        return Path(str(cfg.get(key) or fallback)).name

    def _hf(repo, path, dest):
        return {"kind": "hf-file", "repo": repo, "path": path,
                "url": f"https://huggingface.co/{repo}/resolve/main/{path}",
                "dest": str(dest)}

    items = [
        {"id": "llama-bin", "label": "llama.cpp (CUDA build)",
         "kind": "github-zip", "repo": "ggml-org/llama.cpp",
         "asset_contains": "win-cuda", "suffix": ".zip",
         "dest_dir": str(home / "llama-server" / "llama-cpp"),
         "present": (home / "llama-server" / "llama-cpp"
                     / "llama-server.exe").is_file()},
        {"id": "script-model", "label": "Script LLM (Gemma 26B heretic IQ4_XS, ~13 GB)",
         **_hf("mradermacher/gemma-4-26B-A4B-it-uncensored-heretic-i1-GGUF",
               "gemma-4-26B-A4B-it-uncensored-heretic.i1-IQ4_XS.gguf",
               models_dir / _base("llm_gguf",
                                  "gemma-4-26B-A4B-it-ultra-uncensored-heretic.i1-IQ4_XS.gguf")),
         "sha256": _SCRIPT_MODEL_SHA256},
        {"id": "vlm-model", "label": "Vision model Qwen3-VL 8B Q4_K_M (optional, ~4.7 GB)",
         **_hf("Qwen/Qwen3-VL-8B-Instruct-GGUF",
               "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
               models_dir / _base("llm_vlm_gguf", "Qwen3VL-8B-Instruct-Q4_K_M.gguf"))},
        {"id": "vlm-mmproj", "label": "Vision projector mmproj F16 (~1.1 GB)",
         **_hf("Qwen/Qwen3-VL-8B-Instruct-GGUF",
               "mmproj-Qwen3VL-8B-Instruct-F16.gguf",
               models_dir / _base("llm_vlm_mmproj", "mmproj-Qwen3VL-8B-Instruct-F16.gguf"))},
        {"id": "comfyui", "label": "ComfyUI portable (NVIDIA, ~1.9 GB)",
         "kind": "github-archive", "repo": "comfyanonymous/ComfyUI",
         "asset_contains": "ComfyUI_windows_portable_nvidia", "suffix": ".7z",
         "dest_dir": str(home / "ComfyUI"),
         "present": (home / "ComfyUI" / "ComfyUI_windows_portable"
                     / "ComfyUI" / "main.py").is_file()},
        {"id": "qwen-image", "label": "Qwen-Image-2.1 stills model Q6_K (~5.8 GB)",
         **_hf("unsloth/Qwen-Image-2.1-GGUF", "qwen-image-2.1-Q6_K.gguf",
               smodels / "diffusion_models" / _base("checkpoint", "qwen_image_2.1_Q6_K.gguf"))},
        {"id": "h3-model", "label": "MiniMax H3 Ref2VA int8 motion model (~19.5 GB)",
         **_hf("Comfy-Org/MiniMax-H3",
               "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
               smodels / "diffusion_models" / _base("h3_final_checkpoint", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"))},
        {"id": "h3-text-encoder", "label": "H3 text encoder (nvfp4)",
         **_hf("Comfy-Org/MiniMax-H3",
               "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
               smodels / "text_encoders" / _base("h3_text_encoder", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"))},
        {"id": "h3-video-vae", "label": "H3 video VAE (int8)",
         **_hf("Comfy-Org/MiniMax-H3",
               "vae/minimax_h3_video_vae_int8_convrot.safetensors",
               smodels / "vae" / _base("h3_vae", "minimax_h3_video_vae_int8_convrot.safetensors"))},
        {"id": "h3-audio-vae", "label": "H3 audio VAE",
         **_hf("Comfy-Org/MiniMax-H3",
               "vae/minimax_h3_audio_vae_fp32.safetensors",
               smodels / "vae" / _base("h3_audio_vae", "minimax_h3_audio_vae_fp32.safetensors"))},
        {"id": "h3-turbo-lora", "label": "H3 turbo LoRA (4-step)",
         **_hf("Comfy-Org/MiniMax-H3",
               "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
               smodels / "loras" / _base("h3_turbo_lora", "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"))},
        {"id": "qwen-vae", "label": "Qwen-Image VAE (manual)",
         "kind": "guide", "filename": _base("qwen_vae", "qwen_image_2.1_vae_bf16.safetensors"),
         "dest": str(smodels / "vae" / _base("qwen_vae", "qwen_image_2.1_vae_bf16.safetensors")),
         "url": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors",
         "note": "Direct file from Comfy-Org/Qwen-Image-2.1; the name already matches the config name."},
        {"id": "qwen-text-encoder", "label": "Qwen-Image text encoder (manual)",
         "kind": "guide", "filename": _base("qwen_text_encoder", "qwen3vl_8b_int8_convrot.safetensors"),
         "dest": str(smodels / "text_encoders" / _base("qwen_text_encoder", "qwen3vl_8b_int8_convrot.safetensors")),
         "url": "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/text_encoders/qwen3vl_8b_int8_convrot.safetensors",
         "note": "Direct file from Comfy-Org/Qwen-Image-2.1; the name already matches the config name."},
    ]
    for it in items:
        if "present" not in it:
            dest = it.get("dest")
            try:
                it["present"] = bool(dest) and Path(dest).is_file() \
                    and Path(dest).stat().st_size > 0
            except OSError:  # deleted between is_file and stat
                it["present"] = False
    return items


def _hf_sha256(repo, path):
    """Best-effort sha256 (LFS oid) for an HF file; None on any failure."""
    try:
        r = httpx.get(f"https://huggingface.co/api/models/{repo}/tree/main"
                      "?recursive=true", timeout=30)
        for e in r.json():
            if e.get("path") == path and isinstance(e.get("lfs"), dict):
                return e["lfs"].get("oid")
    except Exception:
        pass
    return None


def _github_latest_asset(repo, contains, suffix):
    r = httpx.get(f"https://api.github.com/repos/{repo}/releases/latest",
                  headers={"Accept": "application/vnd.github+json"}, timeout=30)
    r.raise_for_status()
    out = []
    for a in r.json().get("assets", []):
        name = a.get("name") or ""
        if contains in name and name.lower().endswith(suffix):
            digest = str(a.get("digest") or "")
            sha = digest.split(":", 1)[-1] if digest.startswith("sha256:") else None
            out.append({"url": a.get("browser_download_url"), "name": name,
                        "sha256": sha})
    # A contains-match can span architectures (llama.cpp ships both
    # win-cuda-x64 and win-cuda-arm64 zips whose contents overwrite each
    # other on extraction). When x64 assets match, they are the only ones
    # this Windows target can run -- drop the rest instead of extracting
    # whichever happened to sort last.
    x64 = [a for a in out if "x64" in a["name"].lower()]
    return x64 or out


def _resolve_files(item):
    """[(url, dest_path, sha256|None)] for a manifest item."""
    kind = item["kind"]
    if kind == "hf-file":
        return [(item["url"], Path(item["dest"]),
                 item.get("sha256") or _hf_sha256(item["repo"], item["path"]))]
    if kind == "github-zip":
        dest_dir = Path(item["dest_dir"])
        return [(a["url"], dest_dir / a["name"], a.get("sha256"))
                for a in _github_latest_asset(item["repo"],
                                              item["asset_contains"],
                                              item["suffix"])]
    if kind == "github-archive":
        dest_dir = Path(item["dest_dir"])
        return [(a["url"], dest_dir / a["name"], a.get("sha256"))
                for a in _github_latest_asset(item["repo"],
                                              item["asset_contains"],
                                              item["suffix"])]
    return []


def _default_stream(url, headers):
    resp = httpx.stream("GET", url, headers=headers, follow_redirects=True,
                        timeout=httpx.Timeout(connect=10, read=300))
    return resp


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_archive_listing(text):
    """Reject zip-slip members in a tar listing before `tar -xf`:
    absolute paths, drive letters, and `..` segments in member names,
    plus absolute/`..`-escaping link targets (`name -> target` lines,
    checked relative to the member's own directory)."""
    for line in (text or "").splitlines():
        entry = line.strip()
        if not entry:
            continue
        name, _, target = entry.partition(" -> ")
        n = name.replace("\\", "/")
        if n.startswith("/") or re.match(r"[A-Za-z]:/", n) \
                or ".." in n.split("/"):
            raise ValueError(f"unsafe archive entry: {entry!r}")
        t = target.strip().replace("\\", "/")
        if t:
            if t.startswith("/") or re.match(r"[A-Za-z]:/", t):
                raise ValueError(f"unsafe archive link target: {entry!r}")
            joined = posixpath.normpath(
                posixpath.join(posixpath.dirname(n), t))
            if joined == ".." or joined.startswith("../"):
                raise ValueError(f"unsafe archive link target: {entry!r}")


def _extract_zip_safe(zip_path, dest_dir):
    """Extract a downloaded zip, refusing any member that would land
    outside dest_dir (zipfile already sanitizes names; this makes the
    guarantee ours and covers absolute/drive-letter members)."""
    dest_root = Path(dest_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            target = (dest_root / m.filename).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise ValueError(f"unsafe zip member: {m.filename!r}")
        z.extractall(dest_root)


def _download_worker(item, files, stream_factory, state):
    def _set(**kw):
        with _DL_LOCK:
            state.update(kw)

    try:
        total_all = 0
        for url, dest, sha in files:
            dest = Path(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            have = part.stat().st_size if part.is_file() else 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            _set(downloaded=have)
            resp_cm = stream_factory(url, headers)
            with resp_cm as resp:
                if hasattr(resp, "raise_for_status"):
                    resp.raise_for_status()  # never install an HTTP error body
                if have and resp.status_code != 206:
                    have = 0  # server ignored Range: restart clean
                elif have and resp.status_code == 206:
                    # A 206 at the wrong offset would splice two partial
                    # downloads. Restart clean unless the server proves
                    # it started exactly at our offset; a missing or
                    # mismatched Content-Range cannot prove that.
                    m = re.match(r"bytes (\d+)-",
                                 resp.headers.get("content-range", ""))
                    if not m or int(m.group(1)) != have:
                        have = 0
                total = resp.headers.get("content-length")
                total_all = (int(total) + have) if total and str(total).isdigit() else None
                _set(total=total_all)
                with open(part, "ab" if have else "wb") as f:
                    done = have
                    for chunk in resp.iter_bytes(1024 * 1024):
                        f.write(chunk)
                        done += len(chunk)
                        _set(downloaded=done)
            if sha:
                got = _sha256_file(part)
                if got.lower() != str(sha).lower():
                    part.unlink(missing_ok=True)
                    raise ValueError(
                        f"checksum mismatch for {dest.name} "
                        f"(got {got[:16]}…, want {str(sha)[:16]}…) -- deleted, retry")
            os.replace(part, dest)
        kind = item["kind"]
        if kind == "github-zip":
            dest_dir = Path(item["dest_dir"])
            dest_dir.mkdir(parents=True, exist_ok=True)
            for _url, dest, _sha in files:
                _extract_zip_safe(dest, dest_dir)
        elif kind == "github-archive":
            tar = shutil.which("tar")
            if not tar:
                raise RuntimeError("tar not found -- extract the .7z manually "
                                   f"into {item['dest_dir']}")
            for _url, dest, _sha in files:
                # Validate member names before extraction (zip-slip);
                # `tar -tf` lists names only, so link targets are not
                # shown here -- on Windows bsdtar cannot mint symlinks
                # without privilege, and member-name escapes are the
                # reachable vector for these archives.
                listing = subprocess.run([tar, "-tf", str(dest)],
                                         check=True, capture_output=True,
                                         text=True, timeout=600)
                _check_archive_listing(listing.stdout)
                subprocess.run([tar, "-xf", str(dest), "-C",
                                str(Path(item["dest_dir"]))],
                               check=True, capture_output=True, timeout=1800)
        _set(state="done", error=None)
    except Exception as e:
        _set(state="failed", error=str(e))


def start_download(item_id, root=None, home=None, cfg=None, _stream_factory=None):
    """Start (or report) a download job. Raises KeyError for unknown ids,
    ValueError for guide-only items, RuntimeError when already running."""
    items = {it["id"]: it for it in download_manifest(root=root, cfg=cfg, home=home)}
    if item_id not in items:
        raise KeyError(item_id)
    item = items[item_id]
    if item["kind"] == "guide":
        raise ValueError("guidance-only item -- download it manually from its page")
    with _DL_LOCK:
        cur = _DOWNLOADS.get(item_id)
        if cur and cur.get("state") == "running":
            raise RuntimeError(f"{item_id} is already downloading")
        state = {"item": item_id, "state": "running", "downloaded": 0,
                 "total": None, "error": None}
        _DOWNLOADS[item_id] = state
    try:
        files = _resolve_files(item)
    except Exception as e:
        # State was set to "running" under the lock above; without this
        # the item would be wedged as downloading forever (every retry
        # 409s) whenever upstream resolution failed (network, API).
        with _DL_LOCK:
            state.update(state="failed",
                         error=f"could not resolve download source: {e}")
        return state
    if not files:
        state.update(state="failed", error="no downloadable asset found upstream")
        return state
    factory = _stream_factory or _default_stream
    threading.Thread(target=_download_worker, args=(item, files, factory, state),
                     daemon=True, name=f"dl-{item_id}").start()
    return state


def download_statuses():
    with _DL_LOCK:
        return [dict(s) for s in _DOWNLOADS.values()]
