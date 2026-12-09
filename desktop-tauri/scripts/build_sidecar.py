"""Build the EMBEDDED-CPython sidecar for the Tauri shell (no PyInstaller).

Downloads a PINNED python-build-standalone (astral-sh/python-build-standalone)
CPython 3.12.16, install_only variant for x86_64-pc-windows-msvc, extracts it
to desktop-tauri/dist-sidecar/python/ (relocatable: python.exe + Lib/ + DLLs),
pip-installs the app deps into that interpreter, copies anime_app/ sources to
dist-sidecar/anime_app/, and copies the interpreter exe to
src-tauri/binaries/anime-server-<triple>.exe (+ plain anime-server.exe) so
Tauri's bundle.externalBin stays satisfied.

Why embedded instead of PyInstaller-frozen: episode_producer imports
cv2/requests/safetensors lazily at function level (not bundled by the old
frozen build -> real renders failed), and the server spawns
pipeline_server.py / episode_producer.py / launch_llm.py BY PATH via
sys.executable (slowapi/nicegui missing from the frozen graph). A real
interpreter + real files on disk fixes both: sys.executable spawns work,
function-level imports resolve from site-packages, and jobs.db/static/kits
paths derive from the on-disk anime_app/ tree.

Layout produced (all under desktop-tauri/):
  dist-sidecar/python/        extracted interpreter (PYTHONHOME for the shell)
  dist-sidecar/anime_app/     app sources (cwd + PYTHONPATH for the server)
  dist-sidecar/cache/         downloaded tarball + get-pip.py (reused on rerun)
  src-tauri/binaries/anime-server-x86_64-pc-windows-msvc.exe  (python.exe copy)
  src-tauri/binaries/anime-server.exe                          (plain-name copy)
  src-tauri/binaries/python312.dll, vcruntime140*.dll          (loader deps for
                              the exe copies, which sit outside python/)

The shell (src-tauri/src/lib.rs) spawns the interpreter with:
  -m uvicorn server:app --host 127.0.0.1 --port $ANIME_APP_PORT
env: PYTHONHOME=<parent-of-anime_app>/python, PYTHONPATH=<anime_app dir>,
cwd=<anime_app dir>. Verification below uses exactly that against port 18099.

Pinned release (verified via the GitHub API, releases/tags/20261201):
  tag:    20261201
  asset:  cpython-3.12.16+20261201-x86_64-pc-windows-msvc-install_only.tar.gz
  url:    https://github.com/astral-sh/python-build-standalone/releases/download/20261201/cpython-3.12.16%2B20261201-x86_64-pc-windows-msvc-install_only.tar.gz
The .tar.gz install_only variant is used (not .tar.zst `full`) so extraction
is plain tarfile; the layout is the same relocatable install_only tree.

CI requirements: network access (GitHub release + PyPI), Python 3.12+ to run
this script, Windows x86_64 with bsdtar/tar on PATH (or any platform with
tarfile -- this script is Windows/x86_64-only by design today). No uv needed
unless pip bootstrap fails (optional fallback). Run order:
  python desktop-tauri/scripts/build_sidecar.py
  cargo build --manifest-path desktop-tauri/src-tauri/Cargo.toml   (or tauri build)
"""
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

PBS_TAG = "20261201"
PBS_ASSET = "cpython-3.12.16+20261201-x86_64-pc-windows-msvc-install_only.tar.gz"
PBS_URL = ("https://github.com/astral-sh/python-build-standalone/releases/download/"
           f"{PBS_TAG}/cpython-3.12.16%2B{PBS_TAG}-x86_64-pc-windows-msvc-install_only.tar.gz")
# Official release digest (GitHub API asset digest for PBS_ASSET, tag
# 20261201): the cached/downloaded tarball must match before extraction.
PBS_SHA256 = "67d952ecde2c1e0b8d1ccc2912944e44399a7b6d67e5d23184d63c8ae6e8f4fa"
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"

# Extras on top of installer/requirements.txt (that file is NOT edited here):
# all four are also declared in requirements.txt now (cv2/safetensors were
# found missing there in the 2026-12 dep audit); repeated here so the
# producer/pipeline deps stay explicit even if the txt is trimmed.
# nicegui (pipeline_server studio UI) is already pinned in requirements.txt.
EXTRA_DEPS = ["opencv-python-headless", "safetensors", "requests", "slowapi"]

VERIFY_PORT = 18099


def run(cmd, *, cwd=None, env=None, timeout=None, check=True):
    print("running:", " ".join(str(c) for c in cmd), flush=True)
    rc = subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout).returncode
    if check and rc != 0:
        raise SystemExit(f"command failed ({rc}): {cmd}")
    return rc


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"reusing cached download: {dest} ({dest.stat().st_size} bytes)")
        return
    print(f"downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, str(dest))
    print(f"downloaded: {dest} ({dest.stat().st_size} bytes)")


def extract_python(archive, py_dir, dist):
    # Marker records WHICH tarball the extracted tree came from: without
    # it, bumping PBS_TAG re-downloads + hash-verifies the new archive
    # but this early return keeps shipping the previous interpreter.
    marker = py_dir / ".pbs_sha256"
    if (py_dir / "python.exe").is_file() \
            and marker.is_file() \
            and marker.read_text(encoding="utf-8").strip() == PBS_SHA256:
        print(f"interpreter already extracted: {py_dir}")
        return
    staging = dist / "_extract"
    shutil.rmtree(staging, ignore_errors=True)
    shutil.rmtree(py_dir, ignore_errors=True)
    staging.mkdir(parents=True)
    print(f"extracting {archive} -> {staging}")
    with tarfile.open(archive, "r:gz") as tf:
        try:
            tf.extractall(staging, filter="data")  # trusted pinned PBS archive
        except TypeError:  # host python < 3.12 lacks extraction filters
            tf.extractall(staging)
    if (staging / "python" / "python.exe").is_file():
        shutil.move(str(staging / "python"), str(py_dir))
    elif (staging / "python.exe").is_file():
        shutil.move(str(staging), str(py_dir))
        staging = None
    else:
        raise SystemExit(f"python.exe not found under {staging} after extract")
    if staging is not None:
        shutil.rmtree(staging, ignore_errors=True)
    if not (py_dir / "python.exe").is_file() or not (py_dir / "Lib").is_dir():
        raise SystemExit(f"extracted layout wrong: {py_dir} lacks python.exe/Lib")
    marker.write_text(PBS_SHA256 + "\n", encoding="utf-8")


def install_deps(python_exe, py_dir, requirements):
    pip_ok = subprocess.run([str(python_exe), "-m", "pip", "--version"],
                            capture_output=True).returncode == 0
    if not pip_ok:
        print("pip missing in embedded interpreter; trying ensurepip")
        run([str(python_exe), "-m", "ensurepip", "--upgrade"], check=False)
        pip_ok = subprocess.run([str(python_exe), "-m", "pip", "--version"],
                                capture_output=True).returncode == 0
    if not pip_ok:
        print("ensurepip unavailable; bootstrapping with get-pip.py")
        get_pip = py_dir.parent / "cache" / "get-pip.py"
        download(GET_PIP_URL, get_pip)
        run([str(python_exe), str(get_pip)])
        pip_ok = subprocess.run([str(python_exe), "-m", "pip", "--version"],
                                capture_output=True).returncode == 0
    if pip_ok:
        rc = run([str(python_exe), "-m", "pip", "install", "--upgrade",
                  "--no-warn-script-location", "-r", str(requirements),
                  *EXTRA_DEPS], check=False)
        if rc == 0:
            return
        print(f"pip install failed ({rc}); falling back to uv if present")
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("pip failed/unavailable and uv not on PATH")
    run([uv, "pip", "install", "--python", str(python_exe),
         "--target", str(py_dir / "Lib" / "site-packages"),
         "-r", str(requirements), *EXTRA_DEPS])


def copy_sources(app_src, app_dst):
    if app_dst.exists():
        shutil.rmtree(app_dst)

    def ignore(dirpath, names):
        rel = Path(dirpath).relative_to(app_src) if Path(dirpath) != app_src else Path(".")
        out = []
        for n in names:
            p = rel / n
            if n in ("__pycache__", ".pytest_cache", "logs", "kits"):
                out.append(n)
            elif n == "desktop_server.py" and rel == Path("."):
                out.append(n)  # superseded PyInstaller entry; real python runs server:app
            elif n.startswith("jobs.db"):
                out.append(n)
            elif n.startswith("test_") and n.endswith(".py"):
                out.append(n)
            elif n.endswith(".pyc"):
                out.append(n)
            elif n.endswith(".bak-animeapp") or n in (
                    ".env", "app.config", "local.config", "dev.config",
                    "local.yaml", "dev.yaml"):
                out.append(n)  # per-machine config/secrets class; never ship
            elif str(p).replace("\\", "/") == "hermes-skill/scripts/config.json":
                out.append(n)  # local secrets/config; template is generated below
        return out

    shutil.copytree(app_src, app_dst, ignore=ignore)
    print(f"copied sources: {app_src} -> {app_dst}")


def dir_size(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
            except OSError:
                pass
    return total


def verify(python_exe, py_dir, app_dst):
    env = dict(os.environ)
    env["PYTHONHOME"] = str(py_dir)
    env["PYTHONPATH"] = str(app_dst)
    env["ANIME_APP_SUPERVISOR"] = "0"
    scripts = app_dst / "hermes-skill" / "scripts"

    run([str(python_exe), "-c",
         "import cv2, slowapi, nicegui, safetensors, requests, yt_dlp, curl_cffi; "
         "print('imports ok: cv2', cv2.__version__, '| safetensors', safetensors.__version__, "
         "'| requests', requests.__version__, '| slowapi ok | nicegui ok')"],
        cwd=str(app_dst), env=env, timeout=120)

    # Clone spawns yt-dlp as a module (the Scripts launcher is deleted
    # below), so verify the -m entry point itself, not just the import.
    run([str(python_exe), "-m", "yt_dlp", "--version"],
        cwd=str(app_dst), env=env, timeout=120)

    run([str(python_exe), "-c",
         "import sys; sys.path.insert(0, r'%s'); import episode_producer; "
         "_want = {'cinematic','retro-cel','painterly','gothic','noir','soft','chibi','pixar3d','stickman','flat-vector','claymation','pixel'}; "
         "assert _want <= set(episode_producer.ANIMATION_STYLES), sorted(episode_producer.ANIMATION_STYLES); "
         "print('episode_producer ok: all 12 styles in ANIMATION_STYLES', sorted(episode_producer.ANIMATION_STYLES))"
         % scripts],
        cwd=str(app_dst), env=env, timeout=120)

    # pipeline_server starts its supervisor loop only on the FastAPI startup
    # event (verified in source), so a plain import is side-effect-light.
    penv = dict(env)
    penv["PYTHONPATH"] = str(scripts) + os.pathsep + str(app_dst)
    rc = subprocess.run([str(python_exe), "-c",
                         "import pipeline_server; print('pipeline_server import ok:', pipeline_server.app.title)"],
                        cwd=str(scripts), env=penv, timeout=90).returncode
    if rc != 0:
        print("pipeline_server import failed; falling back to py_compile + nicegui_dashboard import")
        run([str(python_exe), "-m", "py_compile", str(scripts / "pipeline_server.py")],
            cwd=str(scripts), env=penv, timeout=60)
        run([str(python_exe), "-c",
             "import nicegui_dashboard; print('nicegui_dashboard import ok')"],
            cwd=str(scripts), env=penv, timeout=60)

    print(f"starting verify server on port {VERIFY_PORT} (cwd={app_dst})")
    log_path = py_dir.parent / "cache" / "verify-server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        [str(python_exe), "-m", "uvicorn", "server:app", "--host", "127.0.0.1",
         "--port", str(VERIFY_PORT)],
        cwd=str(app_dst), env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + 90
        body = None
        while time.time() < deadline:
            if proc.poll() is not None:
                log.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                raise SystemExit(f"verify server exited early rc={proc.returncode}:\n{tail}")
            try:
                # /api/health probes llm/comfyui/tts/... sequentially and can
                # take several seconds cold; a 2s timeout never lands (and
                # abandoned probes starve the threadpool). Use 15s.
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{VERIFY_PORT}/api/health", timeout=15) as r:
                    body = r.read().decode("utf-8", "replace")
                    if r.status == 200 and "llm" in body and "comfyui" in body:
                        break
                    body = None
            except Exception:
                time.sleep(0.5)
        if body is None:
            raise SystemExit(f"/api/health never returned 200 with llm+comfyui on port {VERIFY_PORT}")
        print(f"health ok (port {VERIFY_PORT}): {body}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        log.close()
        print(f"verify server stopped rc={proc.returncode}")


def main():
    if sys.platform != "win32" or platform.machine().upper() not in ("AMD64", "X86_64"):
        print("error: this build targets Windows x86_64 (the Tauri host triple)", file=sys.stderr)
        return 2
    repo = Path(__file__).resolve().parents[2]
    tauri_dir = repo / "desktop-tauri"
    dist = tauri_dir / "dist-sidecar"
    py_dir = dist / "python"
    app_dst = dist / "anime_app"
    binaries = tauri_dir / "src-tauri" / "binaries"
    requirements = repo / "installer" / "requirements.txt"
    if not requirements.is_file():
        print(f"error: requirements not found: {requirements}", file=sys.stderr)
        return 1

    dist.mkdir(parents=True, exist_ok=True)
    archive = dist / "cache" / PBS_ASSET
    download(PBS_URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != PBS_SHA256:
        raise SystemExit(f"python-build-standalone tarball sha256 mismatch:\n"
                         f"  got  {digest}\n  want {PBS_SHA256}\n"
                         f"  file: {archive} (delete it to re-download)")
    extract_python(archive, py_dir, dist)
    python_exe = py_dir / "python.exe"

    install_deps(python_exe, py_dir, requirements)
    # pip's console-script launchers under Scripts/ embed THIS build
    # machine's interpreter path (shebangs and exe stubs): dead on the
    # target machine and a build-path leak in every shipped install.
    # Nothing in the app runs them (spawns are sys.executable + script
    # path or -m), so drop the launchers; site-packages stays intact.
    scripts_dir = py_dir / "Scripts"
    if scripts_dir.is_dir():
        for launcher in scripts_dir.iterdir():
            if launcher.is_file():
                launcher.unlink()
    copy_sources(repo / "anime_app", app_dst)
    # A husk anime_app/hermes-skill/ in the source tree (leftover staged
    # copy) must not survive: staging writes fresh files, never deletes.
    husk = app_dst / "hermes-skill"
    if husk.exists():
        shutil.rmtree(husk)
    # anime_app/ carries no checked-in pipeline copy; stage it from the
    # root hermes-skill/scripts tree (same transforms as the installer).
    run([sys.executable, str(repo / "hermes-skill" / "stage_pipeline.py"),
         str(app_dst / "hermes-skill" / "scripts")])
    # Tokenize the staged pipeline/config.yaml exactly like the installer
    # (HomeToken): the root copy carries this machine's ComfyUI paths.
    yaml_path = app_dst / "hermes-skill" / "scripts" / "pipeline" / "config.yaml"
    if yaml_path.is_file():
        import re as _re
        _home = os.environ.get("USERPROFILE") or str(Path.home())
        _txt = yaml_path.read_text(encoding="utf-8")
        if _home:
            _txt = _txt.replace(_home + "\\", "__HOME__\\")
            _txt = _txt.replace(_home.replace("\\", "/") + "/", "__HOME__/")
        _txt = _re.sub(r"[A-Za-z]:\\Users\\[^\\]+\\", r"__HOME__\\", _txt, flags=_re.I)
        _txt = _re.sub(r"[A-Za-z]:/Users/[^/]+/", "__HOME__/", _txt, flags=_re.I)
        yaml_path.write_text(_txt, encoding="utf-8")
    # The wizard template is generated (never copied): same shared
    # generator the installer uses, so sidecar-only builds keep a
    # working Connect-models wizard instead of the {} fallback.
    root_cfg = repo / "hermes-skill" / "scripts" / "config.json"
    if not root_cfg.is_file():
        # Live config is machine-local/untracked; fall back to the seed.
        root_cfg = repo / "hermes-skill" / "scripts" / "config.example.json"
    if root_cfg.is_file():
        run([sys.executable, str(repo / "hermes-skill" / "stage_pipeline.py"),
             "--template", str(root_cfg),
             str(app_dst / "hermes-skill" / "scripts" / "config.template.json")])
    else:
        raise SystemExit("root config.json/config.example.json missing -- "
                         "cannot generate config.template.json for the sidecar")

    binaries.mkdir(parents=True, exist_ok=True)
    for name in ("anime-server-x86_64-pc-windows-msvc.exe", "anime-server.exe"):
        dest = binaries / name
        shutil.copy2(python_exe, dest)
        print(f"sidecar: {dest} ({dest.stat().st_size} bytes)")
    for dll in ("python312.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        src = py_dir / dll
        if src.is_file():
            shutil.copy2(src, binaries / dll)
            print(f"loader dll: {binaries / dll} ({(binaries / dll).stat().st_size} bytes)")

    verify(python_exe, py_dir, app_dst)

    # The verify server created runtime state in the staging tree; strip it
    # so the bundled anime_app/ ships clean (jobs.db is recreated on launch).
    for p in app_dst.glob("jobs.db*"):
        p.unlink(missing_ok=True)
    for p in (app_dst / "kits", app_dst / "logs"):
        shutil.rmtree(p, ignore_errors=True)
    for p in app_dst.rglob("__pycache__"):
        shutil.rmtree(p, ignore_errors=True)
    print("cleaned runtime state from staging anime_app/ (jobs.db*, kits/, logs/, __pycache__/)")

    print("\nfinal layout (desktop-tauri/):")
    for seg in ("dist-sidecar/python", "dist-sidecar/anime_app", "dist-sidecar/cache"):
        p = tauri_dir / seg
        if p.is_dir():
            print(f"  {seg}/  {dir_size(p) / 1e6:.1f} MB")
    for f in sorted(binaries.iterdir()):
        if f.is_file():
            print(f"  src-tauri/binaries/{f.name}  {f.stat().st_size / 1e6:.1f} MB")
    print("build_sidecar OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
