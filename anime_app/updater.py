"""GitHub-release update check + one-click install for installed copies.

Pure parsing (parse_release / expected_sha) stays testable without network;
the IO half fetches the latest release, streams AnimeApp-Setup.exe to a
temp dir, verifies it against the release's SHA256SUMS.txt, and hands off
to a detached PowerShell helper that waits for this app to exit, runs the
installer silently over the current install dir, and relaunches. The
running server exits itself shortly after the endpoint responds so the
installer can overwrite its files.

shortcut: update checks are unauthenticated (repo must be public), with an
optional ANIME_UPDATE_TOKEN env bearer for private-repo use; drop the token
path once the repo is public. shortcut: no download progress -- the install
request simply takes as long as the download does.
"""
import hashlib
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import httpx

REPO = "Aayush-Loha-ni/anime-creator"
SETUP_ASSET = "AnimeApp-Setup.exe"
SUMS_ASSET = "SHA256SUMS.txt"
API_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"

HERE = Path(__file__).resolve().parent
_detached = []  # retain Popen objects: discarding a running one warns on GC


class UpdateError(RuntimeError):
    """User-readable update failure (surfaced as HTTP 502 by the endpoint)."""


def auth_headers():
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("ANIME_UPDATE_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def asset_headers():
    """Asset downloads go through the API asset URL (works public + private);
    browser_download_url 404s for private repos once redirected."""
    headers = {"Accept": "application/octet-stream"}
    token = os.environ.get("ANIME_UPDATE_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def parse_release(data):
    """Shape a GitHub release JSON into the bits the UI/install need."""
    assets = {}
    for a in data.get("assets") or []:
        if isinstance(a, dict) and a.get("name"):
            assets[a["name"]] = a
    setup = assets.get(SETUP_ASSET)
    sums = assets.get(SUMS_ASSET)

    def _url(a):
        return a.get("url") or a.get("browser_download_url")

    return {
        "version": str(data.get("tag_name") or "").lstrip("v"),
        "release_url": data.get("html_url"),
        "setup": ({"name": SETUP_ASSET, "url": _url(setup),
                   "size": setup.get("size")}
                  if setup and _url(setup) else None),
        "sums_url": _url(sums) if sums else None,
    }


def expected_sha(sums_text, name):
    """SHA256SUMS.txt line for `name` ("<hex>  <file>"); None when absent."""
    for line in (sums_text or "").splitlines():
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(\S+)\s*$", line.strip())
        if m and m.group(2) == name:
            return m.group(1).lower()
    return None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def packaged_app_dir():
    """Install root when running from the packaged layout, else None.

    Dev trees have no AnimeCreator.exe + bundled python/ next to anime_app/;
    refusing there keeps a stray click from installing a release build over
    the working repo (dev updates via git pull instead).
    """
    root = HERE.parent
    if (root / "AnimeCreator.exe").is_file() \
            and (root / "python" / "python.exe").is_file():
        return root
    return None


def fetch_release_json():
    """Latest release JSON via the REST API; UpdateError on any failure."""
    try:
        with httpx.Client(timeout=httpx.Timeout(15, connect=5),
                          headers=auth_headers()) as cl:
            r = cl.get(API_LATEST)
    except httpx.HTTPError as e:
        raise UpdateError(f"GitHub unreachable: {e}") from e
    if r.status_code != 200:
        raise UpdateError("repository is private or offline -- update "
                          "checks work once it is public")
    try:
        return r.json()
    except ValueError as e:
        raise UpdateError("GitHub returned an unexpected response") from e


def download_verified(work_dir):
    """Download + hash-verify the latest Setup.exe into work_dir.

    Returns (setup_exe_path, release_info). Refuses to proceed without a
    SHA256SUMS.txt entry -- an unverified installer never runs.
    """
    info = parse_release(fetch_release_json())
    if not info["setup"]:
        raise UpdateError(f"latest release has no {SETUP_ASSET} asset")
    if not info["sums_url"]:
        raise UpdateError(f"latest release has no {SUMS_ASSET} -- "
                          "refusing an unverified install")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        with httpx.Client(timeout=httpx.Timeout(15, connect=5),
                          headers=asset_headers(),
                          follow_redirects=True) as cl:
            sums_resp = cl.get(info["sums_url"])
            sums_resp.raise_for_status()
            sums_text = sums_resp.text
    except httpx.HTTPError as e:
        raise UpdateError(f"could not fetch {SUMS_ASSET}: {e}") from e
    want = expected_sha(sums_text, SETUP_ASSET)
    if not want:
        raise UpdateError(f"{SUMS_ASSET} has no entry for {SETUP_ASSET} -- "
                          "refusing an unverified install")
    dest = work_dir / SETUP_ASSET
    part = dest.with_name(dest.name + ".part")
    try:
        with httpx.stream("GET", info["setup"]["url"],
                          headers=asset_headers(), follow_redirects=True,
                          timeout=httpx.Timeout(300, connect=10)) as resp:
            resp.raise_for_status()  # never install an HTTP error body
            with open(part, "wb") as f:
                for chunk in resp.iter_bytes(1024 * 1024):
                    f.write(chunk)
    except httpx.HTTPError as e:
        part.unlink(missing_ok=True)
        raise UpdateError(f"update download failed: {e}") from e
    got = sha256_file(part)
    if got.lower() != want:
        part.unlink(missing_ok=True)
        raise UpdateError(f"checksum mismatch (got {got[:16]}…, want "
                          f"{want[:16]}…) -- deleted, retry the update")
    os.replace(part, dest)
    return dest, info


def helper_script(setup_exe, install_dir):
    """PowerShell: wait for the app to release its files, install, relaunch."""
    setup_exe = str(setup_exe).replace("'", "''")
    install_dir = str(install_dir).replace("'", "''")
    return (
        "$ErrorActionPreference = 'SilentlyContinue'\n"
        "Start-Sleep -Seconds 2\n"
        "for ($i = 0; $i -lt 30; $i++) {\n"
        "  if (-not (Get-Process AnimeCreator -ErrorAction SilentlyContinue)) { break }\n"
        "  Start-Sleep -Seconds 1\n"
        "}\n"
        "taskkill /IM AnimeCreator.exe /T /F 2>$null | Out-Null\n"
        f"& '{setup_exe}' /VERYSILENT /SUPPRESSMSGBOXES /NORESTART "
        f"/DIR='{install_dir}'\n"
        f"Start-Process '{install_dir}\\AnimeCreator.exe'\n"
    )


def spawn_helper(script_path):
    """Detached helper: survives this process exiting."""
    if os.name != "nt":
        raise UpdateError("one-click update install is Windows-only")
    popen = subprocess.Popen(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
         "-WindowStyle", "Hidden", "-File", str(script_path)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, close_fds=True,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        | getattr(subprocess, "DETACHED_PROCESS", 0))
    _detached.append(popen)
    return popen


def schedule_exit(delay=2.0):
    """Exit shortly after the install response so files are unlocked."""
    def _exit():
        time.sleep(delay)
        os._exit(0)
    threading.Thread(target=_exit, daemon=True).start()


def install_latest():
    """Full flow: verify packaged layout, download, spawn helper, exit.

    Returns the parsed release info. Raises UpdateError (user-readable).
    """
    app_dir = packaged_app_dir()
    if app_dir is None:
        raise UpdateError("update install is only available in the installed "
                          "app -- dev builds update via git pull")
    work_dir = Path(tempfile.gettempdir()) / "anime-app-update"
    setup_exe, info = download_verified(work_dir)
    script = work_dir / "update-helper.ps1"
    script.write_text(helper_script(setup_exe, app_dir), encoding="utf-8")
    spawn_helper(script)
    schedule_exit()
    return info
