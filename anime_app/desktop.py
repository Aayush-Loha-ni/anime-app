"""Desktop launcher: run the existing FastAPI server in-process and show it
in a native pywebview window (system WebView2/WKWebView/WebKitGTK).

    python desktop.py           # native window
    python desktop.py --smoke   # start/probe, shut down (CI-safe)

Port: $ANIME_APP_PORT or 8010; falls back to a free port if busy. If a healthy
instance already answers on the preferred port, the window attaches to it
instead of starting a second server (which the JobStore singleton refuses).
Browser launcher (run_app.bat) is unchanged and remains the fallback.
"""
import argparse
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

HEALTH_TIMEOUT_SEC = 60


def pick_port(preferred: int) -> int:
    for port in (preferred, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except (OSError, OverflowError):
                continue
            return s.getsockname()[1]
    raise RuntimeError("no free TCP port on 127.0.0.1")


def probe_healthy(port: int, timeout: float) -> bool:
    """True only if a healthy *Anime Creator* server answers on this port
    (any HTTP 200 could be some other local service)."""
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/health", timeout=timeout) as r:
            if r.status != 200:
                return False
            data = json.loads(r.read().decode("utf-8", "replace"))
        return isinstance(data, dict) and "llm" in data and "comfyui" in data
    except Exception:
        return False


def wait_healthy(port: int, thread: threading.Thread) -> bool:
    deadline = time.monotonic() + HEALTH_TIMEOUT_SEC
    while time.monotonic() < deadline:
        if not thread.is_alive():
            return False
        if probe_healthy(port, timeout=10):
            return True
        time.sleep(0.25)
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Anime Creator desktop app")
    ap.add_argument("--smoke", action="store_true",
                    help="start/probe server, shut down; no window")
    args = ap.parse_args(argv)

    try:
        preferred = int(os.environ.get("ANIME_APP_PORT", "8010"))
    except ValueError:
        print("error: ANIME_APP_PORT must be an integer", file=sys.stderr)
        return 2
    if not 0 <= preferred <= 65535:
        print(f"error: ANIME_APP_PORT {preferred} out of range (0-65535)",
              file=sys.stderr)
        return 2

    webview = None
    if not args.smoke:
        try:
            import webview as _webview
            webview = _webview
        except ImportError as e:
            hint = ("Or use the browser launcher instead: run_app.bat"
                    if sys.platform == "win32" else
                    "Or use the browser launcher script for your OS.")
            print(f"error: pywebview is not installed ({e}).\n"
                  "Install it with: python -m pip install pywebview\n"
                  + hint, file=sys.stderr)
            return 1

    def open_window(url: str) -> int:
        try:
            window = webview.create_window("Anime Creator", url,
                                           width=1320, height=860, min_size=(900, 600))
            # Open maximized like the browser window would, so layout
            # breakpoints and scroll behavior match the webpage exactly.
            try:
                window.maximize()
            except Exception:
                pass
            webview.start()
        except Exception as e:
            print(f"error: could not open desktop window ({e!r}).\n"
                  "Falling back is easy: close this and use the browser "
                  "launcher instead.", file=sys.stderr)
            return 1
        return 0

    # Attach to an already-running instance on the preferred port instead of
    # failing on the JobStore singleton (health probes can take ~5s).
    if probe_healthy(preferred, timeout=12):
        if args.smoke:
            print("SMOKE OK (attached to running instance)")
            return 0
        return open_window(f"http://127.0.0.1:{preferred}/")

    try:
        import uvicorn
        from server import app
    except ImportError as e:
        hint = ("Run install.bat first, or use the browser launcher."
                if sys.platform == "win32" else
                "Install the app dependencies (see installer/requirements.txt), "
                "or use the browser launcher script.")
        print(f"error: server dependencies are missing ({e}).\n"
              + hint, file=sys.stderr)
        return 1

    try:
        port = pick_port(preferred)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    server = uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="warning", access_log=False))
    errors: list = []

    def run() -> None:
        try:
            server.run()
        except Exception as e:  # surfaced via wait_healthy/thread death
            errors.append(e)

    thread = threading.Thread(target=run, daemon=True, name="anime-server")
    thread.start()
    try:
        if not wait_healthy(port, thread):
            # Our thread may have died instantly (e.g. the JobStore singleton
            # refused a second instance because another instance is still
            # starting on the preferred port; uvicorn swallows the lifespan
            # exception, so `errors` stays empty). Brief re-probe: attach if
            # that instance comes up healthy.
            attached_late = False
            for _ in range(3):
                time.sleep(1)
                if probe_healthy(preferred, timeout=12):
                    attached_late = True
                    break
            if attached_late:
                if args.smoke:
                    print("SMOKE OK (attached to running instance)")
                    return 0
                return open_window(f"http://127.0.0.1:{preferred}/")
            if errors:
                detail = f"server thread died: {errors[0]!r}"
            elif not thread.is_alive():
                detail = "server thread exited during startup (see log above)"
            else:
                detail = f"health check timed out after {HEALTH_TIMEOUT_SEC}s"
            print(f"error: server did not become healthy on "
                  f"http://127.0.0.1:{port}/api/health ({detail}) "
                  "(another Anime Creator instance may already be running)",
                  file=sys.stderr)
            return 1
        if args.smoke:
            print("SMOKE OK")
            return 0
        return open_window(f"http://127.0.0.1:{port}/")
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        if thread.is_alive():
            print("warning: server did not shut down within 10s; exiting anyway",
                  file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
