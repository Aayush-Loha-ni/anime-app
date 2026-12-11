"""Thin stdlib-only CLI over the anime_app REST API.

Run from this folder:  python -m cli health
                      python cli.py --json novels
No third-party deps: works in the app venv or bare system python.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_BASE_URL = "http://127.0.0.1:8010"
PLATFORMS = ("youtube", "landscape", "tiktok", "vertical", "reels", "shorts")
TERMINAL_STATUSES = {"completed", "failed", "cancelled", "interrupted", "error"}
CONNECTION_HINT = "is the app running? start it with run_app.bat / uvicorn"


class _ConnFailed(Exception):
    pass


class _ApiFailed(Exception):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status
        self.detail = detail


# -- transport --------------------------------------------------------------
def _urllib_transport(base_url, method, path, body=None, params=None, timeout=30):
    url = base_url.rstrip("/") + "/" + path.lstrip("/")
    if params:
        query = urllib.parse.urlencode(
            {k: v for k, v in params.items() if v is not None})
        if query:
            url += "?" + query
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as e:  # 4xx/5xx carries the server's body
        return e.code, dict(e.headers.items()) if e.headers else {}, e.read()


def make_urllib_transport(base_url):
    """transport(method, path, body=None, params=None) -> (status, headers, bytes)"""
    def _transport(method, path, body=None, params=None):
        # Board builds run server-side for minutes; everything else
        # should fail fast instead of hanging on a wedged server.
        timeout = 960 if "/board" in path else 30
        return _urllib_transport(base_url, method, path, body=body,
                                 params=params, timeout=timeout)
    return _transport


def _write_atomic(dest, raw):
    """Write via a sibling temp + replace: a failed/interrupted write
    never truncates a previously downloaded good file."""
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(dest)


def _detail_text(raw):
    text = (raw or b"").decode("utf-8", errors="replace").strip()
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return text
    if isinstance(obj, dict) and "detail" in obj:
        detail = obj["detail"]
        return detail if isinstance(detail, str) else json.dumps(detail)
    return text


def _api(transport, method, path, body=None, params=None):
    try:
        status, headers, raw = transport(method, path, body=body, params=params)
    except OSError as e:  # URLError/ConnectionError/timeout reaching us here
        raise _ConnFailed(str(e) or e.__class__.__name__)
    if status >= 400:
        raise _ApiFailed(status, _detail_text(raw) or f"HTTP {status}")
    return status, headers or {}, raw or b""


def _api_json(transport, method, path, body=None, params=None):
    status, _headers, raw = _api(transport, method, path, body=body,
                                 params=params)
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise _ApiFailed(status, f"invalid JSON response: {e}")


def _emit_json(obj):
    print(json.dumps(obj, indent=2))


def _quote(value):
    return urllib.parse.quote(str(value), safe="")


# -- command handlers -------------------------------------------------------
def _health_ok(data):
    if isinstance(data, dict) and isinstance(data.get("ok"), bool):
        return data["ok"]
    svcs = [v for v in (data or {}).values()
            if isinstance(v, dict) and "ok" in v]
    return bool(svcs) and all(v["ok"] for v in svcs)


def _cmd_health(args, transport):
    data = _api_json(transport, "GET", "/api/health")
    ok = _health_ok(data)
    if args.json:
        _emit_json(data)
    else:
        if isinstance(data, dict):
            for name in ("llm", "comfyui", "tts", "ffmpeg", "dashboard"):
                svc = data.get(name)
                if isinstance(svc, dict):
                    tail = svc.get("detail") or svc.get("path") or svc.get("url") or ""
                    state = "ok" if svc.get("ok") else "DOWN"
                    print(f"{name}: {state} {tail}".rstrip())
        print(f"overall: {'ok' if ok else 'not ok'}")
    return 0 if ok else 1


def _cmd_novels(args, transport):
    data = _api_json(transport, "GET", "/api/novels")
    if args.json:
        _emit_json(data)
    else:
        for novel in data or []:
            chapters = novel.get("chapters") or []
            count = len(chapters) if isinstance(chapters, list) else chapters
            print(f"{novel.get('id', '')}\t{novel.get('title', '')}\t{count} chapters")
    return 0


def _cmd_chapters(args, transport):
    data = _api_json(transport, "GET", f"/api/novels/{_quote(args.novel)}/chapters")
    if args.json:
        _emit_json(data)
    else:
        for chapter in data or []:
            print(chapter)
    return 0


def _job_ids(data):
    if not isinstance(data, dict):
        return []
    ids = data.get("job_ids") or []
    if ids:
        return [str(i) for i in ids]
    if data.get("job_id"):
        return [str(data["job_id"])]
    return [str(j["id"]) for j in (data.get("jobs") or [])
            if isinstance(j, dict) and j.get("id")]


def _wait_for_jobs(transport, job_ids, poll, timeout=None):
    pending = list(job_ids)
    results = {}
    deadline = time.monotonic() + timeout if timeout else None
    while pending:
        if deadline is not None and time.monotonic() >= deadline:
            print(f"error: timed out after {timeout:g}s waiting for "
                  f"job(s): {', '.join(pending)}", file=sys.stderr)
            return 2
        still_pending = []
        for job_id in pending:
            job = _api_json(transport, "GET", f"/api/jobs/{_quote(job_id)}")
            job = job if isinstance(job, dict) else {}
            status = str(job.get("status") or "")
            parts = [f"{job_id}:", status, str(job.get("stage") or ""),
                     str(job.get("detail") or job.get("error") or "")]
            print(" ".join(p for p in parts if p), file=sys.stderr, flush=True)
            if status.lower() in TERMINAL_STATUSES:
                results[job_id] = status.lower()
            else:
                still_pending.append(job_id)
        pending = still_pending
        if pending:
            # Floor the sleep: --poll 0 (used by tests/scripts) must not
            # become a busy loop hammering the API with no delay at all.
            time.sleep(poll if poll and poll > 0 else 0.05)
    return 0 if results and all(s == "completed" for s in results.values()) else 1


def _cmd_start(args, transport, path):
    overrides = None
    if args.overrides is not None:
        try:
            overrides = json.loads(args.overrides)
        except json.JSONDecodeError as e:
            print(f"error: --overrides is not valid JSON: {e}", file=sys.stderr)
            return 2
        if not isinstance(overrides, dict):
            print("error: --overrides must be a JSON object", file=sys.stderr)
            return 2
    if args.poll is not None and args.poll < 0:
        print("error: --poll must be >= 0", file=sys.stderr)
        return 2
    if getattr(args, "wait_timeout", None) is not None \
            and args.wait_timeout <= 0:
        print("error: --wait-timeout must be > 0", file=sys.stderr)
        return 2
    body = {"novel": args.novel, "chapter": args.chapter}
    if args.end is not None:
        body["end_chapter"] = args.end
    if args.quality:
        body["quality"] = args.quality
    if args.platform:
        body["platform"] = args.platform
    if overrides is not None:
        body["overrides"] = overrides
    data = _api_json(transport, "POST", path, body=body)
    job_ids = _job_ids(data)
    if args.json:
        _emit_json(data)
    else:
        for job_id in job_ids:
            print(job_id, flush=True)
    if not args.wait:
        return 0
    return _wait_for_jobs(transport, job_ids, args.poll,
                          timeout=getattr(args, "wait_timeout", None))


def _cmd_status(args, transport):
    data = _api_json(transport, "GET", f"/api/jobs/{_quote(args.job_id)}")
    if args.json:
        _emit_json(data)
    elif isinstance(data, dict):
        for key in ("id", "novel", "chapter", "status", "stage", "detail",
                    "progress", "quality", "platform", "kind", "error", "output"):
            if data.get(key) not in (None, ""):
                print(f"{key}: {data[key]}")
    return 0


def _fmt_chapter(job):
    chapter = job.get("chapter")
    try:
        return f"ch{int(chapter):03d}"
    except (TypeError, ValueError):
        return f"ch{chapter}"


def _cmd_jobs(args, transport):
    data = _api_json(transport, "GET", "/api/jobs")
    if args.json:
        _emit_json(data)
    else:
        for job in data or []:
            parts = [str(job.get("id", "")), str(job.get("status", "")),
                     str(job.get("novel", "")), _fmt_chapter(job),
                     str(job.get("platform") or ""), str(job.get("stage") or "")]
            print(" ".join(p for p in parts if p))
    return 0


def _cmd_cancel(args, transport):
    if bool(args.job_id) == bool(args.cancel_all):
        print("error: cancel requires JOB_ID or --all (not both)", file=sys.stderr)
        return 2
    if args.cancel_all:
        data = _api_json(transport, "POST", "/api/jobs/cancel-all")
        if args.json:
            _emit_json(data)
        elif isinstance(data, list) and data:
            for job in data:
                print(f"{job.get('id', '')}: {job.get('status', '')}")
        else:
            print("no active jobs cancelled")
        return 0
    data = _api_json(transport, "POST", f"/api/jobs/{_quote(args.job_id)}/cancel")
    if args.json:
        _emit_json(data)
    elif isinstance(data, dict):
        print(f"{data.get('id', args.job_id)}: {data.get('status', '')}")
    else:
        print(args.job_id)
    return 0


def _cmd_board(args, transport):
    path = (f"/api/novels/{_quote(args.novel)}/chapters/{args.chapter}/board")
    _status, _headers, raw = _api(transport, "GET", path)
    out = Path(args.out) if args.out else Path(f"ch{args.chapter:03d}_storyboard.jpg")
    if out.parent and str(out.parent) != "":
        out.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(out, raw)
    if args.json:
        _emit_json({"path": str(out), "size": len(raw)})
    else:
        print(out)
    return 0


def _kit_filename(headers, job_id):
    for key, value in (headers or {}).items():
        if key.lower() == "content-disposition":
            m = re.search(r'filename="?(?P<name>[^";]+)', str(value))
            if m:
                name = Path(m.group("name").strip()).name
                if name:
                    return name
    return f"{job_id}_kit.zip"


def _cmd_kit(args, transport):
    _status, headers, raw = _api(
        transport, "GET", f"/api/jobs/{_quote(args.job_id)}/kit")
    if args.out and Path(args.out).suffix.lower() == ".zip":
        out = Path(args.out)
    elif args.out:
        out = Path(args.out) / _kit_filename(headers, args.job_id)
    else:
        out = Path(_kit_filename(headers, args.job_id))
    if out.parent and str(out.parent) != "":
        out.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(out, raw)
    if args.json:
        _emit_json({"path": str(out), "size": len(raw)})
    else:
        print(f"{out} ({len(raw)} bytes)")
    return 0


def _cmd_setup_status(args, transport):
    data = _api_json(transport, "GET", "/api/setup/status")
    if args.json:
        _emit_json(data)
    elif isinstance(data, dict):
        print(f"config_state: {data.get('config_state', '')}")
        if data.get("config_path"):
            print(f"config_path: {data['config_path']}")
        print(f"tts_ref_ready: {data.get('tts_ref_ready')}")
        if data.get("tts_ref_reason"):
            print(f"tts_ref_reason: {data['tts_ref_reason']}")
        deps = data.get("tts_deps") or {}
        if isinstance(deps, dict) and deps:
            print("tts_deps: " + ", ".join(f"{k}={v}" for k, v in deps.items()))
        else:
            print("tts_deps: (none reported)")
    return 0


# -- parser / main ----------------------------------------------------------
def build_parser():
    # Globals also accepted after the subcommand. The subcommand copy needs
    # SUPPRESS defaults on its OWN action objects: parents share action
    # objects, and a subparser namespace is merged over the main one, so a
    # plain False/URL default there would clobber a global given up front.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--base-url", default=argparse.SUPPRESS,
                        help="app base URL (env ANIME_APP_URL, "
                             "default http://127.0.0.1:8010)")
    common.add_argument("--json", action="store_true",
                        default=argparse.SUPPRESS,
                        help="machine-readable JSON on stdout")

    parser = argparse.ArgumentParser(
        prog="cli",
        description="anime_app CLI (thin client over the REST API)")
    parser.add_argument("--base-url",
                        default=os.environ.get("ANIME_APP_URL")
                        or DEFAULT_BASE_URL,
                        help="app base URL (env ANIME_APP_URL, "
                             "default http://127.0.0.1:8010)")
    parser.add_argument("--json", action="store_true", default=False,
                        help="machine-readable JSON on stdout")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("health", parents=[common], help="GET /api/health")
    sub.add_parser("novels", parents=[common], help="GET /api/novels")

    p = sub.add_parser("chapters", parents=[common],
                       help="GET /api/novels/{id}/chapters")
    p.add_argument("novel")

    for name, help_text in (
            ("start", "POST /api/jobs"),
            ("continue", "POST /api/jobs/continue")):
        p = sub.add_parser(name, parents=[common], help=help_text)
        p.add_argument("novel")
        p.add_argument("chapter", type=int)
        p.add_argument("--end", type=int, default=None,
                       help="end chapter (batch render)")
        p.add_argument("--quality", choices=("fast", "final"), default=None)
        p.add_argument("--platform", choices=PLATFORMS, default="youtube")
        p.add_argument("--overrides", default=None,
                       help='per-render overrides as a JSON object, '
                            'e.g. \'{"voice_speed": 1.2}\'')
        p.add_argument("--wait", action="store_true",
                       help="poll until the job(s) reach a terminal state")
        p.add_argument("--poll", "--poll-interval", type=float, default=5.0,
                       help="poll interval seconds with --wait (default 5)")
        p.add_argument("--wait-timeout", type=float, default=None,
                       help="give up --wait after this many seconds "
                            "(default: wait until terminal, Ctrl-C to stop)")

    p = sub.add_parser("status", parents=[common], help="GET /api/jobs/{id}")
    p.add_argument("job_id")

    sub.add_parser("jobs", parents=[common], help="GET /api/jobs")

    p = sub.add_parser("cancel", parents=[common],
                       help="POST /api/jobs/{id}/cancel or cancel-all")
    p.add_argument("job_id", nargs="?", default=None)
    p.add_argument("--all", dest="cancel_all", action="store_true",
                   help="cancel every queued/running job")

    p = sub.add_parser("board", parents=[common],
                       help="GET chapter storyboard JPEG to --out")
    p.add_argument("novel")
    p.add_argument("chapter", type=int)
    p.add_argument("--out", default=None,
                   help="output JPEG path (default ./chNNN_storyboard.jpg)")

    p = sub.add_parser("kit", parents=[common],
                       help="GET job kit ZIP to --out")
    p.add_argument("job_id")
    p.add_argument("--out", default=None,
                   help="output directory (or a .zip file path)")

    sub.add_parser("setup-status", parents=[common],
                   help="GET /api/setup/status summary")
    return parser


def main(argv=None, transport=None):
    args = build_parser().parse_args(argv)
    base_url = getattr(args, "base_url", DEFAULT_BASE_URL) or DEFAULT_BASE_URL
    if transport is None:
        transport = make_urllib_transport(base_url)
    try:
        if args.command == "health":
            return _cmd_health(args, transport)
        if args.command == "novels":
            return _cmd_novels(args, transport)
        if args.command == "chapters":
            return _cmd_chapters(args, transport)
        if args.command == "start":
            return _cmd_start(args, transport, "/api/jobs")
        if args.command == "continue":
            return _cmd_start(args, transport, "/api/jobs/continue")
        if args.command == "status":
            return _cmd_status(args, transport)
        if args.command == "jobs":
            return _cmd_jobs(args, transport)
        if args.command == "cancel":
            return _cmd_cancel(args, transport)
        if args.command == "board":
            return _cmd_board(args, transport)
        if args.command == "kit":
            return _cmd_kit(args, transport)
        if args.command == "setup-status":
            return _cmd_setup_status(args, transport)
        print(f"error: unknown command: {args.command}", file=sys.stderr)
        return 2
    except _ConnFailed as e:
        print(f"error: cannot connect to {base_url} ({e}) -- {CONNECTION_HINT}",
              file=sys.stderr)
        return 2
    except _ApiFailed as e:
        print(f"error: HTTP {e.status}: {e.detail}", file=sys.stderr)
        return 2
    except OSError as e:  # local file writes (board/kit --out)
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
