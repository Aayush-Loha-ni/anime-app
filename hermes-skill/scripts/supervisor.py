#!/usr/bin/env python3
"""Pipeline supervisor: watches the render, fixes known issues, keeps a ledger.

CPU-only (stdlib json). Never touches the GPU. The text-model
diagnosis only fires when NO render is alive, so it can never fight
ComfyUI/LLM for VRAM.

Ledger: issues.json at repo root — the dashboard (/api/issues) and any
future agent read the same file.

Usage:
  python supervisor.py --once          single check (also callable via check())
  python supervisor.py --loop [secs]   background monitor, default 120s
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["ANIME_NO_PROGRESS"] = "1"
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass
sys.path.insert(0, str(Path(__file__).parent))
import episode_producer as ep

ROOT = Path(__file__).parent.parent.parent
LEDGER = ROOT / "issues.json"
STALL_S = 20 * 60  # progress older than this + alive render = stalled


def _load_ledger():
    try:
        with open(LEDGER, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []
    except Exception:
        # ponytail: park torn writes so they aren't re-parsed forever.
        # (handle must be closed first — Windows can't rename open files)
        try:
            LEDGER.replace(LEDGER.with_name(LEDGER.name + ".corrupt"))
        except OSError:
            pass
        return []


def _save_ledger(entries):
    try:
        ep._atomic_write_json(LEDGER, entries[-200:], indent=2)
    except Exception:
        pass


def record(severity, symptom, action="none", resolved=False):
    """Append one ledger entry. severity: info|warn|critical.

    Dedupe: same symptom within 30 min updates the existing entry
    instead of flooding the ledger (dashboard polls every 2s).
    """
    entries = _load_ledger()
    now = time.time()
    for e in reversed(entries[-10:]):
        ets = parse_ts(e.get("ts"))
        if ets is None:
            continue
        if e["symptom"] == symptom and now - ets < 1800:
            e["action"] = action
            e["resolved"] = resolved or e.get("resolved", False)
            _save_ledger(entries)
            return e
    entries.append({"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "severity": severity, "symptom": symptom,
                    "action": action, "resolved": resolved})
    _save_ledger(entries)
    return entries[-1]


def _reconcile_service_outages():
    """Mark stale unresolved 'services down' criticals resolved when all
    services verify up. Historical outage records must not block preflight
    forever after recovery (only the recording loop writes here)."""
    try:
        entries = _load_ledger()
        changed = False
        for e in entries:
            if (isinstance(e, dict) and e.get("severity") == "critical"
                    and not e.get("resolved")
                    and str(e.get("symptom", "")).startswith("services down:")):
                e["resolved"] = True
                e["action"] = (str(e.get("action", "")) + " | auto-resolved: "
                               "services verified up").strip(" |")
                changed = True
        if changed:
            _save_ledger(entries)
    except Exception:
        pass


def _pid_alive(pid):
    from json_util import pid_alive
    return pid_alive(pid)


def _render_alive():
    return ep.render_alive()


def _gpu_temp():
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        return int(out.stdout.strip().split()[0])
    except Exception:
        return None


def check(fix=True, quiet=False):
    """Run all checks. Returns list of findings.

    quiet=True collects findings WITHOUT ledger writes (for 2s dashboard
    polls). The 120s background loop records. Without this split, every
    poll persists a row and parameterized symptoms spam the ledger.
    """
    found = []
    alive = _render_alive()

    def _rec(severity, symptom, action="none", resolved=False):
        e = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
             "severity": severity, "symptom": symptom,
             "action": action, "resolved": resolved}
        found.append(e)
        if not quiet:
            record(severity, symptom, action, resolved)
        return e

    # 1. stale render.lock (dead PID holds the GPU gate)
    try:
        lockf = ROOT / "render.lock"
        if lockf.exists():
            pid = int(lockf.read_text().strip())
            if not _pid_alive(pid):
                _rec("warn", "stale render.lock",
                     f"pid {pid} dead — producer reaps the OS lock on next run",
                     resolved=False)
    except Exception:
        pass

    # 2. services (read-only when a render is live — never restart mid-render)
    try:
        ok, status = ep.ensure_services(auto_start=False)
        down = [k for k, v in status.items() if not v]
        if not down and not quiet:
            _reconcile_service_outages()
        if down:
            if fix and not alive:
                ep.ensure_services(auto_start=True)
                _, status2 = ep.ensure_services(auto_start=False)
                still = [k for k, v in status2.items() if not v]
                action = ("auto-restarted, all up" if not still
                          else f"auto-restart attempted, still down: {still}")
                _rec("critical" if still else "warn",
                    f"services down: {down}", action,
                    resolved=not still)
            else:
                _rec("warn" if alive else "critical",
                    f"services down: {down}",
                    "none (render live, no restart mid-run)"
                    if alive else "none (fix disabled)")
    except Exception as e:
        _rec("warn", f"service check failed: {e}")

    # 3. disk space
    try:
        import shutil
        free_gb = shutil.disk_usage(ep.CONFIG["output_dir"]).free / 1e9
        if free_gb < 10:
            _rec("critical", f"disk_full ({free_gb:.1f}GB free)",
                "none — free space manually")
    except Exception:
        pass

    # 4. GPU heat (informational — heat guard owns the pause)
    temp = _gpu_temp()
    if temp is not None and temp >= int(ep.CONFIG.get("gpu_max_temp", 85)):
        _rec("info", f"GPU hot ({temp}C), heat guard pausing",
            "none — automatic")

# 5. stalled progress (alive render, no update for STALL_S)
    try:
        pl = ROOT / "progress_live.json"
        if alive and pl.exists():
            try:
                age = time.time() - json.load(open(pl, encoding="utf-8")).get("heartbeat", 0)
            except (OSError, ValueError):
                age = time.time() - pl.stat().st_mtime
            if age > STALL_S:
                prog = json.load(open(pl, encoding="utf-8"))
                # done/error = finished run awaiting cleanup, not "stalled"
                if prog.get("phase") not in ("done", "error"):
                    _rec("warn",
                         f"progress stalled at "
                         f"{prog.get('phase')}/{prog.get('detail','')}",
                         f"no update for {age/60:.0f}min — inspect render, "
                         "Stop if hung")
    except Exception:
        pass

    # 6. new crash entries (tail hash to avoid re-logging same crash)
    try:
        crash = ROOT / "render_crash.log"
        if crash.exists():
            tail = crash.read_text(encoding="utf-8").strip().splitlines()[-3:]
            marker = ROOT / ".supervisor_crash_seen"
            seen = marker.read_text(encoding="utf-8") if marker.exists() else ""
            cur = "\n".join(tail)
            if cur and cur != seen:
                marker.write_text(cur)
                if seen:  # skip the very first observation
                    _rec("critical",
                         f"new crash: {tail[-1][:160]}",
                         "none — see render_crash.log")
    except Exception:
        pass

    return found


def diagnose(symptom):
    """Text-model second opinion. Only when NO render is alive (VRAM safety)."""
    if _render_alive():
        return "render live — diagnosis deferred (won't fight ComfyUI for VRAM)"
    try:
        return ep.llm_chat(
            [{"role": "user",
              "content":
                 "You monitor a local anime render pipeline (llama-server/ComfyUI/CosyVoice/FFmpeg, "
                "Windows, 16GB VRAM). Symptom: " + symptom +
                ". Reply in 3 lines: likely cause, one safe fix, when to escalate."}],
            timeout=60, max_tokens=300)
    except Exception as e:
        return f"diagnosis unavailable: {e}"


def open_issues(limit=20):
    """Recent ledger entries plus counts (for dashboard / agents)."""
    entries = _load_ledger()
    return {"issues": entries[-limit:],
            "counts": {s: sum(1 for e in entries[-50:] if e["severity"] == s)
                       for s in ("info", "warn", "critical")}}


def parse_ts(value):
    """Ledger timestamps to epoch seconds, or None if unparsable.

    Entries are written "%Y-%m-%d %H:%M:%S" but other tooling writes
    ISO-8601 with a "T" — the old strptime-only version silently treated
    every ISO row as "now", which is what made the 7-day triage filter a
    no-op. ponytail: fromisoformat handles both, so try it first.
    """
    import datetime as _dt
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return _dt.datetime.fromisoformat(text).timestamp()
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f"):
        try:
            return time.mktime(time.strptime(text, fmt))
        except ValueError:
            continue
    return None


def resolve_critical(symptom_contains=None):
    """Mark unresolved criticals resolved. Returns how many were cleared.

    Without this the ledger was write-only: a single crash critical blocked
    every future render (ep.preflight gates on it) and nothing — not the
    dashboard, not the CLI — could ever clear it.
    """
    try:
        entries = _load_ledger()
    except Exception:
        return 0
    needle = (symptom_contains or "").strip().lower()
    cleared = 0
    for e in entries:
        if not isinstance(e, dict) or e.get("resolved"):
            continue
        if e.get("severity") != "critical":
            continue
        if needle and needle not in str(e.get("symptom", "")).lower():
            continue
        e["resolved"] = True
        e["action"] = (str(e.get("action", "")) + " | resolved by owner").strip(" |")
        cleared += 1
    if cleared:
        _save_ledger(entries)
    return cleared


def loop(secs=120):
    print(f"supervisor loop every {secs}s (Ctrl+C to stop)")
    while True:
        for e in check(fix=True):
            print(f"[{e['severity']}] {e['symptom']} -> {e['action']}")
        time.sleep(secs)


if __name__ == "__main__":
    if "--loop" in sys.argv:
        secs = 120
        try:
            secs = int(sys.argv[sys.argv.index("--loop") + 1])
        except Exception:
            pass
        loop(secs)
    else:
        found = check(fix="--no-fix" not in sys.argv)
        for e in found:
            print(f"[{e['severity']}] {e['symptom']} -> {e['action']}")
        if not found:
            print("clear")
