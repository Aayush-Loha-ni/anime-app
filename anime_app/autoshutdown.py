"""Shut the machine down after N completed renders (owner toggle).

Mirrors keepawake.py: in-memory, thread-safe, never raises into the
job path. Settings reset on app restart (like keepawake). On Windows
the OS shutdown is scheduled immediately with a grace delay (the
owner's shutdown_after_ch15.ps1 used 120s); cancelling issues
``shutdown /a``. On POSIX the command fires when the timer expires.
Any reconfigure cancels a pending shutdown: changing the count while
the countdown runs must never leave the old schedule in force.
"""
import logging
import shutil
import subprocess
import sys
import threading

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_enabled = False
_after = 1
_completed = 0
_pending = False
_timer = None
_generation = 0
_DELAY_S = 120


def state():
    with _lock:
        return {"enabled": _enabled, "after": _after,
                "completed": _completed, "pending": _pending,
                "delay_s": _DELAY_S}


def configure(enabled, after):
    """Set the toggle + threshold. Any reconfigure cancels a pending
    shutdown and resets the count, so N always means N completed
    renders from now. Never raises."""
    global _enabled, _after, _completed, _generation
    cmd = None
    with _lock:
        _generation += 1
        if _pending:
            cmd = _cancel_locked()
        _enabled = bool(enabled)
        _after = max(1, int(after))
        _completed = 0
    if cmd:
        _run_cmd(cmd)


def record_completed(can_trigger=True):
    """Count one completed render; schedule shutdown at the threshold.

    can_trigger=False (more renders still queued) counts without
    firing — the next completion re-evaluates. Returns True iff this
    completion triggered the shutdown."""
    global _completed, _pending, _timer
    cmd, timer = None, None
    with _lock:
        if not _enabled or _pending:
            return False
        _completed += 1
        if _completed < _after or not can_trigger:
            return False
        _pending = True
        gen = _generation
        if sys.platform == "win32":
            # OS shows its own countdown; /a aborts it (cancel below).
            cmd = ["shutdown", "/s", "/t", str(int(_DELAY_S)), "/f",
                   "/c", "Anime Creator: render complete - automatic shutdown"]
        timer = threading.Timer(_DELAY_S, _expire)
        timer.daemon = True
        _timer = timer
        reached = _completed
    timer.start()
    # A cancel/configure racing this window bumps the generation: skip
    # the OS command (and the timer already no-ops via _pending=False).
    with _lock:
        stale = gen != _generation or not _pending
    if cmd and not stale:
        _run_cmd(cmd)
    logger.warning("autoshutdown: %d completed render(s) - shutdown "
                   "in %ss", reached, _DELAY_S)
    return True


def cancel_pending():
    """Abort a scheduled shutdown. Returns True iff one was pending."""
    global _generation
    with _lock:
        if not _pending:
            return False
        _generation += 1
        cmd = _cancel_locked()
    if cmd:
        _run_cmd(cmd)
    return True


def _cancel_locked():
    """Clear pending state; return the abort command (run outside the
    lock by the caller) or None. Caller holds _lock."""
    global _pending, _completed, _timer
    if _timer is not None:
        _timer.cancel()
        _timer = None
    _pending = False
    _completed = 0
    if sys.platform == "win32":
        return ["shutdown", "/a"]
    return None


def _expire():
    global _pending, _timer
    cmd = None
    with _lock:
        if not _pending:
            return
        _pending = False
        _timer = None
        if sys.platform != "win32":
            exe = shutil.which("shutdown")
            if exe:
                cmd = [exe, "-h", "now"]
    if cmd:
        _run_cmd(cmd)


def _run_cmd(args):
    try:
        subprocess.run(args, capture_output=True, timeout=30)
    except Exception as e:  # never raise into the job path
        logger.warning("autoshutdown: %s failed: %s", args, e)
