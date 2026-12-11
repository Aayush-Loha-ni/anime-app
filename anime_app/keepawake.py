"""Prevent screen/system sleep while a render is running.

Refcounted and thread-safe: the first acquire() applies the OS inhibitor,
the last release() removes it. acquire/release never raise -- a failed
inhibitor is logged and the render proceeds without it.
"""
import logging
import subprocess
import sys
import threading

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_enabled = True
_count = 0
_active = False
_proc = None
_kernel32 = None
_owner_tid = None  # thread that applied the Windows inhibitor (per-thread API)
_os_on = False     # OS-level inhibition actually applied (by _owner_tid)
_home_tid = None   # first acquire() thread; the only thread that may start/stop on Windows
_pending = False   # a start was deferred to the home thread
_pending_stop = False  # a stop was deferred to the home thread (toggle-off)

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002


def is_enabled():
    with _lock:
        return _enabled


def set_enabled(enabled):
    global _enabled, _pending_stop
    with _lock:
        _enabled = bool(enabled)
        if _enabled:
            _pending_stop = False
            if _count > 0 and not _active:
                _start_os()
        elif _count > 0 and _active:
            if _owner_tid == threading.get_ident():
                _stop_os()
            else:
                # Windows release is per-thread: defer to the owning
                # (worker) thread instead of clearing state we did not
                # actually release - the toggle would lie (reported
                # disabled while the OS keeps the machine awake).
                _pending_stop = True


def acquire():
    """Take a hold on the sleep inhibitor. Returns True iff counted."""
    global _count, _home_tid, _proc, _active, _pending_stop
    with _lock:
        # A deferred toggle-off lands here, on the owning thread.
        if _pending_stop and not _enabled and _home_tid is not None \
                and _home_tid == threading.get_ident():
            _stop_os()
            _pending_stop = False
        if not _enabled:
            return False
        if _home_tid is None:
            _home_tid = threading.get_ident()
        _count += 1
        try:
            dead = _proc is not None and _proc.poll() is not None
        except Exception:
            dead = False
        if dead:
            # POSIX helper died mid-render: forget it so the start below
            # (or the next acquire) respawns a fresh inhibitor.
            _proc = None
            _active = False
        if _count == 1 and not _active:
            try:
                _start_os()
            except Exception as e:  # _start_os guards itself; belt and braces
                logger.warning("keepawake: failed to inhibit sleep: %s", e)
        return True


def release():
    global _count, _pending_stop
    with _lock:
        if _count <= 0:
            return
        _count -= 1
        if _count == 0 and (_active or _os_on):
            try:
                _stop_os()
            except Exception as e:
                logger.warning("keepawake: failed to release sleep inhibitor: %s", e)
            _pending_stop = False


def _start_os():
    """Apply the platform inhibitor. Caller holds _lock. Returns success."""
    global _active, _proc, _kernel32, _owner_tid, _os_on, _pending
    if sys.platform == "win32":
        tid = threading.get_ident()
        if _home_tid is not None and _home_tid != tid:
            # SetThreadExecutionState is per-thread: only the home (worker)
            # thread may apply it. A foreign-thread start (the settings
            # endpoint toggling mid-render, or after a failed worker start)
            # must defer instead of leaking state onto that thread.
            _pending = True
            logger.debug("keepawake: start deferred to home thread")
            return False
        try:
            import ctypes
            if _kernel32 is None:
                _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                _kernel32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
                _kernel32.SetThreadExecutionState.restype = ctypes.c_uint32
            # Return 0 is also the previous state on first success -- failure
            # is specifically prev==0 AND a set last-error (per MSDN).
            ctypes.set_last_error(0)
            prev = _kernel32.SetThreadExecutionState(
                ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
            if prev == 0 and ctypes.get_last_error():
                logger.warning("keepawake: SetThreadExecutionState failed "
                               "(last error %s)", ctypes.get_last_error())
                return False
            _active = True
            _os_on = True
            _owner_tid = tid
            _pending = False
            return True
        except Exception as e:
            logger.warning("keepawake: could not inhibit sleep on Windows: %s", e)
            return False
    if sys.platform == "darwin":
        args = ["caffeinate", "-dimsu"]
    elif sys.platform.startswith("linux"):
        args = ["systemd-inhibit", "--what=idle:sleep",
                "--who=anime-creator", "--why=Rendering-Anime-episode",
                "sleep", "infinity"]
    else:
        logger.warning("keepawake: unsupported platform %s; sleep not inhibited",
                       sys.platform)
        return False
    try:
        _proc = subprocess.Popen(args, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
    except Exception as e:
        logger.warning("keepawake: could not start %s: %s", args[0], e)
        _proc = None
        return False
    _active = True
    _pending = False
    return True


def _stop_os():
    """Remove the platform inhibitor. Caller holds _lock."""
    global _active, _proc, _owner_tid, _os_on, _pending, _home_tid
    if sys.platform == "win32":
        if _owner_tid == threading.get_ident():
            try:
                if _kernel32 is not None:
                    _kernel32.SetThreadExecutionState(ES_CONTINUOUS)
            except Exception as e:
                logger.warning("keepawake: SetThreadExecutionState release failed: %s", e)
            else:
                _os_on = False
                _owner_tid = None
        _active = False
        _pending = False
        if _count == 0:
            _home_tid = None  # next worker thread becomes home afresh
        return
    proc, _proc = _proc, None
    _active = False
    _pending = False
    if proc is None:
        return

    def _term():
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
            return
        except Exception:
            pass
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass

    threading.Thread(target=_term, daemon=True).start()
