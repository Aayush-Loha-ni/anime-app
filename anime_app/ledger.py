"""Native issues.json ledger resolve -- the :8000-down fallback (plan #5).

resolve_native(root, symptom=None) marks unresolved CRITICAL ledger
entries resolved, exactly like the dashboard's POST /api/issues/resolve
-> hermes-skill/scripts/render_supervisor.resolve_critical():
  * severity == "critical" and not resolved only;
  * optional case-insensitive symptom substring filter (None = all);
  * action gains " | resolved by owner"; the saved ledger keeps the
    last 200 entries; returns how many were cleared.

Why not load hermes-skill/scripts/render_supervisor.py by path? That module
imports episode_producer at top level (reference selectors, pipeline
upgrades -- a heavy chain this server must not pull in to clear a
flag), and its LEDGER/ROOT are bound to its own __file__, so it cannot
resolve a ledger under an arbitrary root. Instead this module reuses
only the ledger's own primitives from scripts/json_util.py (stdlib-only,
loaded by path): the same FileLock on the same sidecar (issues.lock =
LEDGER.with_suffix(".lock")) and the same atomic JSON writer. If
json_util.py is absent under root, a local msvcrt/flock lock and
tmp+replace writer with identical file/lock names stand in, so the
on-disk contract never changes.
"""
import importlib.util
import json
import logging
import os
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()  # threads in this process; FileLock covers processes
_JU_CACHE = {}


def _load_json_util(scripts):
    """json_util module from <scripts>/json_util.py by path, or None."""
    path = Path(scripts) / "json_util.py"
    if not path.is_file():
        return None
    key = str(path.resolve())
    if key in _JU_CACHE:
        return _JU_CACHE[key]
    if "json_util" in sys.modules:
        have = getattr(sys.modules["json_util"], "__file__", None)
        if have and Path(have).resolve() == path.resolve():
            _JU_CACHE[key] = sys.modules["json_util"]
            return sys.modules["json_util"]
        # Cached from the other layout: load fresh from `path` below
        # (mirrors jobs._load_json_util path-verified reuse).
    prev = sys.modules.get("json_util")
    try:
        spec = importlib.util.spec_from_file_location("json_util", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["json_util"] = mod
        spec.loader.exec_module(mod)
    except Exception as e:
        # Never leave the half-initialized module registered: restore.
        if prev is not None:
            sys.modules["json_util"] = prev
        else:
            sys.modules.pop("json_util", None)
        logger.warning("ledger: json_util load failed (%s); using local "
                       "lock/atomic-write fallback", e)
        return None
    _JU_CACHE[key] = mod
    return mod


@contextmanager
def _local_file_lock(path, timeout=15.0):
    """json_util.FileLock semantics (blocking byte lock, timed wait) for
    when json_util.py is not under this root."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fh.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"timed out after {timeout:g}s waiting for {path}")
                time.sleep(0.05)
        yield
    finally:
        try:
            fh.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        fh.close()


def _atomic_write_json(path, obj):
    """tmp + fsync + replace (json_util.dump_json_atomic's shape)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=str(p.parent), prefix=p.name + ".",
                                suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(obj, indent=2))
            f.flush()
            os.fsync(f.fileno())
        last = None
        for attempt in range(6):
            try:
                os.replace(tmp, p)
                return
            except PermissionError as e:  # reader holding dest open (Windows)
                last = e
                if attempt < 5:
                    time.sleep(0.1 * (attempt + 1))
        raise OSError(f"could not replace {p}: {last}") from last
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def resolve_native(root, symptom=None):
    """Clear unresolved criticals in <root>/issues.json under the
    ledger's own lock. Returns the count cleared (0 when the file is
    missing/unreadable -- mirror of resolve_critical's never-raise)."""
    root = Path(root)
    ledger = root / "issues.json"
    lock_path = ledger.with_suffix(".lock")  # issues.lock, as the ledger uses
    # Mirror of jobs.pipeline_scripts_dir (ledger stays standalone).
    # Probe the file we actually load (not bare dir existence): a husk
    # shipped dir without json_util.py must not shadow the dev tree.
    _shipped = root / "anime_app" / "hermes-skill" / "scripts"
    ju = _load_json_util(_shipped if (_shipped / "json_util.py").is_file()
                         else root / "hermes-skill" / "scripts")
    try:
        with _LOCK:
            if ju is not None:
                lock_cm = ju.FileLock(lock_path, blocking=True, timeout=15)
            else:
                lock_cm = _local_file_lock(lock_path, timeout=15)
            with lock_cm:
                try:
                    with open(ledger, encoding="utf-8") as f:
                        entries = json.load(f)
                except FileNotFoundError:
                    return 0
                except Exception as e:
                    logger.warning("ledger: %s unreadable, not resolving (%s)",
                                   ledger, e)
                    return 0
                if not isinstance(entries, list):
                    return 0
                needle = (symptom or "").strip().lower()
                cleared = 0
                for e in entries:
                    if not isinstance(e, dict) or e.get("resolved"):
                        continue
                    if e.get("severity") != "critical":
                        continue
                    if needle and needle not in str(e.get("symptom", "")).lower():
                        continue
                    e["resolved"] = True
                    e["action"] = (str(e.get("action", "")) +
                                   " | resolved by owner").strip(" |")
                    cleared += 1
                if cleared:
                    if ju is not None:
                        ju.dump_json_atomic(ledger, entries[-200:], indent=2)
                    else:
                        _atomic_write_json(ledger, entries[-200:])
                return cleared
    except Exception as e:
        logger.warning("ledger resolve failed: %s", e)
        return 0
