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
loaded by path via jobs._load_json_util): the same FileLock on the same
sidecar (issues.lock = LEDGER.with_suffix(".lock")) and the same atomic
JSON writer. If json_util.py is absent under root, resolve_native raises
RuntimeError (broken install) instead of standing in local copies.
"""
import json
import logging
import threading
from pathlib import Path

from jobs import _load_json_util

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()  # threads in this process; FileLock covers processes


def resolve_native(root, symptom=None):
    """Clear unresolved criticals in <root>/issues.json under the
    ledger's own lock. Returns the count cleared (0 when the file is
    missing/unreadable -- mirror of resolve_critical's never-raise).
    Raises RuntimeError when json_util.py cannot be found under root
    (broken install: no local lock/writer stand-ins)."""
    root = Path(root)
    ledger = root / "issues.json"
    lock_path = ledger.with_suffix(".lock")  # issues.lock, as the ledger uses
    # Mirror of jobs.pipeline_scripts_dir (ledger stays standalone).
    # Probe the file we actually load (not bare dir existence): a husk
    # shipped dir without json_util.py must not shadow the dev tree.
    _shipped = root / "anime_app" / "hermes-skill" / "scripts"
    ju = _load_json_util(_shipped if (_shipped / "json_util.py").is_file()
                         else root / "hermes-skill" / "scripts")
    if ju is None:
        raise RuntimeError(
            f"json_util.py not found under {root} (looked in {_shipped} "
            f"and {root / 'hermes-skill' / 'scripts'}); reinstall or "
            f"repair the bundled pipeline scripts")
    try:
        with _LOCK:
            lock_cm = ju.FileLock(lock_path, blocking=True, timeout=15)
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
                    ju.dump_json_atomic(ledger, entries[-200:], indent=2)
                return cleared
    except Exception as e:
        logger.warning("ledger resolve failed: %s", e)
        return 0
