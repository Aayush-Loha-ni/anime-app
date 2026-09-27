"""File-based token bucket — simplified port of AI-Anime-Maker SessionState.

Single-machine studio: one shared bucket in <project-root>/tokens.json.
Disabled by default ([Token] enabled=false → every spend succeeds).
When enabled: /api/start|continue spend render_cost, /api/redo spends
redo_cost; uploads via /api/tokens/grant earn new_image tokens.

# ponytail: single global bucket, per-user buckets if multi-user matters
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()


def _file() -> Path:
    try:
        return Path(__file__).parent.parent.parent.parent / "tokens.json"
    except Exception:
        return Path("tokens.json")


def _load() -> dict:
    try:
        p = _file()
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception as e:
        logger.warning("Token load failed: %s", e)
    return {"balance": 0}


def _save(data: dict) -> None:
    p = _file()
    # ponytail: unique temp name — a fixed ".tmp" collides when the
    # dashboard, a render and the supervisor all write at once.
    # os.replace() overwrites by definition, so the old
    # `except FileExistsError: unlink; replace` was unreachable AND
    # booby-trapped: had it ever fired it would have deleted
    # tokens.json, and the next _load() returns balance 0.
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, p)
    except Exception as e:
        logger.warning("Token save failed: %s", e)
        try:
            tmp.unlink()
        except Exception:
            pass


def enabled() -> bool:
    from pipeline import config as _cfg
    return _cfg.tokens_enabled()


def balance() -> int:
    try:
        return int(_load().get("balance", 0))
    except Exception:
        return 0


def grant(n: int, reason: str = "") -> int:
    """Add n tokens. Returns new balance."""
    with _LOCK:
        data = _load()
        data["balance"] = max(0, int(data.get("balance", 0)) + max(0, int(n)))
        if reason:
            data["last_grant_reason"] = str(reason)[:200]
        _save(data)
        return data["balance"]


def spend(n: int) -> tuple[bool, int]:
    """Spend n tokens. No-op success when disabled. Returns (ok, balance)."""
    from pipeline import config as _cfg
    if not _cfg.tokens_enabled():
        return True, balance()
    n = max(0, int(n))
    with _LOCK:
        data = _load()
        bal = int(data.get("balance", 0))
        if bal < n:
            return False, bal
        data["balance"] = bal - n
        _save(data)
        return True, data["balance"]


def status() -> dict:
    from pipeline import config as _cfg
    return {"enabled": _cfg.tokens_enabled(), "balance": balance(),
            "render_cost": _cfg.token_cost_render(),
            "redo_cost": _cfg.token_cost_redo()}
