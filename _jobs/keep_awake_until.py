"""Hold system+display awake until training writes TRAIN_EXIT (or 5h). Self-clearing."""
import ctypes
import sys
import time
from pathlib import Path

ES_CONTINUOUS, ES_SYSTEM, ES_DISPLAY = 0x80000000, 0x1, 0x2
LOG = Path(__file__).parent.parent / "videos" / "train_edvyn.err"
T_END = time.time() + 5 * 3600


def done():
    try:
        return "TRAIN_EXIT" in LOG.read_text(encoding="utf-8", errors="replace")[-500:]
    except Exception:
        return False


try:
    while time.time() < T_END and not done():
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM | ES_DISPLAY)
        time.sleep(25)
finally:
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    except Exception:
        pass
print("KEEPER_DONE", flush=True)
