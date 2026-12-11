"""Stand-down tests: a fresh watchdog.lock heartbeat (dev-only
watchdog.bat) makes the app supervisor skip recovery entirely.

Run: cd anime_app && python -m unittest test_supervisor_standdown -v
"""
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # anime_app/ on path

from supervisor import Supervisor, _matching_pids  # noqa: E402


class SupervisorStandDownTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="supervisor_standdown_"))
        self.root = self.tmp / "proj"
        self.root.mkdir(parents=True)
        self.lock = self.root / "watchdog.lock"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _sup(self):
        """All services down, ports closed: a live tick recovers all."""
        starts, kills = [], []

        class FakeStore:
            def has_active(self):
                return False

        sup = Supervisor(
            store=FakeStore(), root=self.root, interval=60,
            health_fn=lambda: {k: {"ok": False} for k in
                               ("llm", "tts", "comfyui", "dashboard")},
            starter_fn=lambda want: starts.append(dict(want)),
            port_open_fn=lambda p: False,
            killer_fn=lambda svc, p: kills.append((svc, p)),
            comfy_exists_fn=lambda: False)  # real now_fn: lock mtime is wall-clock
        return sup, starts, kills

    def test_fresh_watchdog_lock_stands_down(self):
        self.lock.mkdir()  # current mtime: watchdog.bat heartbeat is live
        sup, starts, kills = self._sup()
        self.assertEqual(sup.tick(), {})
        self.assertEqual(starts, [])  # no start_services call
        self.assertEqual(kills, [])   # and no zombie-kill recovery either

    def test_stale_watchdog_lock_recovers_normally(self):
        self.lock.mkdir()
        old = time.time() - 1000  # > WATCHDOG_STALE_S (300s): watchdog is gone
        os.utime(self.lock, (old, old))
        sup, starts, kills = self._sup()
        want = sup.tick()
        self.assertEqual(set(want), {"llama", "tts", "comfyui", "dashboard"})
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0], want)

    def test_future_lock_mtime_does_not_stand_down(self):
        # Clock set back after the watchdog died: age goes very negative,
        # which a plain `< stale` check would read as fresh forever.
        self.lock.mkdir()
        future = time.time() + 3600
        os.utime(self.lock, (future, future))
        sup, starts, kills = self._sup()
        want = sup.tick()
        self.assertEqual(set(want), {"llama", "tts", "comfyui", "dashboard"})
        self.assertEqual(len(starts), 1)

    def test_watchdog_stale_constant_matches_bat_formula(self):
        # The 300s stand-down window must equal watchdog.bat's
        # WD_STALE_S default (WD_INTERVAL=60 -> 60*4+60). The bat text is
        # the contract; if someone retunes the formula, this fails until
        # supervisor.WATCHDOG_STALE_S is updated to match.
        from supervisor import WATCHDOG_STALE_S
        bat = (Path(__file__).resolve().parent.parent / "watchdog.bat") \
            .read_text(encoding="utf-8", errors="replace")
        self.assertIn('set "WD_INTERVAL=60"', bat)
        self.assertIn("%WD_INTERVAL% * 4 + 60", bat)
        self.assertEqual(WATCHDOG_STALE_S, 60 * 4 + 60)

    def test_no_watchdog_lock_recovers_normally(self):
        sup, starts, kills = self._sup()
        want = sup.tick()
        self.assertEqual(set(want), {"llama", "tts", "comfyui", "dashboard"})
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0], want)


class MatchingPidsTests(unittest.TestCase):
    def _row(self, pid, cmd):
        return {"ProcessId": pid, "Name": "python.exe", "CommandLine": cmd}

    def test_script_must_be_the_launched_program(self):
        rows = [
            # Mentioned later in another tool's argv: not an owner.
            self._row(1, "python watcher.py pipeline_server.py"),
            self._row(2, r"python C:\app\hermes-skill\scripts\pipeline_server.py"),
            # Launched but on the wrong port: excluded by the port check.
            self._row(3, "python -u C:/app/pipeline_server.py --port 9000"),
            # Launcher flag before the script: still the launched program.
            self._row(4, "python -u C:/app/pipeline_server.py"),
        ]
        self.assertEqual(_matching_pids(rows, "dashboard", 8000), [2, 4])

    def test_tts_script_tail(self):
        rows = [self._row(5, r"python C:\app\cosy-server\server.py")]
        self.assertEqual(_matching_pids(rows, "tts", 5003), [5])


if __name__ == "__main__":
    unittest.main()
