#!/usr/bin/env python3
"""Structural guards on watchdog.bat.

The watchdog was the only one of the five fixes with zero coverage, and its
singleton guard was broken twice before it worked — both times the code
looked correct. These tests parse the script and assert the invariants that
the manual runs confirmed, so a future edit that drops them is caught
without spawning real services.

They assert STRUCTURE, not behaviour: a full behavioural test would have to
launch ComfyUI/llama-server. The behavioural half was verified separately
against a sandboxed replica (4 invocations -> 3 declines -> 3 cycles).
"""
import re
import unittest
from pathlib import Path

WATCHDOG = Path(__file__).resolve().parents[2] / "watchdog.bat"


class WatchdogTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(WATCHDOG.exists(), f"{WATCHDOG} not found")
        self.src = WATCHDOG.read_text(encoding="utf-8", errors="replace")

    def test_loops_rather_than_running_once(self):
        """The original bug: four ensures then exit. Services that died
        afterwards stayed dead (53 'services down' rows in issues.json)."""
        self.assertRegex(self.src, r"(?m)^goto\s+watch\s*$",
                         "the four ensures must be inside a loop")

    def test_bare_invocation_spawns_and_returns(self):
        """The documented flow is 'watchdog.bat, THEN Open Dashboard.bat',
        so the bare call must not block."""
        self.assertIn('if /i not "%~1"=="--loop"', self.src)
        self.assertRegex(self.src, r'start\s+"anime-watchdog"\s+/min\s+"%~f0"\s+--loop')
        # The parent must exit rather than fall into the loop.
        guard = self.src.index('if /i not "%~1"=="--loop"')
        block = self.src[guard:guard + 400]
        self.assertIn("exit /b 0", block,
                      "the spawning parent must return immediately")

    def test_is_singleton_guarded(self):
        """N bare runs must not mean N loops — they would race the :8080
        relaunch and kill/relaunch the LLM in a loop."""
        self.assertRegex(self.src, r"(?m)^call :wd_claim\s*$",
                         "the loop must claim a lock before running")
        self.assertIn("watchdog.lock", self.src)
        self.assertRegex(self.src, r'(?m)^mkdir\s+"%WD_LOCK%"',
                         "the lock claim must be the atomic mkdir")

    def test_child_claims_not_parent(self):
        """If the parent claimed the lock, the spawned child would see a live
        lock, decline, and no loop would ever run. This exact inversion
        happened during development and produced zero cycles."""
        spawn = self.src.index('start "anime-watchdog"')
        claim = self.src.index("call :wd_claim")
        self.assertLess(spawn, claim,
                        ":wd_claim must come AFTER the spawn block, not before")

    def test_stale_lock_is_reclaimed(self):
        """A loop killed by taskkill leaves watchdog.lock behind; without
        liveness checking the watchdog could never be restarted."""
        body = self.src[self.src.index("\n:wd_claim"):][:900]
        self.assertIn("tasklist", body,
                      "the lock claim must verify the owning PID is alive")
        self.assertIn("rmdir", body,
                      "a lock from a dead PID must be removed, not left to block")

    def test_loop_is_stoppable(self):
        """SKILL.md documents a stop command; it has to match reality. The
        window title set by `start` is what taskkill filters on."""
        self.assertIn('start "anime-watchdog"', self.src)
        for doc in (WATCHDOG.parents[0] / "hermes-skill" / "SKILL.md",
                    WATCHDOG.parents[0] / "rules" / "ops.md"):
            if doc.exists():
                txt = doc.read_text(encoding="utf-8", errors="replace")
                self.assertIn('WINDOWTITLE eq anime-watchdog', txt,
                              f"{doc.name} documents a stop command that "
                              f"does not match the title `start` sets")

    def test_interval_is_guarded(self):
        """A non-numeric WD_INTERVAL makes Start-Sleep throw and the loop
        spins as fast as PowerShell starts, hammering all four services."""
        self.assertIn("WD_INTERVAL", self.src)
        self.assertRegex(self.src, r'delims=0123456789',
                         "a non-numeric interval must be coerced")

    def test_render_guard_still_present(self):
        """Looping makes the render-live guard more important, not less: the
        loop now restarts services every cycle, so it must still refuse to
        touch the GPU while a render holds it."""
        body = self.src[self.src.index("\n:render_live"):][:1200]
        self.assertIn("render.pid", body)
        self.assertIn("render.lock", body)
        # Every ensure must consult it before restarting anything.
        for routine in ("\n:ensure_comfy", "\n:ensure_llm"):
            start = self.src.index(routine)
            self.assertIn("call :render_live", self.src[start:start + 700],
                          f"{routine} must check for a live render first")

    def test_single_exit_point_per_loop(self):
        """No `goto :watch` outside the loop body, or a restart from inside
        an ensure would double-loop."""
        self.assertEqual(self.src.count("goto watch"), 1,
                         "exactly one back-edge into the loop")


if __name__ == "__main__":
    unittest.main(verbosity=2)
