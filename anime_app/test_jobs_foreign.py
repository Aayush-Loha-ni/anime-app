#!/usr/bin/env python3
"""Foreign-render guard in JobStore._run: a dashboard/CLI render holding
render.lock must fail an app job BEFORE the token spend (the spend has
no refund path for a lock refusal at producer launch)."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import jobs


class FakeBucket:
    def __init__(self):
        self.spends = []
        self.grants = []

    def status(self):
        return {"enabled": True, "render_cost": 3}

    def spend(self, n):
        self.spends.append(n)
        return (True, 7)

    def grant(self, n):
        self.grants.append(n)


class FakeProc:
    def __init__(self):
        self.stdout = io.StringIO("")
        self.returncode = 1

    def wait(self):
        return 1

    def poll(self):
        return 0


def _cmd(novel, chapter):
    return ["fake-producer"]


class ForeignRenderGuardTests(unittest.TestCase):
    # (see test methods below)
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        base = Path(self.td.name)
        self.root = base / "root"
        self.root.mkdir()
        self.bucket = FakeBucket()
        self.store = jobs.JobStore(
            db_path=base / "jobs.db",
            command_fn=_cmd,
            output_finder=lambda n, c: None,
            progress_file=self.root / "progress_live.json",
            stop_file=self.root / "stop.requested",
            root=self.root,
            log_dir=base / "logs",
            token_bucket_loader=lambda r: self.bucket,
        )
        self.addCleanup(self.store.stop)

    def _claimed(self):
        job = self.store.create("novel1", 1)
        claimed = self.store._claim_next()
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["id"], job["id"])
        return claimed

    def test_foreign_render_fails_before_token_spend(self):
        claimed = self._claimed()
        with mock.patch.object(jobs, "foreign_render_alive",
                               return_value=True), \
                mock.patch.object(jobs.subprocess, "Popen") as popen:
            self.store._run(claimed)
        row = self.store.get(claimed["id"])
        self.assertEqual(row["status"], "failed")
        self.assertIn("no token spent", row["error"] or "")
        self.assertEqual(self.bucket.spends, [])
        popen.assert_not_called()

    def test_no_foreign_render_spends_and_launches(self):
        claimed = self._claimed()
        with mock.patch.object(jobs, "foreign_render_alive",
                               return_value=False), \
                mock.patch.object(jobs.subprocess, "Popen",
                                  return_value=FakeProc()) as popen, \
                mock.patch.object(jobs.keepawake, "acquire",
                                  return_value=False):
            self.store._run(claimed)
        row = self.store.get(claimed["id"])
        self.assertEqual(self.bucket.spends, [3])
        popen.assert_called_once()
        self.assertEqual(row["status"], "failed")  # fake producer rc=1
        self.assertIn("producer exit code 1", row["error"] or "")


    def test_foreign_render_starting_after_spend_refunds(self):
        # Race: no foreign render at the pre-spend check, one appears
        # during quality-apply/spend. The post-spend re-check must
        # refund and never launch.
        claimed = self._claimed()
        with mock.patch.object(jobs, "foreign_render_alive",
                               side_effect=[False, True]), \
                mock.patch.object(jobs.subprocess, "Popen") as popen:
            self.store._run(claimed)
        row = self.store.get(claimed["id"])
        self.assertEqual(row["status"], "failed")
        self.assertIn("token refunded", row["error"] or "")
        self.assertEqual(self.bucket.spends, [3])
        self.assertEqual(self.bucket.grants, [3])
        popen.assert_not_called()


class ForeignIdentityTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.root = Path(self.td.name)
        (self.root / "render.pid").write_text("424242")

    def test_pid_identity_must_be_the_producer(self):
        alive = lambda pid: True  # noqa: E731
        prod = lambda pid: ["python", "hermes-skill/scripts/episode_producer.py", "12"]  # noqa: E731
        other = lambda pid: ["notepad.exe"]  # noqa: E731
        self.assertTrue(jobs.foreign_render_alive(
            self.root, pid_alive_fn=alive, cmdline_fn=prod))
        # Recycled PID owned by an unrelated process: not a render.
        self.assertFalse(jobs.foreign_render_alive(
            self.root, pid_alive_fn=alive, cmdline_fn=other))
        # Unverifiable identity fails open (the producer's own lock is
        # still the ultimate guard), never wedges every job forever.
        def boom(pid):
            raise OSError("gone")
        self.assertFalse(jobs.foreign_render_alive(
            self.root, pid_alive_fn=alive, cmdline_fn=boom))
        self.assertFalse(jobs.foreign_render_alive(
            self.root, pid_alive_fn=lambda p: False, cmdline_fn=prod))


if __name__ == "__main__":
    unittest.main()
