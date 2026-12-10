#!/usr/bin/env python3
"""Endpoint-planned chunked clips (clip_strategy chunked/limited/native).

Pure planner + signature + the ffmpeg hold-chunk renderer. No GPU or
network: generation itself reuses generate_h3_clip unchanged.
"""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import episode_producer as ep


def _scene(dur=10.0, num=1, cast=True):
    return {"scene_number": num, "_dur": dur,
            "characters": ["klein"] if cast else []}


class _CapPatch:
    """Pin max_scene_clip_sec: the live config on this machine sets it to
    5, which would cap every test slot and make plans single-chunk."""

    def setUp(self):
        _p = mock.patch.dict(ep.CONFIG, {"max_scene_clip_sec": 12.0})
        _p.start()
        self.addCleanup(_p.stop)


class ChunkPlanTests(_CapPatch, unittest.TestCase):
    def test_native_is_single_chunk(self):
        plan = ep._clip_chunk_plan(_scene(10.0), strategy="native")
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["kind"], "gen")
        self.assertEqual(plan[0]["still_kind"], "main")

    def test_chunked_splits_balanced(self):
        plan = ep._clip_chunk_plan(_scene(10.0), strategy="chunked",
                                   chunk_seconds=5.0)
        self.assertEqual(len(plan), 2)
        self.assertAlmostEqual(sum(c["duration"] for c in plan), 10.0)
        self.assertEqual(plan[1]["angle"], "close-up")
        self.assertEqual(plan[1]["still_kind"], "closeup")
        self.assertIn("close-up", plan[1]["prompt_extra"])

    def test_chunked_no_cast_uses_angled_not_closeup(self):
        plan = ep._clip_chunk_plan(_scene(10.0, cast=False),
                                   strategy="chunked", chunk_seconds=5.0)
        self.assertEqual(plan[1]["still_kind"], "angled")
        self.assertIn(plan[1]["side"], ("left", "right"))
        self.assertIn("three-quarter", plan[1]["prompt_extra"])

    def test_limited_holds_odd_chunks(self):
        plan = ep._clip_chunk_plan(_scene(10.0), strategy="limited",
                                   chunk_seconds=3.0)
        self.assertEqual([c["kind"] for c in plan], ["gen", "hold", "gen"])
        self.assertEqual(plan[2]["still_kind"], "angled")

    def test_short_slot_stays_single(self):
        plan = ep._clip_chunk_plan(_scene(4.0), strategy="chunked",
                                   chunk_seconds=5.0)
        self.assertEqual(len(plan), 1)

    def test_frames_on_h3_grid(self):
        plan = ep._clip_chunk_plan(_scene(10.0), strategy="chunked",
                                   chunk_seconds=5.0)
        for c in plan:
            self.assertEqual(c["frames"] % 17, 5)
        self.assertEqual(plan[0]["frames"], 124)

    def test_unknown_strategy_normalizes_to_chunked(self):
        with mock.patch.dict(ep.CONFIG, {"clip_strategy": "bogus"}):
            self.assertEqual(ep._clip_strategy(), "chunked")
        with mock.patch.dict(ep.CONFIG, {"clip_strategy": "limited"}):
            self.assertEqual(ep._clip_strategy(), "limited")


class ChunkSignatureTests(_CapPatch, unittest.TestCase):
    def test_signature_tracks_still_content(self):
        plan = ep._clip_chunk_plan(_scene(10.0), strategy="chunked",
                                   chunk_seconds=5.0)
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a.png"
            b = Path(td) / "b.png"
            a.write_bytes(b"aaa")
            b.write_bytes(b"bbb")
            s1 = ep._chunk_plan_signature(plan, [a, a])
            s2 = ep._chunk_plan_signature(plan, [a, b])
            self.assertIsNotNone(s1)
            self.assertNotEqual(s1, s2)
            self.assertEqual(s1, ep._chunk_plan_signature(plan, [a, a]))

    def test_single_chunk_signature_is_none(self):
        plan = ep._clip_chunk_plan(_scene(10.0), strategy="native")
        self.assertIsNone(ep._chunk_plan_signature(plan, [None]))


class ChunkStillCopyTests(_CapPatch, unittest.TestCase):
    def test_closeup_copy_uses_companion_family(self):
        plan = ep._clip_chunk_plan(_scene(10.0), strategy="chunked",
                                   chunk_seconds=5.0)
        copy, suffix = ep._chunk_still_copy(_scene(10.0), plan[1])
        self.assertEqual(suffix, "c")
        self.assertEqual(copy["shot_size"], "close-up")

    def test_angled_copy_gets_own_suffix(self):
        plan = ep._clip_chunk_plan(_scene(10.0), strategy="limited",
                                   chunk_seconds=3.0)
        copy, suffix = ep._chunk_still_copy(_scene(10.0), plan[2])
        self.assertEqual(suffix, "k2")
        self.assertIn("three-quarter", copy["image_prompt"])


class HoldChunkTests(unittest.TestCase):
    def test_hold_chunk_renders_timed_mp4(self):
        ff = ep.CONFIG.get("ffmpeg") or shutil.which("ffmpeg")
        if not ff or not Path(ff).exists() and not shutil.which(str(ff)):
            self.skipTest("ffmpeg not available")
        with tempfile.TemporaryDirectory() as td:
            still = Path(td) / "still.png"
            r = subprocess.run(
                [str(ff), "-y", "-f", "lavfi", "-i",
                 "color=c=red:s=320x240:d=0.1", "-frames:v", "1", str(still)],
                capture_output=True, timeout=60)
            if r.returncode != 0:
                self.skipTest("ffmpeg lavfi unavailable")
            out = Path(td) / "hold.mp4"
            ok = ep._render_hold_chunk(still, 1.0, 24, 320, 240, out,
                                       zoom_in=True)
            self.assertTrue(ok)
            dur = ep.video_fps_duration(out)[1]
            self.assertTrue(0.7 <= dur <= 1.4, f"hold duration {dur}")


if __name__ == "__main__":
    unittest.main()
