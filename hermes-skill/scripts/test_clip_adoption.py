#!/usr/bin/env python3
"""Phase-4 cached-clip adoption decision (_adopt_cached_clip seam).

Real tiny mp4s via ffmpeg lavfi; no GPU. The sidecar is written by the
same code path production uses, so validity checks run end to end.
"""

import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import episode_producer as ep


def _ffmpeg():
    ff = ep.CONFIG.get("ffmpeg") or shutil.which("ffmpeg")
    if ff and (Path(str(ff)).exists() or shutil.which(str(ff))):
        return str(ff)
    return None


class AdoptCachedClipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ff = _ffmpeg()
        if not cls.ff:
            raise unittest.SkipTest("ffmpeg not available")

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.dir = Path(self.td.name)
        self.still = self.dir / "s01.png"
        r = subprocess.run(
            [self.ff, "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64:d=0.1",
             "-frames:v", "1", str(self.still)],
            capture_output=True, timeout=60)
        if r.returncode != 0:
            self.skipTest("ffmpeg lavfi unavailable")
        self.clip = self.dir / "ch001_h301.mp4"
        r = subprocess.run(
            [self.ff, "-y", "-f", "lavfi", "-i",
             "color=c=blue:s=320x240:r=24:d=2", "-c:v", "libx264",
             "-preset", "veryfast", "-pix_fmt", "yuv420p", str(self.clip)],
            capture_output=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr.decode("utf-8", "replace")[-300:])
        self.scene = {"scene_number": 1, "characters": [], "_dur": 2.0,
                      "image_prompt": "a test scene"}
        ep._write_h3_cache_sidecar(self.clip, self.scene,
                                   still_path=self.still, relay=False,
                                   plan_sig=None)

    def tearDown(self):
        self.td.cleanup()

    def _adopt(self, **kw):
        args = dict(scene=self.scene, scene_num=1,
                    existing_video=[self.clip], still_path=self.still,
                    relay=False, plan_sig=None, want_sec=2.0)
        args.update(kw)
        return ep._adopt_cached_clip(**args)

    def test_valid_cache_adopts(self):
        adopt, fallback = self._adopt()
        self.assertEqual(adopt, self.clip)
        self.assertIsNone(fallback)

    def test_missing_sidecar_keeps_fallback(self):
        ep._h3_cache_sidecar_path(self.clip).unlink()
        adopt, fallback = self._adopt()
        self.assertIsNone(adopt)
        self.assertEqual(fallback, self.clip)
        self.assertTrue(self.clip.exists())  # kept, not deleted

    def test_plan_mismatch_keeps_fallback(self):
        adopt, fallback = self._adopt(plan_sig="abc123")
        self.assertIsNone(adopt)
        self.assertEqual(fallback, self.clip)

    def test_too_short_keeps_fallback(self):
        adopt, fallback = self._adopt(want_sec=10.0)
        self.assertIsNone(adopt)
        self.assertEqual(fallback, self.clip)

    def test_newer_still_keeps_fallback(self):
        future = time.time() + 10
        os.utime(self.still, (future, future))
        adopt, fallback = self._adopt()
        self.assertIsNone(adopt)
        self.assertEqual(fallback, self.clip)

    def test_corrupt_clip_deleted_no_fallback(self):
        self.clip.write_bytes(b"not an mp4 at all")
        adopt, fallback = self._adopt()
        self.assertIsNone(adopt)
        self.assertIsNone(fallback)
        self.assertFalse(self.clip.exists())

    def test_no_existing(self):
        adopt, fallback = ep._adopt_cached_clip(
            self.scene, 1, [], self.still, False, None, 2.0)
        self.assertIsNone(adopt)
        self.assertIsNone(fallback)


if __name__ == "__main__":
    unittest.main()
