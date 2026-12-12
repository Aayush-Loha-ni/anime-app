#!/usr/bin/env python3
"""Endpoint-planned chunked clips (clip_strategy chunked/limited/native).

Pure planner + signature + the ffmpeg hold-chunk renderer. No GPU or
network: generation itself reuses generate_h3_clip unchanged.
"""

import inspect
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
        # Medium close-up, not tight: a face filling the frame drifts in
        # ~3s on H3, under the ~5s a chunk runs.
        self.assertEqual(plan[1]["angle"], "medium close-up")
        self.assertEqual(plan[1]["still_kind"], "medclose")
        self.assertIn("medium close-up", plan[1]["prompt_extra"])
        self.assertNotIn("tight", plan[1]["prompt_extra"])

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
        self.assertEqual(plan[2]["still_kind"], "insert")

    def test_rotation_never_repeats_tight_closeup(self):
        # 25s -> 5 chunks: main, medium-close, faceless insert,
        # three-quarter, wider front. No tight close-up anywhere: at
        # ~5s per chunk it outlives its ~3s drift-free window on H3.
        plan = ep._clip_chunk_plan(_scene(25.0), strategy="chunked",
                                   chunk_seconds=5.0)
        self.assertEqual([c["still_kind"] for c in plan],
                         ["main", "medclose", "insert", "angled", "main"])
        self.assertNotIn("closeup", [c["still_kind"] for c in plan])
        self.assertIn("no faces", plan[2]["prompt_extra"])

    def test_short_slot_stays_single(self):
        plan = ep._clip_chunk_plan(_scene(4.0), strategy="chunked",
                                   chunk_seconds=5.0)
        self.assertEqual(len(plan), 1)

    def test_chunked_uses_uncapped_slot_native_capped(self):
        # _CapPatch pins max_scene_clip_sec=12. Chunked plans must sum to
        # the raw 13.5s narration (the 12s cap guarded one long
        # generation; capping chunks made assembly loop the tail).
        # Native keeps the capped slot, as before.
        chunked = ep._clip_chunk_plan(_scene(13.5), strategy="chunked",
                                      chunk_seconds=5.0)
        self.assertAlmostEqual(sum(c["duration"] for c in chunked), 13.5)
        native = ep._clip_chunk_plan(_scene(13.5), strategy="native")
        self.assertAlmostEqual(native[0]["duration"], 12.0)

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


def _sent_scene(dur, sentences, num=1):
    word = " ".join(["word"] * 30)
    scene = _scene(dur, num=num)
    scene["narration"] = " ".join(f"{word}." for _ in range(sentences))
    return scene


class SentenceChunkTests(_CapPatch, unittest.TestCase):
    def test_cuts_at_sentence_boundaries_not_the_clock(self):
        # Three equal sentences over 12s: the old equal split cut at 6s
        # (mid-sentence-2); boundaries put chunk 1 after sentence 1 (~4s).
        plan = ep._clip_chunk_plan(_sent_scene(12.0, 3), strategy="chunked",
                                   chunk_seconds=5.0)
        self.assertEqual(len(plan), 2)
        self.assertAlmostEqual(plan[0]["duration"], 4.0, places=1)
        self.assertAlmostEqual(plan[1]["duration"], 8.0, places=1)
        self.assertAlmostEqual(sum(c["duration"] for c in plan), 12.0)

    def test_long_medclose_chunk_demotes_to_angled(self):
        # Sentence grouping stretches chunk 1 to 8s — past the measured
        # ~6s waist-up drift limit. It demotes to three-quarter (face
        # smaller/turned) instead of holding a medium close-up that long.
        plan = ep._clip_chunk_plan(_sent_scene(12.0, 3), strategy="chunked",
                                   chunk_seconds=5.0)
        self.assertEqual(plan[1]["still_kind"], "angled")
        self.assertAlmostEqual(plan[1]["duration"], 8.0, places=1)

    def test_single_sentence_falls_back_to_equal_split(self):
        # No internal boundary exists; the balanced split is unchanged.
        plan = ep._clip_chunk_plan(_sent_scene(10.0, 1), strategy="chunked",
                                   chunk_seconds=5.0)
        self.assertEqual([c["duration"] for c in plan], [5.0, 5.0])

    def test_no_text_falls_back_to_equal_split(self):
        plan = ep._clip_chunk_plan(_scene(10.0), strategy="chunked",
                                   chunk_seconds=5.0)
        self.assertEqual([c["duration"] for c in plan], [5.0, 5.0])

    def test_sentence_boundaries_off_restores_equal_split(self):
        with mock.patch.dict(ep.CONFIG, {"clip_sentence_boundaries": False}):
            plan = ep._clip_chunk_plan(_sent_scene(12.0, 3), strategy="chunked",
                                       chunk_seconds=5.0)
        self.assertEqual([c["duration"] for c in plan], [6.0, 6.0])

    def test_limited_still_holds_odd_sentence_chunks(self):
        plan = ep._clip_chunk_plan(_sent_scene(12.0, 3), strategy="limited",
                                   chunk_seconds=3.0)
        self.assertEqual([c["kind"] for c in plan], ["gen", "hold", "gen"])
        self.assertAlmostEqual(sum(c["duration"] for c in plan), 12.0)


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

    def test_signature_tracks_anchor_setting(self):
        # Anchoring changes what the generator sees, so flipping it must
        # retire cached chunked clips instead of adopting unanchored ones.
        plan = ep._clip_chunk_plan(_scene(10.0), strategy="chunked",
                                   chunk_seconds=5.0)
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a.png"
            a.write_bytes(b"aaa")
            on = ep._chunk_plan_signature(plan, [a, a])
            with mock.patch.dict(ep.CONFIG, {"h3_chunk_anchor": False}):
                off = ep._chunk_plan_signature(plan, [a, a])
            self.assertNotEqual(on, off)


class ChunkStillCopyTests(_CapPatch, unittest.TestCase):
    def test_medclose_copy_uses_own_family(self):
        plan = ep._clip_chunk_plan(_scene(10.0), strategy="chunked",
                                   chunk_seconds=5.0)
        copy, suffix = ep._chunk_still_copy(_scene(10.0), plan[1])
        self.assertEqual(suffix, "m1")
        self.assertEqual(copy["shot_size"], "medium")

    def test_insert_copy_is_faceless(self):
        plan = ep._clip_chunk_plan(_scene(15.0), strategy="chunked",
                                   chunk_seconds=5.0)
        copy, suffix = ep._chunk_still_copy(_scene(15.0), plan[2])
        self.assertEqual(suffix, "i2")
        self.assertEqual(copy["characters"], [])
        self.assertIn("no faces", copy["image_prompt"])
        self.assertIn("face", copy["negative_prompt"])

    def test_angled_copy_gets_own_suffix(self):
        plan = ep._clip_chunk_plan(_scene(20.0), strategy="chunked",
                                   chunk_seconds=5.0)
        copy, suffix = ep._chunk_still_copy(_scene(20.0), plan[3])
        self.assertEqual(suffix, "k3")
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


class ResolveChunkStillTests(_CapPatch, unittest.TestCase):
    def _plan1(self):
        return ep._clip_chunk_plan(_scene(10.0), strategy="chunked",
                                    chunk_seconds=5.0)[1]

    def test_pick_hit_skips_generation(self):
        sentinel = Path("picked.png")
        with mock.patch.object(ep, "_pick_cached_still",
                               return_value=sentinel), \
                mock.patch.object(ep, "generate_image") as gen:
            got = ep._resolve_chunk_still(_scene(10.0), 1, 1, Path("imgs"),
                                          self._plan1(), Path("main.png"))
        self.assertEqual(got, sentinel)
        gen.assert_not_called()

    def test_generation_failure_falls_back_to_main(self):
        with mock.patch.object(ep, "_pick_cached_still", return_value=None), \
                mock.patch.object(ep, "generate_image", return_value=None):
            got = ep._resolve_chunk_still(_scene(10.0), 1, 1, Path("imgs"),
                                          self._plan1(), Path("main.png"))
        self.assertEqual(got, Path("main.png"))

    def test_pick_exception_falls_back_to_generation(self):
        with mock.patch.object(ep, "_pick_cached_still",
                               side_effect=RuntimeError("glob boom")), \
                mock.patch.object(ep, "generate_image", return_value=None):
            got = ep._resolve_chunk_still(_scene(10.0), 1, 1, Path("imgs"),
                                          self._plan1(), Path("main.png"))
        self.assertEqual(got, Path("main.png"))


class ChunkRenderTests(unittest.TestCase):
    """_render_chunked_scene_clip with the video generator mocked out:
    real ffmpeg concat/decode, fake chunk files from lavfi."""

    def setUp(self):
        ff = ep.CONFIG.get("ffmpeg") or shutil.which("ffmpeg")
        if not ff or (not Path(str(ff)).exists()
                      and not shutil.which(str(ff))):
            self.skipTest("ffmpeg not available")
        self.ff = str(ff)
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.dir = Path(self.td.name)
        self.fakes, self.fake_map = [], {}
        for i in range(3):
            f = self.dir / f"fake{i}.mp4"
            r = subprocess.run(
                [self.ff, "-y", "-f", "lavfi", "-i",
                 "color=c=blue:s=320x240:r=24:d=2", "-c:v", "libx264",
                 "-preset", "veryfast", "-pix_fmt", "yuv420p", str(f)],
                capture_output=True, timeout=60)
            if r.returncode != 0:
                self.skipTest("ffmpeg lavfi unavailable")
            self.fakes.append(f)
            self.fake_map[f.name] = f
        self.stills = [self.dir / "a.png", self.dir / "b.png"]
        for s in self.stills:
            s.write_bytes(b"x")
        self.plan = [
            {"index": 0, "duration": 2.0, "frames": 48, "kind": "gen",
             "angle": "front", "still_kind": "main", "side": "",
             "prompt_extra": ""},
            {"index": 1, "duration": 2.0, "frames": 48, "kind": "gen",
             "angle": "close-up", "still_kind": "closeup", "side": "",
             "prompt_extra": "EXTRA"},
        ]
        self.scene = _scene(4.0)
        self.calls = []

    def _fake_gen(self, staged, scene, chapter_num, **kw):
        self.calls.append(kw)
        return f"fake{len(self.calls) - 1}.mp4"

    def _render(self, grade_side_effect=None, gen_side_effect=None):
        patches = [
            mock.patch.object(ep, "stage_comfy_input",
                              return_value="staged.png"),
            mock.patch.object(ep, "find_comfy_file",
                              side_effect=lambda n: self.fake_map.get(n)),
            mock.patch.object(ep, "still_drift", return_value=None),
        ]
        if gen_side_effect is not None:
            patches.append(mock.patch.object(
                ep, "generate_h3_clip", side_effect=gen_side_effect))
        else:
            patches.append(mock.patch.object(
                ep, "generate_h3_clip", side_effect=self._fake_gen))
        if grade_side_effect is not None:
            patches.append(mock.patch.object(
                ep, "grade_clip", side_effect=grade_side_effect))
        else:
            patches.append(mock.patch.object(
                ep, "grade_clip", return_value=(True, [])))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return ep._render_chunked_scene_clip(
            self.scene, 1, 1, self.dir / "tmp", self.stills, self.plan,
            relay0=None)

    def test_chunk_render_concats_and_threads_prompt_extra(self):
        out = self._render()
        self.assertIsNotNone(out)
        self.assertTrue(Path(out).exists())
        self.assertEqual(self.calls[1].get("prompt_extra"), "EXTRA")
        dur = ep.video_fps_duration(out)[1]
        self.assertTrue(3.7 <= dur <= 4.3, dur)

    def test_later_chunks_get_main_still_anchor(self):
        # Identity anchor: chunk 0 alone uses the relay slot; chunks >=1
        # get the scene's main still as <Picture 2> instead of nothing.
        out = self._render()
        self.assertIsNotNone(out)
        self.assertIsNone(self.calls[0].get("anchor_frame"))
        self.assertEqual(self.calls[1].get("anchor_frame"), self.stills[0])

    def test_anchor_off_passes_no_anchor(self):
        with mock.patch.dict(ep.CONFIG, {"h3_chunk_anchor": False}):
            out = self._render()
        self.assertIsNotNone(out)
        self.assertIsNone(self.calls[1].get("anchor_frame"))

    def test_insert_chunk_gets_no_anchor(self):
        # Inserts are faceless beats: feeding them the main-still face
        # anchor pulls a person into the prop shot. Angled chunks keep it.
        extra = self.dir / "c.png"
        extra.write_bytes(b"x")
        self.stills = self.stills + [extra]
        self.plan = [
            {"index": 0, "duration": 2.0, "frames": 48, "kind": "gen",
             "angle": "front", "still_kind": "main", "side": "",
             "prompt_extra": ""},
            {"index": 1, "duration": 2.0, "frames": 48, "kind": "gen",
             "angle": "insert", "still_kind": "insert", "side": "",
             "prompt_extra": ""},
            {"index": 2, "duration": 2.0, "frames": 48, "kind": "gen",
             "angle": "three-quarter", "still_kind": "angled",
             "side": "left", "prompt_extra": ""},
        ]
        out = self._render()
        self.assertIsNotNone(out)
        self.assertIsNone(self.calls[1].get("anchor_frame"))
        self.assertEqual(self.calls[2].get("anchor_frame"), self.stills[0])

    def test_chunk_render_grade_crash_returns_none_not_raise(self):
        out = self._render(grade_side_effect=RuntimeError("grade boom"))
        self.assertIsNone(out)

    def test_chunk_render_gen_failure_returns_none(self):
        out = self._render(gen_side_effect=Exception("boom"))
        self.assertIsNone(out)


class ChunkStillPlacementTests(unittest.TestCase):
    def test_chunk_stills_resolved_after_reroll_gates(self):
        # Regression: chunk stills were resolved BEFORE the black-still
        # and duplicate re-roll gates, pinning chunk 0 to a rejected
        # still file (the re-roll keeps the old file on disk).
        src = inspect.getsource(ep._produce_inner)
        chunk_idx = src.index("_chunk_stills_by_scene = {}")
        self.assertGreater(chunk_idx,
                           src.index("_still_black = find_black_stills"))
        self.assertGreater(chunk_idx,
                           src.index("_dupes = find_duplicate_stills"))


if __name__ == "__main__":
    unittest.main()
