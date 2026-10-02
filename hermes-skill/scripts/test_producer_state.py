import io
import json
import wave
import multiprocessing
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import episode_producer as ep


TEMP_ROOT = Path(tempfile.gettempdir())


def attempt_lock(root, queue):
    ep.ROOT = Path(root)
    try:
        with ep._render_ownership():
            queue.put(True)
    except (OSError, RuntimeError):
        queue.put(False)


class ProducerStateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=TEMP_ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = dict(ep.CONFIG)
        for key, folder in (("images_dir", "images"), ("output_dir", "videos"),
                            ("chapters_dir", "chapters"), ("scenes_dir", "scenes")):
            path = self.root / folder
            path.mkdir()
            self.config[key] = str(path)
        for folder in ("voice", "_temp", "cosy-server"):
            (self.root / folder).mkdir()
        self.ref = self.root / "reference.wav"
        self.ref.write_bytes(b"reference one")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes(b"\x00\x04" * 16000)
        self.mock_wav = buf.getvalue()
        (self.root / "cosy-server" / "ref.json").write_text(
            json.dumps({"wav": str(self.ref), "text": "reference words"}), encoding="utf-8")
        for name, value in (("ROOT", self.root), ("CONFIG", self.config),
                            ("LIVE_PROGRESS", self.root / "progress_live.json"),
                            ("STOP_FILE", self.root / "stop.requested"),
                            ("RENDER_PID", self.root / "render.pid")):
            patcher = patch.object(ep, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in ("_keep_awake_on", "_keep_awake_off"):
            patcher = patch.object(ep, name)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_tts_speed_and_reference_content_invalidate_cache(self):
        output = self.root / "voice" / "ch001_s01.wav"
        response = Mock(status_code=200, content=self.mock_wav)
        with patch("requests.post", return_value=response) as post, \
                patch.object(ep, "check_tts_server", return_value=True), \
                patch.object(ep.subprocess, "run", return_value=Mock(returncode=1)):
            self.assertTrue(ep.generate_tts("Spoken words", output))
            self.assertEqual(output.read_bytes(), self.mock_wav)
            self.assertEqual(output.with_suffix(".txt").read_text(), "Spoken words")
            self.assertTrue(ep.generate_tts("Spoken words", output))
            self.assertEqual(post.call_count, 1)
            self.config["voice_speed"] = 1.25
            self.assertTrue(ep.generate_tts("Spoken words", output))
            self.assertEqual(post.call_count, 2)
            self.assertEqual(post.call_args.kwargs["json"]["speed"], 1.25)
            self.ref.write_bytes(b"reference two")
            self.assertTrue(ep.generate_tts("Spoken words", output))
            self.assertEqual(post.call_count, 3)

    def test_tts_health_accepts_reference_path(self):
        health = {"status": "ok", "loaded": True,
                  "reference": str(self.root / "voice_user" / "rec.m4a")}
        with patch.object(ep, "http_get", return_value=health):
            self.assertTrue(ep.check_tts_server())
            self.assertTrue(ep.check_tts_server())
        with patch.object(ep, "http_get",
                          return_value={"status": "ok", "loaded": False}):
            self.assertFalse(ep.check_tts_server())

    def test_lock_excludes_threads_and_processes(self):
        results = []
        def contender():
            try:
                with ep._render_ownership():
                    results.append(True)
            except (OSError, RuntimeError):
                results.append(False)
        ctx = multiprocessing.get_context("spawn")
        queue = ctx.Queue()
        self.addCleanup(queue.close)
        with ep._render_ownership():
            thread = threading.Thread(target=contender)
            thread.start()
            thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(results, [False])
            process = ctx.Process(target=attempt_lock, args=(str(self.root), queue))
            process.start()
            process.join(15)
            if process.is_alive():
                process.terminate()
                process.join()
                self.fail("lock contender hung")
            self.assertEqual(process.exitcode, 0)
            self.assertFalse(queue.get(timeout=2))
            self.assertEqual((self.root / "render.lock").read_text(), str(os.getpid()))
        with ep._render_ownership():
            pass
        self.assertTrue((self.root / "render.lock").exists())

    def test_stop_at_entry_is_not_cleared(self):
        ep.STOP_FILE.touch()
        with patch.object(ep, "ensure_services") as services, \
                patch.object(ep, "_produce_inner") as inner:
            self.assertIsNone(ep.produce_episode(1))
        services.assert_not_called()
        inner.assert_not_called()
        self.assertTrue(ep.STOP_FILE.exists())
        self.assertIsNone(ep._PROGRESS_OWNER)


    def test_progress_monitoring_cannot_write_without_ownership(self):
        monitoring = threading.Thread(target=ep.log, args=("poll",))
        monitoring.start()
        monitoring.join(5)
        self.assertFalse(monitoring.is_alive())
        self.assertFalse(ep.LIVE_PROGRESS.exists())
        with ep._render_ownership():
            ep._PROGRESS_OWNER = (os.getpid(), threading.get_ident())
            ep.log("owned")
            self.assertTrue(ep.LIVE_PROGRESS.exists())
            stamp = json.loads(ep.LIVE_PROGRESS.read_text(encoding="utf-8"))
            self.assertIn("owned", stamp["log"][0])
            ep.set_progress("images", 1, 4, "Scene 2")
            stamp = json.loads(ep.LIVE_PROGRESS.read_text(encoding="utf-8"))
            self.assertEqual(stamp["phase"], "images")
            self.assertGreater(stamp["heartbeat"], 0)
            leftovers = list(ep.LIVE_PROGRESS.parent.glob("progress_live.json.*tmp"))
            self.assertEqual(leftovers, [])

    def test_redo_pinned_scene_refused_and_cache_kept(self):
        still = self.root / "images" / "ch001_s02_a.png"
        still.write_bytes(b"pinned frame")
        (self.root / "pinned.json").write_text(
            json.dumps({"ch001": {"2": {"still": str(still), "note": "keep"}}}),
            encoding="utf-8")
        scenes = [{"scene_number": 1}, {"scene_number": 2}]
        with self.assertRaises(ValueError):
            ep._invalidate_scene(1, 2, scenes, ep._chapter_pins(1))
        self.assertTrue(still.exists())
        with patch.object(ep, "produce_episode") as produce:
            ep.redo_scene(1, 2)
        produce.assert_called_once_with(1, redo_scene_num=2)

    def test_redo_unpinned_scene_invalidates_only_that_scene(self):
        images = self.root / "images"
        (images / "ch001_s02_a.png").write_bytes(b"old still")
        (images / "ch001_s03_a.png").write_bytes(b"other still")
        (self.root / "voice" / "ch001_s02.wav").write_bytes(b"old voice")
        scenes = [{"scene_number": 1}, {"scene_number": 2}, {"scene_number": 3}]
        ep._invalidate_scene(1, 2, scenes, {})
        self.assertFalse((images / "ch001_s02_a.png").exists())
        self.assertFalse((self.root / "voice" / "ch001_s02.wav").exists())
        self.assertTrue((images / "ch001_s03_a.png").exists())

    def test_fresh_run_preserves_pinned_and_final_videos(self):
        images = self.root / "images"
        pinned = images / "ch001_s02_a.png"
        pinned.write_bytes(b"pinned")
        unpinned = images / "ch001_s03_a.png"
        unpinned.write_bytes(b"unpinned")
        final = self.root / "videos" / "ch001_youtube.mp4"
        final.write_bytes(b"last good episode")
        versioned = self.root / "videos" / "ch001_youtube.v1.mp4"
        versioned.write_bytes(b"versioned")
        (self.root / "pinned.json").write_text(
            json.dumps({"ch001": {"2": {"still": str(pinned), "note": "keep"}}}),
            encoding="utf-8")
        with patch.object(ep, "_PROGRESS_OWNER", (os.getpid(), threading.get_ident())):
            ep.clean_chapter(1)
        self.assertTrue(pinned.exists())
        self.assertFalse(unpinned.exists())
        self.assertTrue(final.exists())
        self.assertTrue(versioned.exists())

    def test_comfy_argv_rebuilds_relative_main_py(self):
        # restart_comfyui() relaunches ComfyUI from the live process's own
        # command line. Comfy-Desktop launches it as a RELATIVE "main.py", so
        # the cwd has to be recovered or the relaunch dies on a missing file.
        # base = dirname(dirname(exe)), and the real install is <base>/ComfyUI.
        install = self.root / "installs" / "Sinner's World"
        comfy = install / "ComfyUI"
        comfy.mkdir(parents=True)
        (comfy / "main.py").write_text("#", encoding="utf-8")
        exe = install / "standalone-env" / "python.exe"
        exe.parent.mkdir(parents=True)
        exe.write_text("", encoding="utf-8")
        cmd = f'"{exe}" main.py --port 8188 --input-directory C:\\out'
        argv, cwd = ep._comfy_argv(cmd)
        self.assertIsNotNone(argv, "relative main.py must resolve a cwd")
        self.assertEqual(argv[0], str(exe))
        self.assertIn("--port", argv)
        self.assertEqual(argv[-1], "C:\\out")
        self.assertEqual(Path(cwd), comfy)
        # Absolute main.py needs no cwd recovery.
        argv2, cwd2 = ep._comfy_argv(f'"{exe}" {comfy / "main.py"} --port 8188')
        self.assertIsNotNone(argv2)
        self.assertIsNone(cwd2)

    def test_comfy_argv_refuses_unresolvable_path(self):
        # Never relaunch into a directory that does not exist.
        argv, cwd = ep._comfy_argv(
            '"C:\\nope\\env\\python.exe" main.py --port 8188')
        self.assertIsNone(argv)
        self.assertIsNone(cwd)

    def test_tts_fingerprint_keys_the_trim_chain(self):
        # The trim used to live outside the cache key, so changing it produced
        # different bytes from identical inputs while every cached wav still
        # read as valid -- the stale-audio bug the x_vector key already taught.
        fp = ep._tts_fingerprint("hello", 1.0)
        self.assertIn("trim", fp)
        self.assertTrue(fp["x_vector_only"])

    def test_fresh_run_invalidates_tts_cache_on_config_change(self):
        output = self.root / "voice" / "ch001_s01.wav"
        response = Mock(status_code=200, content=self.mock_wav)
        with patch("requests.post", return_value=response) as post, \
                patch.object(ep, "check_tts_server", return_value=True), \
                patch.object(ep.subprocess, "run", return_value=Mock(returncode=1)):
            ep.generate_tts("Spoken words", output)
            ep.generate_tts("Different words", output)
            self.assertEqual(post.call_count, 2)
            self.assertEqual(output.with_suffix(".txt").read_text(), "Different words")

    def test_assembly_failure_preserves_last_good_deliverable(self):
        final = self.root / "videos" / "ch001_youtube.mp4"
        final.write_bytes(b"current episode")
        with patch.object(ep, "_PROGRESS_OWNER", (os.getpid(), threading.get_ident())), \
                patch.object(ep, "log"):
            ep._save_last_good(final)
        backup = self.root / "last_good" / "ch001_youtube.mp4"
        self.assertTrue(backup.is_file())
        self.assertEqual(backup.read_bytes(), b"current episode")
        self.assertTrue(final.exists())

    def test_echo_fingerprint_invalidates_on_audio_change(self):
        aud = self.root / "voice" / "ch001_s01.wav"
        aud.write_bytes(b"voice take one")
        still = self.root / "images" / "ch001_s01_c.png"
        still.write_bytes(b"face still")
        echo = self.root / "images" / "ch001_echo01.mp4"
        echo.write_bytes(b"lips")
        fingerprint = {"text": "spoken", "audio": ep._file_fingerprint(aud)}
        echo.with_suffix(".cache.json").write_text(json.dumps(fingerprint), encoding="utf-8")
        self.assertTrue(ep._cache_matches(echo, dict(fingerprint, text="spoken")))
        self.assertFalse(ep._cache_matches(echo, dict(fingerprint, text="revised")))
        changed = self.root / "voice" / "ch001_s01.wav"
        changed.write_bytes(b"voice take two")
        self.assertFalse(ep._cache_matches(echo, dict(fingerprint, audio=ep._file_fingerprint(changed))))


    def test_produce_episode_lifecycle_and_error_recovery(self):
        output = self.root / "videos" / "ch001_youtube.mp4"
        with patch.object(ep, "ensure_services", return_value=(True, {})), \
                patch.object(ep, "_produce_inner") as inner:
            inner.return_value = output
            self.assertEqual(ep.produce_episode(1), output)
            self.assertTrue((self.root / "render.lock").read_text() == "")
            self.assertIsNone(ep._PROGRESS_OWNER)
            self.assertEqual(ep._RUN_T0["t"], 0.0)
            self.assertEqual(ep._PHASE_T0, {})
            inner.assert_called_once_with(1, preserve=False, redo_scene_num=None)
            inner.side_effect = RuntimeError("boom")
            with self.assertRaises(RuntimeError):
                ep.produce_episode(1)
            self.assertEqual(inner.call_count, 2)
        self.assertFalse(ep._run_lock_held())
        self.assertFalse(ep.RENDER_PID.exists())
        self.assertTrue(ep.LIVE_PROGRESS.exists())
        self.assertEqual(json.loads(ep.LIVE_PROGRESS.read_text(encoding="utf-8"))["phase"], "error")

    def test_preflight_failure_loses_no_cache(self):
        (self.root / "chapters" / "ch001.txt").write_text("story", encoding="utf-8")
        still = self.root / "images" / "ch001_s01_a.png"
        still.write_bytes(b"cached frame")
        with patch.object(ep, "ensure_services", return_value=(True, {})), \
                patch.object(ep, "preflight", return_value=False), \
                patch.object(ep, "clean_chapter") as clean:
            self.assertIsNone(ep.produce_episode(1))
        clean.assert_not_called()
        self.assertTrue(still.exists())


    def test_closeup_prompt_bans_torso_and_face_locks(self):
        scene = {"scene_number": 1, "shot_size": "close-up",
                 "image_prompt": "edvyn in street", "characters": ["edvyn_crael"],
                 "negative_prompt": "", "narration": "he steps forward",
                 "dialogue": "", "stages": [], "pose": ""}
        captured = {}

        def fake_post(url, payload, timeout=None):
            captured["wf"] = payload["prompt"]
            raise RuntimeError("capture-only")

        with patch.object(ep, "http_post_json", side_effect=fake_post), \
                patch.object(ep, "props_for_scene", return_value=[]), \
                patch.object(ep, "pose_for_scene", return_value=""):
            try:
                ep.generate_image(scene, 0, 1)
            except RuntimeError:
                pass

        pos = captured["wf"]["2"]["inputs"]["prompt"].lower()
        neg = captured["wf"]["2"]["inputs"]["negative_prompt"].lower()
        self.assertIn("face fills most of frame", pos)
        self.assertNotIn("upper body portrait", pos)
        self.assertIn("torso shot", neg)
        self.assertIn("waist-up crop", neg)

    def test_still_cache_sidecar_records_prompt_not_ownership(self):
        # The PNG is the artefact; the sidecar is only a note recording which
        # prompt produced it. A MISSING note must not condemn the image -- that
        # is what threw away 38 good stills and forced a full re-render.
        # But "unverified" must never be laundered into "verified": only a
        # caller that has DECIDED to use the file may write provenance.
        still = self.root / "images" / "ch001_s01_a.png"
        still.write_bytes(b"still")
        scene = {"image_prompt": "x", "shot_size": "close-up"}
        sidecar = still.with_suffix(".cache.json")

        # purge path: reusable, but no note is invented
        self.assertTrue(ep._still_cache_valid(still, scene))
        self.assertFalse(sidecar.exists(), "purge path must not write provenance")

        # use path: records what we decided to adopt
        self.assertTrue(ep._still_cache_valid(still, scene, adopt=True))
        self.assertTrue(sidecar.is_file())

        # a matching note validates...
        sidecar.write_text(json.dumps(ep._visual_fingerprint(scene, still_path=still)),
                           encoding="utf-8")
        self.assertTrue(ep._still_cache_valid(still, scene))
        # ...and a note recording a DIFFERENT prompt still invalidates
        sidecar.write_text(json.dumps({"image_prompt": "y"}), encoding="utf-8")
        self.assertFalse(ep._still_cache_valid(still, scene))
        self.assertIn("framing", ep._visual_fingerprint(scene))

    def test_still_cache_rejects_half_written_png(self):
        # An interrupted write leaves a 0-byte file. Adopting it would pin a
        # broken image forever behind a sidecar claiming provenance.
        still = self.root / "images" / "ch001_s01_a.png"
        still.parent.mkdir(parents=True, exist_ok=True)
        still.write_bytes(b"")
        scene = {"image_prompt": "x"}
        self.assertFalse(ep._still_cache_valid(still, scene, adopt=True))
        self.assertFalse(still.with_suffix(".cache.json").exists())


    def test_grade_clip_survives_one_odd_final_frame(self):
        # ch001 scene 9 burned two full H3 generations (~11 min) and was
        # discarded for a still-pan anyway, because the grader compared only
        # the first and last frame and the last frame happened to be dark.
        # One odd frame out of five must no longer convict a clip.
        import numpy as np
        from PIL import Image

        d = self.root / "frames"
        d.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(7)

        def frame(i, dark=False, drift=0):
            base = np.full((240, 320, 3), 200, dtype=np.uint8)
            base[60:180, 100:220] = 120# a stable "subject"
            base = np.clip(base.astype(np.int16) + rng.integers(-4, 4, base.shape)
                           + drift, 0, 255).astype(np.uint8)
            if dark:
                base = (base * 0.25).astype(np.uint8)   # simulates a settled tail
            Image.fromarray(base).save(d / f"g{i:02d}.png")
            return d / f"g{i:02d}.png"

        good = [frame(0), frame(1), frame(2), frame(3), frame(4, dark=True)]
        passed, why = ep.grade_clip(good)
        self.assertTrue(passed, f"good clip with one dark tail rejected: {why}")

        # A take that genuinely drifts must still fail.
        bad = [frame(10), frame(11, drift=30), frame(12, drift=90),
               frame(13, drift=150), frame(14, drift=200)]
        passed2, why2 = ep.grade_clip(bad)
        self.assertFalse(passed2, f"drifting clip passed: {why2}")


    def test_grade_clip_face_count_does_not_gate(self):
        # Measured on the real ch001 clips: _count_faces returns 0 on 4 of 5
        # frames of clips that are fine (h301, h311), and 1-on-frame-0 for
        # h302. One spurious detection therefore decided the verdict, which
        # rejected ch001 scene 9 and cost two H3 generations (~11 min) for a
        # good clip. The face count is recorded, never a gate; histogram and
        # sharpness still are.
        import numpy as np
        from PIL import Image
        import episode_producer as ep

        d = self.root / "gateframes"
        d.mkdir(parents=True, exist_ok=True)

        def mk(name, scale=1.0, shift=0):
            a = np.full((240, 320, 3), 200, dtype=np.uint8)
            a[60:180, 100:220] = 120
            a = np.clip(a.astype(np.int16) * scale + shift, 0, 255).astype(np.uint8)
            Image.fromarray(a).save(d / name)
            return d / name

        # detector reports 1 face on the first frame only. iter(callable), not
        # iter(list): the drift grade_clip below runs with the patch still
        # installed, and a spent iterator raises StopIteration, which
        # grade_clip swallows into "grader error" — so the assertion that a
        # drifting clip fails would pass for the wrong reason. Keep answering 0.
        fake_counts = iter([1, 0, 0, 0, 0])
        orig = ep._count_faces
        ep._count_faces = lambda p: next(fake_counts, 0)
        try:
            frames = [mk(f"f{i}.png") for i in range(5)]
            passed, why = ep.grade_clip(frames)
            self.assertTrue(passed, f"face count gated the clip: {why}")
            self.assertEqual(why, [])

            # a real continuity failure still fails
            drift = [mk("g0.png"), mk("g1.png", shift=20), mk("g2.png", shift=90),
                     mk("g3.png", shift=160), mk("g4.png", shift=220)]
            passed2, why2 = ep.grade_clip(drift)
            self.assertFalse(passed2, "genuinely drifting clip passed")
        finally:
            ep._count_faces = orig


    def test_grade_clip_rejects_blank_frames(self):
        # A frame with no image structure is a visible defect on its own and
        # must not be outvoted by four good frames. Continuity is a majority
        # property; a blank frame is not.
        import numpy as np
        from PIL import Image
        d = self.root / "blank"
        d.mkdir(parents=True, exist_ok=True)

        def mk(name, structure=True):
            a = np.full((240, 320, 3), 200, dtype=np.uint8)
            if structure:
                a[60:180, 100:220] = 120
                a[90:150, 130:190] = 30
            Image.fromarray(a).save(d / name)
            return d / name

        good = [mk("g0.png"), mk("g1.png"), mk("g2.png"), mk("g3.png")]
        blanks = [mk("b0.png", structure=False), mk("b1.png", structure=False)]
        passed, why = ep.grade_clip(good + blanks)
        self.assertFalse(passed, f"half-blank clip accepted: {why}")
        self.assertTrue(any("blank" in r for r in why), why)

        # and a uniformly good clip still passes
        ok, why2 = ep.grade_clip([mk(f"c{i}.png") for i in range(5)])
        self.assertTrue(ok, why2)


if __name__ == "__main__":
    unittest.main()
