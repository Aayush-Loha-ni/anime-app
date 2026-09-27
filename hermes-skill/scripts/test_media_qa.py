import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

import episode_producer as ep


class MediaQATests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = dict(ep.CONFIG, output_dir=str(self.root / "videos"),
                           images_dir=str(self.root / "images"), music_dir=str(self.root / "music"),
                           hook_enabled=False, subtitles=False, fps=24, voice_speed=1.5,
                           voice_speeds={"test_character": 0.8}, qa_auto_editor=False)
        for folder in ("videos", "images", "voice", "music", "_temp"):
            (self.root / folder).mkdir()
        for name, value in (("ROOT", self.root), ("CONFIG", self.config), ("_LAST_ASSEMBLY", {})):
            p = patch.object(ep, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.audio = self.root / "voice" / "ch001_s01.wav"
        self.samples = (np.random.default_rng(7).normal(0, 0.05, 32000)).astype(np.float32)
        with wave.open(str(self.audio), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes((self.samples * 32767).astype("<i2").tobytes())

    def test_natural_wav_duration_not_divided_by_speed(self):
        def probe(cmd, **kwargs):
            with wave.open(cmd[-1], "rb") as f:
                return Mock(returncode=0, stdout=str(f.getnframes() / f.getframerate()))
        scenes = [{"characters": ["test character"]}, {}]
        with patch.object(ep.subprocess, "run", side_effect=probe):
            durations = ep.compute_scene_durations(scenes, [self.audio, self.audio])
        self.assertEqual(durations, [65 / 24, 65 / 24])
        for s in scenes:
            self.assertGreaterEqual(s["_dur"], s["_lead"] + 2)
            self.assertAlmostEqual(s["_dur"] - s["_lead"] - 2, s["_lead"], delta=0.01)

    def fake_encode(self, cmd, **kwargs):
        self.assertFalse(any("atempo" in str(arg) for arg in cmd))
        if cmd[0] == "ffprobe":
            if "-show_streams" in cmd:
                w, h = ep.get_output_dims()
                return Mock(returncode=0, stdout=json.dumps({"streams": [
                    {"codec_type": "video", "duration": "3", "avg_frame_rate": "24/1",
                     "width": w, "height": h},
                    {"codec_type": "audio", "duration": "3", "channels": 2}]}))
            return Mock(returncode=0, stdout="2" if "stream=channels" in cmd else "3")
        af = " ".join(str(a) for a in cmd)
        if "loudnorm" in af and "print_format=json" in af:
            return Mock(returncode=0, stdout="",
                        stderr='{"input_i": "-16.0", "input_tp": "-3.0",'
                               ' "input_lra": "7.0", "input_thresh": "-26.0",'
                               ' "target_offset": "0.0"}')
        if "loudnorm" in af and "measured_I" in af:
            out = Path(cmd[-1])
            out.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(out), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                wf.writeframes((np.zeros(44100, dtype="<i2")).tobytes())
            return Mock(returncode=0, stdout=b"", stderr=b"")
        if cmd[-1] == "-":
            return Mock(returncode=0, stdout=self.samples.tobytes(), stderr="")
        Path(cmd[-1]).write_bytes(b"new candidate")
        return Mock(returncode=0, stdout=b"", stderr=b"")

    def test_invalid_config_value_clamped_not_inherited(self):
        # _validate_config class: a bad value must clamp to its own
        # range, not inherit the previous schema key's coerced value
        # (stale `coerced`) or raise UnboundLocalError on first key.
        cfg = {"fps": "bad", "voice_speed": "fast"}
        ep._validate_config(cfg)
        self.assertEqual(cfg["fps"], 8)
        self.assertEqual(cfg["voice_speed"], 0.5)

    def test_rotate_versions_keeps_two_generations(self):
        # preserve path (used by _promote_media): current->v1, old v1->v2.
        # Old order archived first then shifted, so v1 never survived.
        out = self.root / "videos" / "ch001_youtube.mp4"
        out.write_bytes(b"new")
        (self.root / "videos" / "ch001_youtube.v1.mp4").write_bytes(b"old")
        ep.rotate_versions(out, preserve_current=True)
        self.assertEqual(out.read_bytes(), b"new")
        self.assertEqual((self.root / "videos" / "ch001_youtube.v1.mp4").read_bytes(), b"new")
        self.assertEqual((self.root / "videos" / "ch001_youtube.v2.mp4").read_bytes(), b"old")

    def test_av_sync_tolerates_rounded_timeline_edge(self):
        # Scene-25 class: 2-dp _cap_dur end exceeds the mix by ~2ms with
        # zero A/V error. Full-precision _dur + tol must pass, not crash.
        sr = 16000
        dur, lead, vlen = 2.041666666666667, 0.2, 1.5
        rng = np.random.default_rng(25)
        voice = rng.normal(0, 0.3, int(vlen * sr)).astype(np.float64)
        mix = np.zeros(int((dur - 0.004) * sr))
        mix[int(lead * sr):int(lead * sr) + len(voice)] += voice
        vw = self.root / "s25.wav"
        mw = self.root / "mix25.wav"
        for p, s in ((vw, voice), (mw, mix)):
            with wave.open(str(p), "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(sr)
                f.writeframes((np.clip(s, -1, 1) * 32767).astype("<i2").tobytes())
        scene = {"scene_number": 25, "_cap_start": 0.0, "_cap_dur": 2.04,
                 "_dur": dur, "_lead": lead}
        res = ep.qa_av_sync(mw, [scene], [vw])
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["violations"], [])

    def test_assembly_qa_failure_preserves_deliverable_and_versions(self):
        output = self.root / "videos" / "ch001_youtube.mp4"
        output.write_bytes(b"good")
        version = output.with_name("ch001_youtube.v1.mp4")
        version.write_bytes(b"older")
        clip = self.root / "clip.mp4"
        clip.write_bytes(b"clip")
        with patch.object(ep.subprocess, "run", side_effect=self.fake_encode), \
                patch.object(ep, "qa_av_sync", return_value={"passed": False, "violations": [[1, "tail"]],
                                                            "skipped": [], "errors": [], "checked": [1]}), \
                patch.object(ep, "qa_auto_editor", return_value=[]):
            with self.assertRaises(RuntimeError):
                ep.assemble_video_v2([clip], [{"_dur": 3, "_lead": 0.35}], [self.audio], 1, None)
        self.assertEqual(output.read_bytes(), b"good")
        self.assertEqual(version.read_bytes(), b"older")
        self.assertEqual(list(output.parent.glob("*.candidate.mp4")), [])

    def test_echo_frames_cover_scene_slot(self):
        def echo(cmd, **kwargs):
            self.assertFalse(any(arg == "5000" for arg in cmd), "echo frames must be capped at service max")
            self.assertFalse(any("adelay=0" in str(arg) for arg in cmd))
            self.assertFalse(any("adelay" in str(arg) for arg in cmd), "lead padding must already be in the staged wav")
            self.assertFalse(any("stream_loop" in str(arg) for arg in cmd))
            return self.fake_encode(cmd, **kwargs)
        scene = {"_dur": 4.5, "_lead": 0.4, "characters": ["a"], "narration": "hello"}
        self.assertEqual(ep._echo_frames(scene), 108)
        self.assertEqual(ep._echo_frames({**scene, "_dur": 500}), 5000)
        self.assertEqual(ep._echo_frames({**scene, "_dur": 0.1}), 12)
        with patch.object(ep, "http_post_json", return_value={"prompt_id": "p"}), \
                patch.object(ep, "http_get", return_value={"p": {"outputs": {"6": {"images": [{"filename": "e.png"}]}}}}), \
                patch.object(ep, "find_comfy_file", return_value=self.root / "e.png"), \
                patch.object(ep, "frames_to_clip", side_effect=lambda src, dst, **kw: True), \
                patch.object(ep, "stage_comfy_input", side_effect=lambda p: str(p)), \
                patch.object(ep.subprocess, "run", side_effect=echo):
            self.assertTrue(ep.generate_echomimic_clip("still.png", "voice.wav", scene, 1))

    def test_rebuild_job_reaches_locked_entry(self):
        path = Path(ep.__file__).parents[2] / "_jobs" / "rebuild_nohook.py"
        spec = importlib.util.spec_from_file_location("rebuild_nohook", path)
        job = importlib.util.module_from_spec(spec)
        with patch.object(ep, "produce_episode") as produce:
            spec.loader.exec_module(job)
            produce.assert_not_called()
        with patch.object(ep, "_render_ownership", side_effect=RuntimeError("locked")), \
                patch.object(ep, "ensure_services") as services:
            with self.assertRaisesRegex(RuntimeError, "locked"):
                job.main(["1"])
            services.assert_not_called()

    def test_stop_prevents_publish(self):
        output = self.root / "videos" / "episode.mp4"
        output.write_bytes(b"last good")
        final = self.root / "_temp" / "assembled.mp4"
        final.write_bytes(b"cancelled")
        with patch.object(ep, "should_stop", return_value=True), \
                patch.object(ep, "qa_true_peak", return_value={"passed": True, "peak_dbtp": -3}), \
                patch.object(ep, "qa_av_sync", return_value={"passed": True, "checked": [1]}), \
                patch.object(ep, "qa_auto_editor", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "[Cc]ancel"):
                ep._promote_media(final, output, [{"_dur": 3}], [self.audio])
        self.assertEqual(output.read_bytes(), b"last good")
        self.assertFalse(output.with_name("episode.v1.mp4").exists())
    def test_full_assembly_success_promotes_deliverable(self):
        still = self.root / "images" / "st.png"
        subprocess.run([self.config["ffmpeg"], "-y", "-v", "error", "-f", "lavfi",
                        "-i", "testsrc2=size=320x180:rate=1", "-frames:v", "1", str(still)],
                       check=True, timeout=30)
        clip = self.root / "images" / "ch001_wan01.mp4"
        with patch.object(ep, "qa_auto_editor", return_value=None):
            self.assertTrue(ep.create_cinematic_shot(still, clip, duration=1.0))
            out = ep.assemble_video_v2(
                [clip, clip], [{"_dur": 3.0, "_lead": 0.35, "scene_number": n,
                                "narration": "line", "characters": []} for n in (1, 2)],
                [self.audio, self.audio], 1, None)
        self.assertTrue(out and Path(out).is_file())
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                "format=duration:stream=codec_name", "-of", "csv=p=0", str(out)],
                               capture_output=True, text=True, timeout=60)
        self.assertEqual(probe.returncode, 0)
        lines = probe.stdout.strip().splitlines()
        self.assertIn("h264", [line.split(",")[0] for line in lines])
        self.assertIn("aac", [line.split(",")[0] for line in lines])
        durations = [float(line) for line in lines if line.replace(".", "").isdigit()]
        self.assertTrue(durations)
        self.assertAlmostEqual(durations[-1], 6.0, delta=0.1)
        self.assertEqual(self.root / "videos" / "ch001_youtube.mp4", Path(out))
        self.assertTrue(ep._LAST_ASSEMBLY.get("promoted"))
        self.assertTrue(ep._LAST_ASSEMBLY["true_peak"]["passed"])
        self.assertTrue(ep._LAST_ASSEMBLY["qa_av_sync"]["passed"])
        self.assertEqual(ep._LAST_ASSEMBLY["qa_auto_editor"], "skipped")


if __name__ == "__main__":
    unittest.main()
