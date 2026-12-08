"""Tests for voice.py. Run: cd anime_app && python -m unittest test_voice -v

A fake subprocess runner stands in for prep_ref.py / install_ref.py: it
writes the candidate wav / ref.json the real scripts would write, so no
real TTS, whisper, or GPU is involved. Ref validation uses the real
setup._ref_check against minimal tmp-root fixtures.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # anime_app/ on path

import voice

TRANSCRIPT = "hello fake voice transcript words"


def make_fake_runner(install_mode="ok", gate=None):
    """subprocess.run-shaped fake. install_mode: ok | badref | fail."""
    calls = []

    def runner(cmd, cwd=None, stdout=None, stderr=None, text=None, **kw):
        calls.append((list(cmd), cwd))
        if gate is not None:
            gate.wait(10)
        script = Path(cmd[1]).name
        out_stream = stdout if stdout is not None and hasattr(stdout, "write") else None

        def emit(s):
            if out_stream is not None:
                out_stream.write(s)

        if script == "prep_ref.py":
            out = Path(cmd[cmd.index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"fake-wav-bytes")
            emit(f"chosen window 0.00-10.00s\n  transcript: {TRANSCRIPT}\n")
            return subprocess.CompletedProcess(cmd, 0, stdout="")
        if script == "install_ref.py":
            if install_mode == "fail":
                emit("install boom\n")
                return subprocess.CompletedProcess(cmd, 3, stdout="")
            clip = Path(cmd[2])
            name = cmd[cmd.index("--name") + 1] if "--name" in cmd else "ref.wav"
            dest = Path(cwd) / name
            shutil.copyfile(clip, dest)
            ref = Path(cwd) / "ref.json"
            cfg = json.loads(ref.read_text(encoding="utf-8-sig")) \
                if ref.is_file() else {}
            if install_mode == "badref":
                cfg.update({"wav": str(Path(cwd) / "missing.wav"), "text": ""})
            else:
                cfg.update({"wav": str(dest.resolve()), "text": TRANSCRIPT})
            ref.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            emit(f"  installed: {dest}\n")
            return subprocess.CompletedProcess(cmd, 0, stdout="")
        raise AssertionError(f"unexpected script: {script}")

    runner.calls = calls
    return runner


def poll_until(fn, want, timeout=15):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = fn()
        if last == want:
            break
        time.sleep(0.1)
    return last


class VoiceCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="voice_test_"))
        self.root = self.tmp / "proj"
        self.cosy = self.root / "cosy-server"
        self.cosy.mkdir(parents=True)
        (self.root / "anime_app" / "logs").mkdir(parents=True)
        (self.cosy / "prep_ref.py").write_text("# fake (runner is faked)\n")
        (self.cosy / "install_ref.py").write_text("# fake (runner is faked)\n")
        self.src_wav = self.cosy / "raw_take.wav"
        self.src_wav.write_bytes(b"raw-audio")
        # minimal last-good ref fixture: real setup._ref_check accepts this
        (self.cosy / "old.wav").write_bytes(b"old-audio")
        self.old_ref = {"wav": str(self.cosy / "old.wav"),
                        "text": "the old transcript words",
                        "x_vector_only": True, "language": "English"}
        (self.cosy / "ref.json").write_text(
            json.dumps(self.old_ref, indent=2) + "\n", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class PrepTests(VoiceCase):
    def test_prep_success_creates_workdir_and_returns_transcript(self):
        runner = make_fake_runner()
        result = voice.prep_candidate(self.root, str(self.src_wav), runner=runner)
        work_dir = self.cosy / "voice_work" / result["work_id"]
        self.assertTrue(work_dir.is_dir())
        self.assertEqual(result["transcript"], TRANSCRIPT)
        # resolve() both sides: CI temp dirs arrive via 8.3 short names
        # (RUNNER~1) while voice.py returns resolved long paths.
        self.assertEqual(Path(result["ref_wav"]).resolve(),
                         (work_dir / "ref_24k.wav").resolve())
        self.assertTrue(Path(result["ref_wav"]).is_file())
        cmd, cwd = runner.calls[0]
        self.assertEqual(Path(cmd[1]).name, "prep_ref.py")
        self.assertIn("--dry-run", cmd)  # must never touch live ref.json
        self.assertEqual(Path(cwd).resolve(), self.cosy.resolve())
        # live ref.json untouched by prep
        self.assertEqual(json.loads((self.cosy / "ref.json").read_text()),
                         self.old_ref)

    def test_path_traversal_rejected(self):
        outside = self.tmp / "outside.wav"
        outside.write_bytes(b"x")
        for bad in (str(outside), "../outside.wav", "cosy-server/../../outside.wav"):
            with self.assertRaises(voice.VoiceError):
                voice.validate_wav_path(self.root, bad)
        # inside anime_app/logs is allowed (staging uploads land there)
        staged = self.root / "anime_app" / "logs" / "up.wav"
        staged.write_bytes(b"x")
        self.assertEqual(voice.validate_wav_path(self.root, str(staged)),
                         staged.resolve())
        # voice_user/ (the local, untracked source-recordings folder) is allowed
        vu = self.root / "voice_user" / "clip.wav"
        vu.parent.mkdir(parents=True)
        vu.write_bytes(b"x")
        self.assertEqual(voice.validate_wav_path(self.root, str(vu)),
                         vu.resolve())
        with self.assertRaises(voice.VoiceError):
            voice.validate_wav_path(self.root, str(self.cosy / "missing.wav"))


class InstallTests(VoiceCase):
    def _prep(self, runner):
        return voice.prep_candidate(self.root, str(self.src_wav), runner=runner)

    def test_install_backs_up_and_validates(self):
        runner = make_fake_runner()
        result = self._prep(runner)
        before = (self.cosy / "ref.json").read_bytes()
        out = voice.install_candidate(self.root, result["work_id"], runner=runner)
        self.assertTrue(out["ready"], out)
        self.assertEqual(Path(out["backup"]).read_bytes(), before)
        new_ref = json.loads((self.cosy / "ref.json").read_text())
        self.assertEqual(new_ref["text"], TRANSCRIPT)
        self.assertTrue(Path(new_ref["wav"]).is_file())

    def test_install_validation_failure_restores_backup(self):
        result = self._prep(make_fake_runner())
        before = (self.cosy / "ref.json").read_bytes()
        out = voice.install_candidate(self.root, result["work_id"],
                                      runner=make_fake_runner("badref"))
        self.assertFalse(out["ready"], out)
        self.assertTrue(out["reason"], out)
        self.assertTrue(out["restored"])
        self.assertEqual((self.cosy / "ref.json").read_bytes(), before)

    def test_install_runner_failure_restores_backup(self):
        result = self._prep(make_fake_runner())
        before = (self.cosy / "ref.json").read_bytes()
        with self.assertRaises(voice.VoiceError):
            voice.install_candidate(self.root, result["work_id"],
                                    runner=make_fake_runner("fail"))
        self.assertEqual((self.cosy / "ref.json").read_bytes(), before)

    def test_install_failure_restores_ref_wav_pair(self):
        # Real install_ref.py copies the clip onto ref.wav BEFORE
        # transcribing: a failure after the copy must restore the wav
        # with the json, not leave new audio under the old transcript.
        result = self._prep(make_fake_runner())
        (self.cosy / "ref.wav").write_bytes(b"old-voice-audio")
        ref = json.loads((self.cosy / "ref.json").read_text())
        ref["wav"] = str(self.cosy / "ref.wav")
        (self.cosy / "ref.json").write_text(json.dumps(ref), encoding="utf-8")
        before_json = (self.cosy / "ref.json").read_bytes()

        def copying_then_failing(cmd, cwd=None, stdout=None, **kw):
            import shutil as _sh
            _sh.copyfile(Path(cmd[2]), Path(cwd) / "ref.wav")
            return subprocess.CompletedProcess(cmd, 1, stdout="")

        with self.assertRaises(voice.VoiceError):
            voice.install_candidate(self.root, result["work_id"],
                                    runner=copying_then_failing)
        self.assertEqual((self.cosy / "ref.wav").read_bytes(),
                         b"old-voice-audio")
        self.assertEqual((self.cosy / "ref.json").read_bytes(), before_json)
        # Validation-failure path (badref copy succeeds, _ref_check fails)
        # restores the pair too.
        out = voice.install_candidate(self.root, result["work_id"],
                                      runner=make_fake_runner("badref"))
        self.assertFalse(out["ready"], out)
        self.assertEqual((self.cosy / "ref.wav").read_bytes(),
                         b"old-voice-audio")
        self.assertEqual((self.cosy / "ref.json").read_bytes(), before_json)

    def test_install_shadowed_by_hybrid_prompt_restores(self):
        # _get() serves hybrid_prompt instead of wav+text: an install that
        # leaves it in place has NOT swapped the voice. Must fail closed.
        result = self._prep(make_fake_runner())
        (self.cosy / "hybrid.pt").write_bytes(b"blob")
        ref = json.loads((self.cosy / "ref.json").read_text())
        ref["hybrid_prompt"] = str(self.cosy / "hybrid.pt")
        (self.cosy / "ref.json").write_text(json.dumps(ref), encoding="utf-8")
        before = (self.cosy / "ref.json").read_bytes()
        out = voice.install_candidate(self.root, result["work_id"],
                                      runner=make_fake_runner())
        self.assertFalse(out["ready"], out)
        self.assertIn("hybrid_prompt", out["reason"])
        self.assertTrue(out["restored"])
        self.assertEqual((self.cosy / "ref.json").read_bytes(), before)
        self.assertFalse((self.cosy / "ref.wav").exists())  # stray removed

    def test_concurrent_installs_are_serialized(self):
        result = self._prep(make_fake_runner())
        base = make_fake_runner()
        state = {"active": 0, "peak": 0}
        lock = threading.Lock()

        def measuring(cmd, cwd=None, stdout=None, stderr=None, text=None,
                      **kw):
            if Path(cmd[1]).name == "install_ref.py":
                with lock:
                    state["active"] += 1
                    state["peak"] = max(state["peak"], state["active"])
                try:
                    time.sleep(0.25)
                    return base(cmd, cwd=cwd, stdout=stdout,
                                stderr=stderr, text=text, **kw)
                finally:
                    with lock:
                        state["active"] -= 1
            return base(cmd, cwd=cwd, stdout=stdout, stderr=stderr,
                        text=text, **kw)

        svc = voice.VoiceService(self.root, runner=measuring)
        errors = []

        def run_one():
            try:
                svc.install_sync(result["work_id"])
            except Exception as e:  # noqa: BLE001 - collected + asserted
                errors.append(e)

        threads = [threading.Thread(target=run_one) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(15)
        self.assertEqual(errors, [])
        self.assertEqual(state["peak"], 1,
                         "installs ran concurrently and could interleave "
                         "their ref.json/ref.wav backups")

    def test_work_id_dot_segments_rejected(self):
        for bad in ("..", "."):
            with self.assertRaises(voice.VoiceError):
                voice.install_candidate(self.root, bad,
                                        runner=make_fake_runner())

    def test_install_unknown_work_id_is_specific(self):
        with self.assertRaises(voice.VoiceError) as cm:
            voice.install_candidate(self.root, "nope1234",
                                    runner=make_fake_runner())
        self.assertIn("nope1234", str(cm.exception))
        with self.assertRaises(voice.VoiceError):
            voice.install_candidate(self.root, "../ref", runner=make_fake_runner())


class RouteTests(VoiceCase):
    def make_client(self, runner):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        app = FastAPI()
        voice.register(app, self.root, runner=runner)
        return TestClient(app)

    def test_status_polling_transitions_and_install_flow(self):
        gate = threading.Event()
        runner = make_fake_runner(gate=gate)
        with self.make_client(runner) as client:
            r = client.post("/api/voice/prep",
                            json={"wav_path": str(self.src_wav)})
            self.assertEqual(r.status_code, 202, r.text)
            work_id = r.json()["work_id"]
            # runner is gated: still running
            st = client.get(f"/api/voice/status/{work_id}").json()
            self.assertEqual(st["state"], "running")
            gate.set()
            done = poll_until(
                lambda: client.get(f"/api/voice/status/{work_id}").json()["state"],
                "done")
            self.assertEqual(done, "done")
            st = client.get(f"/api/voice/status/{work_id}").json()
            self.assertEqual(st["result"]["transcript"], TRANSCRIPT)
            self.assertIn("transcript:", st["log_tail"])
            self.assertTrue((self.cosy / "voice_work" / work_id).is_dir())

            r = client.post("/api/voice/install", json={"work_id": work_id})
            self.assertEqual(r.status_code, 202, r.text)
            install_id = r.json()["work_id"]
            self.assertNotEqual(install_id, work_id)
            done = poll_until(
                lambda: client.get(f"/api/voice/status/{install_id}").json()["state"],
                "done")
            self.assertEqual(done, "done")
            st = client.get(f"/api/voice/status/{install_id}").json()
            self.assertTrue(st["result"]["ready"], st)
            self.assertTrue((self.cosy / "ref.json.bak-animeapp").is_file())

            self.assertEqual(client.get("/api/voice/status/deadbeef").status_code,
                             404)

    def test_prep_route_rejects_traversal_and_preview_candidates(self):
        runner = make_fake_runner()
        with self.make_client(runner) as client:
            r = client.post("/api/voice/prep",
                            json={"wav_path": str(self.tmp / "outside.wav")})
            self.assertEqual(r.status_code, 400, r.text)
            self.assertIn("must be inside", r.text)
            # score_voice is not a one-shot single-wav scorer: no such route
            self.assertEqual(
                client.post("/api/voice/score",
                            json={"wav_path": str(self.src_wav)}).status_code, 404)
            r = client.post("/api/voice/preview-candidates",
                            json={"wav_path": str(self.src_wav)})
            self.assertEqual(r.status_code, 202, r.text)
            wid = r.json()["work_id"]
            poll_until(lambda: client.get(f"/api/voice/status/{wid}").json()["state"],
                       "done")
            st = client.get(f"/api/voice/status/{wid}").json()
            self.assertEqual(st["kind"], "preview")
            self.assertEqual(st["result"]["transcript"], TRANSCRIPT)


if __name__ == "__main__":
    unittest.main()
