"""Tests for anime_app. Run: cd anime_app && python -m unittest test_anime_app -v
(anime_app is not a package, so repo-root `anime_app.test_anime_app` does not work.)

A fake producer stands in for episode_producer.py: it writes the same
progress_live.json shape and the same chNNN_youtube.mp4 output, so no GPU,
llama, ComfyUI or TTS server is needed.
"""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))  # anime_app/ on path

import autoshutdown
import clients
import jobs as jobs_mod
import keepawake
import server as server_mod
from jobs import JobStore

FAKE_PRODUCER = r'''
import json, sys, time
from pathlib import Path
out = Path(sys.argv[1]); progress = Path(sys.argv[2]); srt = Path(sys.argv[3])
stop = Path(sys.argv[4])
out.parent.mkdir(parents=True, exist_ok=True)
print("phase: stills", flush=True)
progress.write_text(json.dumps({"phase": "stills", "current": 3, "total": 6,
    "percent": 50.0, "detail": "scene 3/6", "eta": "1m 0s",
    "heartbeat": time.time(), "log": []}), encoding="utf-8")
if sys.argv[5] == "sleep":
    while not stop.exists():
        time.sleep(0.1)
    sys.exit(3)
out.write_bytes(b"fake-mp4-bytes")
srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
print("done", flush=True)
'''

# Producer that records its own launch (Popen time) into an events file, so
# tests can assert ordering against the worker-side quality applier.
FAKE_RECORDING = r'''
import sys
from pathlib import Path
out = Path(sys.argv[1]); events = Path(sys.argv[2])
with open(events, "a", encoding="utf-8") as f:
    f.write("run\n")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes(b"fake-mp4-bytes")
print("done", flush=True)
'''

# Producer whose grandchild inherits stdout and outlives it for 8s: the job
# must complete when the PRODUCER exits, not when the pipe finally EOFs.
FAKE_HOLDPIPE = r'''
import subprocess, sys
from pathlib import Path
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(8)"])
out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes(b"fake-mp4-bytes")
print("done", flush=True)
'''


class AnimeAppCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="anime_app_test_"))
        self.root = self.tmp / "proj"
        novel = self.root / "novels" / "testnovel"
        (novel / "chapters").mkdir(parents=True)
        (novel / "videos").mkdir(parents=True)
        (novel / "scenes").mkdir(parents=True)
        (novel / "chapters" / "Chapter 1 - Start.txt").write_text(
            "It was a dark and stormy night in test city.", encoding="utf-8")
        (novel / "novel.json").write_text(json.dumps(
            {"id": "testnovel", "title": "Test Novel",
             "art_direction": {"style": "gothic"}}), encoding="utf-8")
        (self.root / "novels" / "index.json").write_text(json.dumps(
            {"version": 1, "novels": [{"id": "testnovel", "title": "Test Novel",
                                       "path": "novels/testnovel"}]}),
            encoding="utf-8")
        self.novel = novel
        self.progress = self.tmp / "progress_live.json"
        self.stop_file = self.tmp / "stop.requested"

    def tearDown(self):
        store = getattr(self, "store", None)
        if store:
            store.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def fake_command(self, mode="ok"):
        out = self.novel / "videos" / "ch001_youtube.mp4"
        srt = self.novel / "videos" / "ch001_youtube.srt"

        def cmd(novel_id, chapter, platform="youtube"):
            return [sys.executable, "-c", FAKE_PRODUCER, str(out),
                    str(self.progress), str(srt), str(self.stop_file), mode]
        return cmd

    def make_store(self, mode="ok"):
        self.store = JobStore(
            db_path=self.tmp / "jobs.db", command_fn=self.fake_command(mode),
            progress_file=self.progress, stop_file=self.stop_file, root=self.root,
            log_dir=self.tmp / "logs")
        return self.store

    def poll_job(self, store, job_id, timeout=30):
        deadline = time.time() + timeout
        job = {}
        while time.time() < deadline:
            job = store.get(job_id) or {}
            if job.get("status") in ("completed", "failed", "cancelled",
                                     "interrupted"):
                break
            time.sleep(0.2)
        return job

    def run_completed_via_api(self, client):
        job_id = client.post("/api/jobs", json={
            "novel": "testnovel", "chapter": 1}).json()["job_id"]
        job = self.poll_job(self.store, job_id)
        self.assertEqual(job["status"], "completed", job)
        return job

    def make_client(self, mode="ok"):
        from fastapi.testclient import TestClient
        app = server_mod.create_app(store=self.make_store(mode), root=self.root,
                                    kit_dir=self.tmp / "kits")
        return TestClient(app)


class JobLifecycleTests(AnimeAppCase):
    def test_create_poll_complete_and_kit(self):
        with mock.patch.object(clients, "llm_publish_copy", return_value=None), \
             self.make_client() as client:
            r = client.get("/api/novels")
            # No phantom legacy novel: the tmp root holds no legacy material.
            self.assertEqual([n["id"] for n in r.json()], ["testnovel"])
            self.assertEqual(client.get("/api/novels/testnovel/chapters").json(), [1])

            r = client.post("/api/jobs", json={"novel": "testnovel", "chapter": 1})
            self.assertEqual(r.status_code, 202)
            body = r.json()
            self.assertEqual(body["poll_after_sec"], 3)
            job_id = body["job_id"]

            deadline = time.time() + 30
            job = {}
            while time.time() < deadline:
                job = client.get(f"/api/jobs/{job_id}").json()
                if job["status"] in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.3)
            self.assertEqual(job["status"], "completed", job)
            self.assertTrue(job["output"].endswith("ch001_youtube.mp4"), job)
            self.assertEqual(job["progress"], 100)

            r = client.get(f"/api/jobs/{job_id}/video")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.content, b"fake-mp4-bytes")

            r = client.get(f"/api/jobs/{job_id}/kit")
            self.assertEqual(r.status_code, 200)
            kit = self.tmp / "kits" / f"{job_id}.zip"
            self.assertFalse(kit.exists())  # deleted after serve (background)
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                names = z.namelist()
                copy_txt = z.read("copy.txt").decode("utf-8")
            self.assertIn("ch001_youtube.mp4", names)
            self.assertIn("subs.srt", names)
            self.assertIn("Test Novel", copy_txt)  # fallback copy, llama patched off

    def test_unknown_novel_and_chapter_404(self):
        with self.make_client() as client:
            self.assertEqual(client.post("/api/jobs", json={
                "novel": "nope", "chapter": 1}).status_code, 404)
            self.assertEqual(client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 99}).status_code, 404)
            self.assertEqual(client.get("/api/jobs/deadbeef").status_code, 404)

    def test_mutating_requests_require_local_host_and_origin(self):
        with self.make_client() as client:
            payload = {"novel": "testnovel", "chapter": 1}
            r = client.post("/api/jobs", json=payload, headers={
                "Origin": "https://evil.example.com"})
            self.assertEqual(r.status_code, 403, r.text)
            r = client.post("/api/jobs", json=payload, headers={
                "Host": "evil.example.com"})
            self.assertEqual(r.status_code, 403, r.text)
            r = client.delete("/api/novels/testnovel", headers={
                "Origin": "https://evil.example.com"})
            self.assertEqual(r.status_code, 403, r.text)
            self.assertTrue(self.novel.is_dir())  # blocked before the route
            # GETs are guarded too (DNS rebinding would otherwise read
            # local files same-origin): foreign Host or Origin -> 403.
            r = client.get("/api/novels", headers={
                "Origin": "https://evil.example.com",
                "Host": "evil.example.com"})
            self.assertEqual(r.status_code, 403, r.text)
            r = client.get("/api/novels", headers={
                "Origin": "https://evil.example.com"})
            self.assertEqual(r.status_code, 403, r.text)
            # IPv6 loopback and Tauri's webview origin are local too.
            r = client.post("/api/jobs", json=payload, headers={
                "Host": "[::1]:8010"})
            self.assertIn(r.status_code, (200, 202), r.text)

    def test_override_caps_reject_oversized_music_and_voice_speeds(self):
        with self.make_client() as client:
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1,
                "overrides": {"music_track": "x" * 40000}})
            self.assertEqual(r.status_code, 422, r.text)
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1,
                "overrides": {"voice_speeds": {
                    f"char{i}": 1.0 for i in range(201)}}})
            self.assertEqual(r.status_code, 422, r.text)
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1,
                "overrides": {"music_track": "x" * 200}})
            self.assertEqual(r.status_code, 202, r.text)
            self.poll_job(self.store, r.json()["job_id"])

    def test_stop_during_quality_apply_refunds_and_never_launches(self):
        marker = self.tmp / "launched.txt"
        grants, spends = [], []

        class Bucket:
            def status(self):
                return {"enabled": True, "render_cost": 3}

            def spend(self, cost):
                spends.append(cost)
                return (True, 10)

            def grant(self, cost):
                grants.append(cost)

        holder = {}

        def applier(_q):
            holder["store"]._stop.set()  # stop() lands mid-apply
            return True

        def cmd(_n, _c, _p="youtube"):
            return [sys.executable, "-c",
                    f"open({str(marker)!r}, 'w').write('ran')"]

        self.store = JobStore(
            db_path=self.tmp / "j.db", command_fn=cmd,
            quality_applier=applier, token_bucket_loader=lambda _r: Bucket(),
            progress_file=self.progress, stop_file=self.stop_file,
            root=self.root, log_dir=self.tmp / "logs")
        holder["store"] = self.store
        job = self.store.create("testnovel", 1)
        self.store.start()
        deadline = time.time() + 15
        while time.time() < deadline and (
                self.store._thread.is_alive() or not grants):
            time.sleep(0.1)
        self.assertFalse(self.store._thread.is_alive())
        self.assertFalse(marker.exists())  # producer never launched
        self.assertEqual(spends, [3])
        self.assertEqual(grants, [3])  # spent tokens refunded
        self.assertNotEqual(self.store.get(job["id"])["status"], "completed")

    def test_cancel_running_job(self):
        with mock.patch.object(jobs_mod, "CANCEL_GRACE_S", 5), \
             self.make_client(mode="sleep") as client:
            job_id = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1}).json()["job_id"]
            deadline = time.time() + 15
            while time.time() < deadline:
                if client.get(f"/api/jobs/{job_id}").json()["status"] == "running":
                    break
                time.sleep(0.2)
            r = client.post(f"/api/jobs/{job_id}/cancel")
            self.assertEqual(r.json()["status"], "cancelled")
            self.assertTrue(self.stop_file.exists())  # producer's own contract
            deadline = time.time() + 10
            job = {}
            while time.time() < deadline:
                job = client.get(f"/api/jobs/{job_id}").json()
                if job.get("finished_at"):
                    break
                time.sleep(0.3)
            self.assertEqual(job["status"], "cancelled", job)

    def test_output_path_traversal_404(self):
        (self.novel / "videos" / "ch001_youtube.mp4").write_bytes(b"x")
        with self.make_client() as client:
            r = client.get("/api/outputs/testnovel/ch001_youtube.mp4")
            self.assertEqual(r.status_code, 200)
            r = client.get("/api/outputs/testnovel/..%2Fch001_youtube.mp4")
            self.assertEqual(r.status_code, 404)
            outs = client.get("/api/outputs").json()
            self.assertTrue(any(o["chapter"] == 1 and o["novel"] == "testnovel"
                                  for o in outs), outs)

    def test_rc0_without_new_output_fails_not_completes(self):
        # Producer lock-abort exits 0 without writing: an OLD episode file for
        # the chapter must not be adopted as this job's fresh output (B1).
        (self.novel / "videos" / "ch001_youtube.mp4").write_bytes(b"old")
        self.store = JobStore(
            db_path=self.tmp / "j.db",
            command_fn=lambda n, c, p="youtube": [sys.executable, "-c", "pass"],
            progress_file=self.progress, stop_file=self.stop_file,
            root=self.root, log_dir=self.tmp / "logs")
        job = self.store.create("testnovel", 1)
        self.store.start()
        job = self.poll_job(self.store, job["id"], timeout=30)
        self.assertEqual(job["status"], "failed", job)
        self.assertIn("without writing a new episode", job.get("error") or "")

    def test_keepawake_disabled_noops_and_reenable(self):
        def fake_start():
            keepawake._active = True
            return True

        def fake_stop():
            keepawake._active = False

        try:
            keepawake.set_enabled(False)
            self.assertFalse(keepawake.is_enabled())
            with mock.patch.object(keepawake, "_start_os",
                                   side_effect=fake_start) as started, \
                 mock.patch.object(keepawake, "_stop_os",
                                   side_effect=fake_stop) as stopped:
                keepawake.acquire()
                keepawake.release()
                keepawake.release()  # below zero: no-op, never raises
                self.assertEqual(keepawake._count, 0)
                started.assert_not_called()
                stopped.assert_not_called()

                keepawake.set_enabled(True)
                self.assertTrue(keepawake.is_enabled())
                keepawake.acquire()
                keepawake.acquire()
                self.assertEqual(started.call_count, 1)  # refcounted
                keepawake.release()
                stopped.assert_not_called()  # still held by second acquire
                keepawake.release()
                keepawake.release()  # below zero again: no-op
                self.assertEqual(stopped.call_count, 1)
                self.assertEqual(keepawake._count, 0)
        finally:
            while keepawake._count > 0:
                keepawake.release()
            keepawake._home_tid = None
            keepawake.set_enabled(True)  # global state: never pollute others

    def test_keepawake_settings_endpoint(self):
        try:
            with self.make_client() as client:
                r = client.post("/api/settings/keepawake",
                                json={"enabled": False})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json(), {"enabled": False})
                self.assertFalse(keepawake.is_enabled())
                r = client.post("/api/settings/keepawake",
                                json={"enabled": True})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json(), {"enabled": True})
                self.assertTrue(keepawake.is_enabled())
        finally:
            keepawake.set_enabled(True)  # global state: never pollute others

    def test_autoshutdown_disabled_noops_and_reconfigure_resets(self):
        cmds = []
        with mock.patch.object(autoshutdown, "_run_cmd", cmds.append):
            autoshutdown.configure(False, 1)
            self.assertFalse(autoshutdown.record_completed())
            self.assertEqual(cmds, [])
            autoshutdown.configure(True, 3)
            self.assertFalse(autoshutdown.record_completed())
            autoshutdown.configure(True, 5)  # reconfigure resets the count
            st = autoshutdown.state()
            self.assertEqual((st["enabled"], st["after"], st["completed"]),
                             (True, 5, 0))
        autoshutdown.configure(False, 1)  # global state: never pollute others

    def test_autoshutdown_triggers_at_threshold_and_cancels(self):
        cmds = []
        with mock.patch.object(autoshutdown, "_run_cmd", cmds.append), \
                mock.patch.object(autoshutdown, "_DELAY_S", 3600):
            autoshutdown.configure(True, 2)
            self.assertFalse(autoshutdown.record_completed())
            self.assertTrue(autoshutdown.record_completed())
            self.assertEqual(len(cmds), 1)
            self.assertIn("shutdown", cmds[0][0])
            # A further completion while pending must not re-schedule.
            self.assertFalse(autoshutdown.record_completed())
            self.assertEqual(len(cmds), 1)
            self.assertTrue(autoshutdown.cancel_pending())
            autoshutdown.configure(False, 1)
        self.assertFalse(autoshutdown.state()["pending"])

    def test_autoshutdown_deferred_until_queue_empty(self):
        cmds = []
        with mock.patch.object(autoshutdown, "_run_cmd", cmds.append), \
                mock.patch.object(autoshutdown, "_DELAY_S", 3600):
            autoshutdown.configure(True, 2)
            # Threshold reached while renders are still queued: count only.
            self.assertFalse(autoshutdown.record_completed(can_trigger=False))
            self.assertFalse(autoshutdown.record_completed(can_trigger=False))
            self.assertEqual(cmds, [])
            self.assertEqual(autoshutdown.state()["completed"], 2)
            # A later completion with an empty queue fires.
            self.assertTrue(autoshutdown.record_completed(can_trigger=True))
            self.assertEqual(len(cmds), 1)
            autoshutdown.configure(False, 1)
        self.assertFalse(autoshutdown.state()["pending"])

    def test_autoshutdown_reconfigure_cancels_pending(self):
        cmds = []
        with mock.patch.object(autoshutdown, "_run_cmd", cmds.append), \
                mock.patch.object(autoshutdown, "_DELAY_S", 3600):
            autoshutdown.configure(True, 1)
            self.assertTrue(autoshutdown.record_completed())
            self.assertTrue(autoshutdown.state()["pending"])
            # Raising the count while pending must cancel the schedule.
            autoshutdown.configure(True, 5)
            st = autoshutdown.state()
            self.assertFalse(st["pending"])
            self.assertEqual((st["after"], st["completed"]), (5, 0))
            autoshutdown.configure(False, 1)

    def test_autoshutdown_settings_endpoint_and_job_completion(self):
        cmds = []
        with mock.patch.object(autoshutdown, "_run_cmd", cmds.append), \
                mock.patch.object(autoshutdown, "_DELAY_S", 3600), \
                mock.patch.object(clients, "llm_publish_copy", return_value=None), \
                self.make_client() as client:
            r = client.post("/api/settings/autoshutdown",
                            json={"enabled": True, "after": 1})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertTrue(r.json()["enabled"])
            self.assertEqual(client.post("/api/settings/autoshutdown",
                                         json={"enabled": True, "after": 0}).status_code, 422)
            self.run_completed_via_api(client)
            self.assertTrue(cmds, "completed job must schedule the shutdown")
            self.assertIn("shutdown", cmds[0][0])
            st = client.get("/api/settings/autoshutdown").json()
            self.assertEqual(st["completed"], 1)
            r = client.post("/api/settings/autoshutdown/cancel")
            self.assertEqual(r.status_code, 200, r.text)
            self.assertFalse(r.json()["pending"])
        autoshutdown.configure(False, 1)  # global state: never pollute others

    @unittest.skipUnless(sys.platform == "win32", "Windows thread semantics")
    def test_keepawake_foreign_thread_cannot_leak_inhibition(self):
        import threading as _threading
        saved = (keepawake._enabled, keepawake._count, keepawake._active,
                 keepawake._os_on, keepawake._owner_tid, keepawake._home_tid,
                 keepawake._pending, keepawake._kernel32, keepawake._proc,
                 keepawake._pending_stop)

        class FakeK:
            def __init__(self):
                self.calls = []

            def SetThreadExecutionState(self, flags):
                self.calls.append((_threading.get_ident(), flags))
                return 1

        fake = FakeK()
        worker_done = _threading.Event()
        release_evt = _threading.Event()
        worker_tid = []
        errors = []

        def worker():
            try:
                keepawake.acquire()
                worker_tid.append(_threading.get_ident())
                release_evt.wait(10)
                keepawake.release()
            except Exception as e:  # pragma: no cover - failure signal
                errors.append(e)
            finally:
                worker_done.set()

        th = _threading.Thread(target=worker, daemon=True)
        try:
            keepawake._kernel32 = fake
            keepawake._home_tid = None
            keepawake._pending = False
            keepawake._pending_stop = False
            keepawake._os_on = False
            keepawake._active = False
            keepawake._count = 0
            keepawake.set_enabled(True)
            th.start()
            for _ in range(100):
                if keepawake._os_on:
                    break
                time.sleep(0.05)
            self.assertTrue(keepawake._os_on)
            wt = worker_tid[0]
            main_tid = _threading.get_ident()
            # Foreign disable: stop deferred to the owner thread - state
            # stays truthfully active until the worker applies it.
            keepawake.set_enabled(False)
            self.assertTrue(keepawake._active)
            self.assertTrue(keepawake._pending_stop)
            self.assertTrue(keepawake._os_on)
            # Foreign enable: deferred (pending), no OS call from this thread.
            keepawake.set_enabled(True)
            self.assertFalse(keepawake._pending_stop)
            self.assertEqual([c for c in fake.calls if c[0] == main_tid], [])
            release_evt.set()
            self.assertTrue(worker_done.wait(5))
            th.join(5)
            self.assertEqual(errors, [])
            self.assertFalse(keepawake._os_on)
            self.assertEqual(keepawake._count, 0)
            self.assertTrue(all(c[0] == wt for c in fake.calls), fake.calls)
        finally:
            release_evt.set()
            th.join(5)
            while keepawake._count > 0:
                keepawake.release()
            keepawake.set_enabled(True)
            (keepawake._enabled, keepawake._count, keepawake._active,
             keepawake._os_on, keepawake._owner_tid, keepawake._home_tid,
             keepawake._pending, keepawake._kernel32,
             keepawake._proc, keepawake._pending_stop) = saved


class StoreAndClientTests(AnimeAppCase):
    def test_boot_recovery_marks_running_interrupted(self):
        # The singleton lock (plan #2) requires the first store to stop
        # before a second opens the same db -- that ordering is also
        # what makes the sweep safe to run here.
        store = JobStore(db_path=self.tmp / "j.db", root=self.root,
                         progress_file=self.progress, stop_file=self.stop_file,
                         log_dir=self.tmp / "logs")
        job = store.create("testnovel", 1)
        store._update(job["id"], status="running")
        store.close()
        store2 = JobStore(db_path=self.tmp / "j.db", root=self.root,
                          progress_file=self.progress, stop_file=self.stop_file,
                          log_dir=self.tmp / "logs")
        self.store = store2  # tearDown stops it (releases the singleton)
        self.assertEqual(store2.get(job["id"])["status"], "interrupted")

    def test_health_never_raises_when_services_down(self):
        cfg = {"llm_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
               "tts_url": "http://127.0.0.1:9", "ffmpeg": "ffmpeg"}
        h = clients.health(cfg)
        self.assertFalse(h["ok"])
        self.assertFalse(h["llm"]["ok"])
        self.assertFalse(h["comfyui"]["ok"])
        self.assertFalse(h["tts"]["ok"])
        self.assertIn("ffmpeg", h)


class HostedApiWiringTests(AnimeAppCase):
    """Hosted-API providers: pipeline SETTINGS_SCHEMA 'APIs' group + the
    clients.health overall-ok rule (ComfyUI required only for comfyui
    image/video providers)."""

    def test_settings_schema_has_apis_group(self):
        # AST-extract the literal schema instead of importing
        # pipeline_server (FastAPI app + producer import side effects):
        # deterministic, offline, and touches no global state.
        import ast
        src = (jobs_mod.SCRIPTS / "pipeline_server.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        schema = next(
            ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "SETTINGS_SCHEMA"
                    for t in node.targets))
        by_key = {s["key"]: s for s in schema}
        selects = {
            "image_provider": ["comfyui", "openai-compatible", "fal"],
            "video_provider": ["comfyui", "fal"],
            "tts_provider": ["local", "openai-compatible", "elevenlabs"],
        }
        strings = ["llm_url", "llm_model", "llm_api_key", "vlm_api_model",
                   "image_api_url", "image_api_key", "image_api_model",
                   "video_api_url", "video_api_key", "video_api_model",
                   "tts_api_url", "tts_api_key",
                   "tts_api_model", "tts_voice"]
        for key in list(selects) + strings:
            self.assertIn(key, by_key, key)
            self.assertEqual(by_key[key]["group"], "APIs", key)
            self.assertTrue(by_key[key].get("label"), key)
        for key, options in selects.items():
            self.assertEqual(by_key[key]["type"], "select", key)
            self.assertEqual(by_key[key]["options"], options, key)
        for key in strings:
            self.assertEqual(by_key[key]["type"], "string", key)
        self.assertIn("127.0.0.1:8080", by_key["llm_url"]["hint"])
        self.assertIn("/v1", by_key["llm_url"]["hint"])
        self.assertIn("config.json", by_key["llm_api_key"]["hint"])
        self.assertIn("fal-ai/qwen-image", by_key["image_api_model"]["hint"])
        self.assertIn("queue.fal.run", by_key["video_api_url"]["hint"])
        self.assertIn("image_api_key", by_key["video_api_key"]["hint"])
        self.assertIn("minimax/h3/image-to-video", by_key["video_api_model"]["hint"])
        self.assertIn("voice", by_key["tts_voice"]["hint"].lower())

    def test_health_comfy_required_only_for_comfyui_providers(self):
        class _Resp:
            def __init__(self, body):
                self._body = body

            def json(self):
                return self._body

        def fake_probe(url, timeout=2.5, headers=None):
            if url.endswith("/system_stats"):
                return None, RuntimeError("comfy down")
            if url.endswith("/v1/models"):
                return 200, _Resp({"data": [{"id": "m"}]})
            if url.endswith("/health"):
                return 200, _Resp({"status": "ok", "loaded": True, "stale": False})
            return None, RuntimeError("down")

        cases = [
            ({"image_provider": "fal", "video_provider": "fal"}, True),
            ({"image_provider": "comfyui", "video_provider": "comfyui"}, False),
            ({}, False),  # unset providers default to comfyui (local default)
        ]
        for cfg_extra, expected_ok in cases:
            cfg = {"ffmpeg": "ffmpeg", **cfg_extra}
            with mock.patch.object(clients, "engine_config", return_value=cfg), \
                    mock.patch.object(clients, "_probe", side_effect=fake_probe), \
                    mock.patch.object(clients.shutil, "which", return_value="ffmpeg"), \
                    mock.patch.object(clients.subprocess, "run",
                                      return_value=mock.Mock(
                                          stdout="ffmpeg version test\n")):
                h = clients.health()
            self.assertFalse(h["comfyui"]["ok"], cfg_extra)  # pill reports raw probe
            self.assertEqual(h["ok"], expected_ok, cfg_extra)
            self.assertTrue(h["llm"]["ok"] and h["tts"]["ok"] and h["ffmpeg"]["ok"], cfg_extra)


class PublishSettingsTests(AnimeAppCase):
    """Publish settings: flat publish_* keys in the schema 'Publish' group +
    pipeline.publisher.effective_publish_cfg folding them over the nested
    config['publish'] dict (nested-only configs unchanged)."""

    def _schema_by_key(self):
        import ast
        src = (jobs_mod.SCRIPTS / "pipeline_server.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        schema = next(
            ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "SETTINGS_SCHEMA"
                    for t in node.targets))
        return {s["key"]: s for s in schema}

    def test_settings_schema_has_publish_group(self):
        by_key = self._schema_by_key()
        expected = {
            "publish_enabled": "bool",
            "publish_platforms": "string",
            "publish_privacy": "select",
            "publish_instagram_video_url": "string",
        }
        for key, typ in expected.items():
            self.assertIn(key, by_key, key)
            self.assertEqual(by_key[key]["group"], "Publish", key)
            self.assertEqual(by_key[key]["type"], typ, key)
            self.assertTrue(by_key[key].get("label"), key)
        self.assertEqual(by_key["publish_privacy"]["options"],
                         ["private", "unlisted", "public"])
        self.assertIn("facebook", by_key["publish_platforms"]["hint"])
        self.assertIn("publisher auth", by_key["publish_enabled"]["hint"])

    def _load_publisher(self):
        import importlib.util
        scripts = str(jobs_mod.SCRIPTS)
        added = scripts not in sys.path
        if added:
            sys.path.insert(0, scripts)
        try:
            spec = importlib.util.spec_from_file_location(
                "pipeline_publisher_under_test",
                jobs_mod.SCRIPTS / "pipeline" / "publisher.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        finally:
            if added:
                sys.path.remove(scripts)

    def test_effective_publish_cfg_folds_flat_over_nested(self):
        pub = self._load_publisher()
        nested = {"enabled": False, "platforms": [],
                  "privacy": "private", "instagram": {"video_url": ""}}
        self.assertEqual(pub.effective_publish_cfg({"publish": nested}), nested)
        self.assertEqual(pub.effective_publish_cfg({}), {})
        self.assertEqual(pub.effective_publish_cfg(None), {})
        flat = {
            "publish": nested,
            "publish_enabled": True,
            "publish_platforms": "YouTube, instagram, tiktok,facebook,x",
            "publish_privacy": "PUBLIC",
            "publish_instagram_video_url": "https://example.invalid/ep.mp4",
        }
        out = pub.effective_publish_cfg(flat)
        self.assertTrue(out["enabled"])
        self.assertEqual(out["platforms"],
                         ["youtube", "instagram", "tiktok", "facebook", "x"])
        self.assertEqual(out["privacy"], "public")
        self.assertEqual(out["instagram"]["video_url"],
                         "https://example.invalid/ep.mp4")
        # nested dict must not be mutated by the fold
        self.assertEqual(nested["instagram"]["video_url"], "")

    def _publish_pkg(self):
        video = self.tmp / "ep.mp4"
        video.write_bytes(b"fake-mp4")
        return {"video_path": str(video), "chapter": 1,
                "release_report": {"verdict": "READY"},
                "metadata": {"title_options": ["T"], "description": "D",
                             "tags": []}}

    def test_upload_post_cfg_env_fallback(self):
        pub = self._load_publisher()
        with mock.patch.dict(os.environ,
                             {"UPLOAD_POST_API_KEY": "EK",
                              "UPLOAD_POST_USER": "EU",
                              "UPLOAD_POST_API_BASE": "https://x.example/"}):
            self.assertEqual(pub._upload_post_cfg({}),
                             ("EK", "EU", "https://x.example"))
            # creds-file values win over the environment
            key = pub._upload_post_cfg(
                {"upload_post": {"api_key": "CK", "user": "CU"}})[0]
            self.assertEqual(key, "CK")

    def test_facebook_x_without_upload_post_creds_fail_per_platform(self):
        pub = self._load_publisher()
        with mock.patch.dict(os.environ, {"UPLOAD_POST_API_KEY": "",
                                          "UPLOAD_POST_USER": ""}):
            out = pub.publish_package(
                self._publish_pkg(),
                {"enabled": True, "platforms": ["facebook", "x"],
                 "privacy": "public"},
                pkg_dir=str(self.tmp), creds_path=str(self.tmp / "no-creds.json"),
                log=lambda m: None)
        for plat in ("facebook", "x"):
            self.assertFalse(out["results"][plat]["ok"], plat)
            self.assertIn("upload_post", out["results"][plat]["error"], plat)

    def test_facebook_x_upload_post_multipart_shape(self):
        pub = self._load_publisher()
        creds_path = self.tmp / "creds.json"
        creds_path.write_text(
            '{"upload_post": {"api_key": "K", "user": "U"}}', encoding="utf-8")
        seen = {}

        class _Resp:
            status_code = 200
            text = "{}"

            def json(self):
                return {"status": "completed"}

        class _FakeClient:
            def __init__(self, *a, **kw):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def post(self, url, headers=None, data=None, files=None):
                seen["url"] = url
                seen["headers"] = headers
                seen["data"] = data
                seen["files"] = files
                return _Resp()

            def get(self, url, headers=None, params=None):
                seen["status_params"] = params
                return _Resp()

        with mock.patch.object(pub.httpx, "Client", _FakeClient), \
                mock.patch.object(pub.time, "sleep", lambda *a: None):
            out = pub.publish_package(
                self._publish_pkg(),
                {"enabled": True, "platforms": ["facebook", "x"],
                 "privacy": "public"},
                pkg_dir=str(self.tmp), creds_path=str(creds_path),
                log=lambda m: None)
        self.assertTrue(out["results"]["facebook"]["ok"], out)
        self.assertTrue(out["results"]["x"]["ok"], out)
        self.assertIn("/api/upload", seen["url"])
        self.assertEqual(seen["headers"]["Authorization"], "Apikey K")
        form = dict(seen["data"])
        self.assertEqual(form["user"], "U")
        self.assertEqual(
            sorted(v for k, v in seen["data"] if k == "platform[]"),
            ["facebook", "x"])
        self.assertEqual(seen["files"]["video"][0], "ep.mp4")
        self.assertEqual(seen["status_params"]["request_id"],
                         form["request_id"])

    def test_aggregator_refused_unless_privacy_public(self):
        pub = self._load_publisher()
        out = pub.publish_package(
            self._publish_pkg(),
            {"enabled": True, "platforms": ["facebook"],
             "privacy": "private"},
            pkg_dir=str(self.tmp), creds_path=str(self.tmp / "no-creds.json"),
            log=lambda m: None)
        self.assertFalse(out["results"]["facebook"]["ok"])
        self.assertIn("publish publicly", out["results"]["facebook"]["error"])

    def test_package_without_release_report_is_blocked(self):
        pub = self._load_publisher()
        pkg = self._publish_pkg()
        del pkg["release_report"]
        out = pub.publish_package(
            pkg, {"enabled": True, "platforms": ["youtube"],
                  "privacy": "private"},
            pkg_dir=str(self.tmp), creds_path=str(self.tmp / "no-creds.json"),
            log=lambda m: None)
        self.assertEqual(out.get("blocked"), "NO_RELEASE_REPORT")
        self.assertEqual(out["results"], {})

    # -- YouTube / Instagram / TikTok uploaders (scripted httpx) ---------

    def _uploader_fixture(self, fail_ig=False):
        pub = self._load_publisher()
        video = self.tmp / "ep.mp4"
        video.write_bytes(b"x" * 25)
        creds = {
            "youtube": {"client_id": "YID", "client_secret": "YS",
                        "refresh_token": "YRT", "access_token": "OLD",
                        "expires_at": 0},
            "instagram": {"client_id": "IID", "client_secret": "IS",
                          "access_token": "OLDIG", "expires_at": 0,
                          "ig_user_id": "IGU"},
            "tiktok": {"client_key": "TK", "client_secret": "TS",
                       "access_token": "OLDTT", "refresh_token": "TT_OLD",
                       "expires_at": 0},
        }
        creds_path = self.tmp / "creds.json"
        creds_path.write_text(json.dumps(creds), encoding="utf-8")
        pkg = {"video_path": str(video), "chapter": 1,
               "release_report": {"verdict": "READY"},
               "metadata": {"title_options": ["T"], "description": "D",
                            "tags": ["anime"]}}
        cfg = {"enabled": True, "platforms": ["youtube", "instagram", "tiktok"],
               "privacy": "private",
               "instagram": {"video_url": "https://example.invalid/ep.mp4"}}
        log = []

        class Resp:
            def __init__(self, status=200, body=None, headers=None):
                self.status_code = status
                self._body = body or {}
                self.headers = headers or {}
                self.text = json.dumps(self._body)

            def json(self):
                return self._body

        class FakeClient:
            puts = []    # (url, Content-Range, byte-length)
            posts = []   # (url, json, data, headers)
            ig_fail = fail_ig

            def __init__(self, *a, **kw):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def post(self, url, json=None, data=None, headers=None,
                     params=None, files=None):
                type(self).posts.append((url, json, data, headers))
                if "oauth2.googleapis.com/token" in url:
                    return Resp(body={"access_token": "YT_AT",
                                      "expires_in": 3600})
                if "upload/youtube/v3/videos" in url:
                    return Resp(headers={"location": "https://up.example/sess"})
                if "open.tiktokapis.com/v2/oauth/token/" in url:
                    return Resp(body={"access_token": "TT_AT",
                                      "refresh_token": "TT_NEW",
                                      "expires_in": 86400})
                if "/v2/post/publish/video/init/" in url:
                    return Resp(body={"error": {"code": "ok"},
                                      "data": {"publish_id": "PID1",
                                               "upload_url": "https://tt.example/up"}})
                if "/status/fetch/" in url:
                    return Resp(body={"data": {"status": "PUBLISH_COMPLETE"}})
                if "graph.facebook.com" in url and url.endswith("/media_publish"):
                    return Resp(body={"id": "MID1"})
                if "graph.facebook.com" in url and url.endswith("/media"):
                    return Resp(body={"id": "CID1"})
                raise AssertionError(f"unexpected POST {url}")

            def get(self, url, params=None, headers=None):
                if "graph.facebook.com" in url and "oauth/access_token" in url:
                    return Resp(body={"access_token": "IG_AT",
                                      "expires_in": 5183944})
                if "graph.facebook.com" in url:
                    return Resp(body={"status_code":
                                      "ERROR" if type(self).ig_fail else "FINISHED"})
                raise AssertionError(f"unexpected GET {url}")

            def put(self, url, content=None, headers=None):
                blob = content if isinstance(content, (bytes, bytearray)) \
                    else content.read()
                rng = (headers or {}).get("Content-Range", "")
                type(self).puts.append((url, rng, len(blob)))
                if "up.example/sess" in url:
                    total = int(rng.rsplit("/", 1)[1])
                    end = int(rng.split("-")[1].split("/")[0])
                    if end == total - 1:
                        return Resp(body={"id": "VID1"})
                    return Resp(status=308)
                return Resp()

        def _dispatch_post(url, **kw):
            return FakeClient().post(url, json=kw.get("json"),
                                     data=kw.get("data"),
                                     headers=kw.get("headers"))

        def _dispatch_get(url, **kw):
            return FakeClient().get(url, params=kw.get("params"))

        ctx = (mock.patch.object(pub.httpx, "Client", FakeClient),
               mock.patch.object(pub.httpx, "post", _dispatch_post),
               mock.patch.object(pub.httpx, "get", _dispatch_get),
               mock.patch.object(pub.time, "sleep", lambda *a: None),
               mock.patch.object(pub, "CHUNK", 10))
        return pub, pkg, cfg, creds_path, FakeClient, ctx, log

    def _run_publishers(self, fx):
        from contextlib import ExitStack
        pub, pkg, cfg, creds_path, fake, ctx, log = fx
        with ExitStack() as stack:
            for c in ctx:
                stack.enter_context(c)
            return pub.publish_package(pkg, cfg, pkg_dir=str(self.tmp),
                                       creds_path=str(creds_path),
                                       log=log.append)

    def test_youtube_instagram_tiktok_uploaders(self):
        fx = self._uploader_fixture()
        pub, pkg, cfg, creds_path, fake, ctx, log = fx
        out = self._run_publishers(fx)
        res = out["results"]
        self.assertTrue(res["youtube"]["ok"], res)
        self.assertTrue(res["instagram"]["ok"], res)
        self.assertTrue(res["tiktok"]["ok"], res)
        self.assertEqual(res["youtube"]["result"]["url"], "https://youtu.be/VID1")
        self.assertEqual(res["instagram"]["result"]["url"],
                         "https://www.instagram.com/reel/MID1/")
        # YouTube PUT ranges tile the 25-byte file exactly (CHUNK=10)
        ranges = []
        for url, rng, n in fake.puts:
            if "up.example" in url:
                a, b = rng.split(" ")[1].split("/")
                lo, hi = a.split("-")
                ranges.append((int(lo), int(hi), n))
        ranges.sort()
        self.assertEqual(ranges, [(0, 9, 10), (10, 19, 10), (20, 24, 5)])
        # Session opened with the refreshed bearer token
        sess = [p for p in fake.posts if "upload/youtube" in p[0]][0]
        self.assertEqual(sess[3]["Authorization"], "Bearer YT_AT")
        # Instagram: private -> not shared to feed
        media = [p for p in fake.posts if p[0].endswith("/media")][0]
        self.assertEqual(media[2]["share_to_feed"], "false")
        # TikTok: private -> SELF_ONLY
        init = [p for p in fake.posts if "/video/init/" in p[0]][0]
        self.assertEqual(init[1]["post_info"]["privacy_level"], "SELF_ONLY")
        # TikTok refresh-token rotation persisted to the creds file
        disk = json.loads(creds_path.read_text(encoding="utf-8"))
        self.assertEqual(disk["tiktok"]["refresh_token"], "TT_NEW")
        # publish_result.json written next to the package
        pr = json.loads((self.tmp / "publish_result.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(pr["results"]), ["instagram", "tiktok", "youtube"])
        self.assertTrue(all(v["ok"] for v in pr["results"].values()))

    def test_instagram_container_error_fails_only_instagram(self):
        fx = self._uploader_fixture(fail_ig=True)
        out = self._run_publishers(fx)
        res = out["results"]
        self.assertFalse(res["instagram"]["ok"])
        self.assertIn("container failed", res["instagram"]["error"])
        self.assertTrue(res["youtube"]["ok"], res)
        self.assertTrue(res["tiktok"]["ok"], res)


class SettingsBoundsInvariantTests(AnimeAppCase):
    """The invariant pipeline_server's settings comment relies on: every
    numeric dashboard range is a subset of the producer's _CONFIG_SCHEMA
    range, so the endpoint clamp can never write a value the producer
    would immediately clamp again (or reject)."""

    def test_settings_bounds_never_exceed_the_producer_schema(self):
        import ast

        def assign(tree, name):
            return next(node.value for node in tree.body
                        if isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == name
                                for t in node.targets))

        ps_src = (jobs_mod.SCRIPTS / "pipeline_server.py").read_text(encoding="utf-8")
        settings = ast.literal_eval(assign(ast.parse(ps_src), "SETTINGS_SCHEMA"))
        smap = {s["key"]: s for s in settings}

        ep_src = (jobs_mod.SCRIPTS / "episode_producer.py").read_text(encoding="utf-8")
        node = assign(ast.parse(ep_src), "_CONFIG_SCHEMA")
        prod = {}
        for k_node, v_node in zip(node.keys, node.values):
            elts = v_node.elts  # (type, min, max); type is a bare name
            prod[ast.literal_eval(k_node)] = (
                ast.literal_eval(elts[1]) if len(elts) > 1 else None,
                ast.literal_eval(elts[2]) if len(elts) > 2 else None)

        violations, shared = [], 0
        for key, spec in smap.items():
            if key not in prod or spec.get("type") not in ("int", "float"):
                continue
            shared += 1
            plo, phi = prod[key]
            slo, shi = spec.get("min"), spec.get("max")
            if plo is not None and (slo is None or slo < plo):
                violations.append(f"{key}: settings min {slo} < producer min {plo}")
            if phi is not None and (shi is None or shi > phi):
                violations.append(f"{key}: settings max {shi} > producer max {phi}")
        self.assertGreaterEqual(shared, 10)  # extraction really compared pairs
        self.assertEqual(violations, [])

    def test_app_override_schema_matches_pipeline_settings_schema(self):
        # server.OVERRIDE_SCHEMA is derived from pipeline_server
        # SETTINGS_SCHEMA at import. This guards the derivation itself:
        # a broken filter (wrong copy imported, predicate drift) must
        # fail loudly here, not as silent 422s in the Studio UI.
        import ast

        def assign(tree, name):
            return next(node.value for node in tree.body
                        if isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == name
                                for t in node.targets))

        ps_src = (jobs_mod.SCRIPTS / "pipeline_server.py").read_text(encoding="utf-8")
        settings = ast.literal_eval(assign(ast.parse(ps_src), "SETTINGS_SCHEMA"))
        smap = {s["key"]: s for s in settings}
        drift = []
        for key, (typ, lo, hi, options) in server_mod.OVERRIDE_SCHEMA.items():
            spec = smap.get(key)
            if spec is None:
                drift.append(f"{key}: not in SETTINGS_SCHEMA")
                continue
            got = (spec.get("type"), spec.get("min"), spec.get("max"),
                   spec.get("options"))
            if got != (typ, lo, hi, options):
                drift.append(f"{key}: app={(typ, lo, hi, options)} pipeline={got}")
        self.assertEqual(drift, [])
        # Deliberately excluded keys (API keys / publish) must stay out:
        # an *_api_key override would ride along in job rows + commands.
        leaked = [k for k in server_mod.OVERRIDE_SCHEMA
                  if k.endswith("_api_key") or k.startswith("publish")]
        self.assertEqual(leaked, [])


class SettingsRedactionTests(AnimeAppCase):
    """Executable coverage for pipeline_server's *_api_key redaction: keys
    must never appear in GET/POST/batch responses, and the masked value
    round-tripping through the UI must keep the stored key."""

    def test_settings_responses_never_contain_api_keys(self):
        import importlib
        from fastapi.testclient import TestClient
        # pipeline_server sets ANIME_NO_PROGRESS at import; keep it out of
        # the module graph the rest of the suite sees.
        _saved_env = os.environ.pop("ANIME_NO_PROGRESS", None)
        try:
            ps = importlib.import_module("pipeline_server")
        finally:
            if _saved_env is not None:
                os.environ["ANIME_NO_PROGRESS"] = _saved_env
        self.assertIn("hermes-skill", Path(ps.sup.__file__).as_posix())
        ep = ps.ep
        cfg_file = self.tmp / "config.json"
        cfg_file.write_text(json.dumps({
            "llm_api_key": "SECRET-LLM", "image_api_key": "",
            "video_api_key": "SECRET-VID", "tts_api_key": "SECRET-TTS"}),
            encoding="utf-8")
        client = TestClient(ps.app)
        with mock.patch.object(ep, "CONFIG_FILE", cfg_file), \
                mock.patch.object(ep, "CONFIG", dict(ep.CONFIG)):
            r = client.get("/api/settings")
            self.assertEqual(r.status_code, 200, r.text[:300])
            for secret in ("SECRET-LLM", "SECRET-VID", "SECRET-TTS"):
                self.assertNotIn(secret, r.text)
            vals = r.json()["values"]
            self.assertEqual(vals["llm_api_key"], "********")
            self.assertEqual(vals["image_api_key"], "")

            r = client.post("/api/settings",
                            json={"key": "llm_api_key", "value": "********"})
            self.assertEqual(r.status_code, 200, r.text[:300])
            self.assertNotIn("SECRET-LLM", r.text)
            disk = json.loads(cfg_file.read_text(encoding="utf-8"))
            self.assertEqual(disk["llm_api_key"], "SECRET-LLM")

            r = client.post("/api/settings/batch", json={"values": {
                "llm_api_key": "********", "video_api_key": "NEWSECRET"}})
            self.assertEqual(r.status_code, 200, r.text[:300])
            self.assertNotIn("NEWSECRET", r.text)
            self.assertNotIn("SECRET-VID", r.text)
            disk = json.loads(cfg_file.read_text(encoding="utf-8"))
            self.assertEqual(disk["video_api_key"], "NEWSECRET")
            self.assertEqual(disk["llm_api_key"], "SECRET-LLM")


class HostedProducerTests(AnimeAppCase):
    """Hosted-API branches in the producer, exercised with the
    transport patched at the module seams (http_post_json / httpx.post)
    and real files asserted on disk."""

    _ep_mod = None

    def _ep(self):
        if type(self)._ep_mod is None:
            import importlib
            type(self)._ep_mod = importlib.import_module("episode_producer")
        return type(self)._ep_mod

    def test_llm_base_strips_v1_and_auth_header_only_when_keyed(self):
        ep = self._ep()
        with mock.patch.object(ep, "CONFIG",
                               {"llm_url": "https://openrouter.ai/api/v1",
                                "llm_api_key": "K"}):
            self.assertEqual(ep._llm_base(), "https://openrouter.ai/api")
            self.assertEqual(ep._llm_auth_headers(),
                             {"Authorization": "Bearer K"})
        with mock.patch.object(ep, "CONFIG",
                               {"llm_url": "http://127.0.0.1:8080"}):
            self.assertEqual(ep._llm_base(), "http://127.0.0.1:8080")
            self.assertEqual(ep._llm_auth_headers(), {})

    def test_openai_compatible_still_writes_file_without_negative(self):
        import base64
        ep = self._ep()
        seen = {}

        def fake_post(url, payload, timeout=300, headers=None):
            seen["url"], seen["payload"], seen["headers"] = url, payload, headers
            return {"data": [{"b64_json": base64.b64encode(b"PNGDATA").decode()}]}

        out_dir = self.tmp / "out"
        cfg = {"image_provider": "openai-compatible",
               "image_api_url": "https://img.example/v1/",
               "image_api_key": "IK", "image_api_model": "m1"}
        with mock.patch.object(ep, "CONFIG", cfg), \
                mock.patch.object(ep, "http_post_json", fake_post), \
                mock.patch.object(ep, "_comfy_dirs", return_value=[out_dir]):
            name = ep._generate_still_api("a prompt", "bad neg", 1024, 768,
                                          42, "pfx")
        self.assertEqual(name, "pfx_00001_.png")
        self.assertEqual((out_dir / name).read_bytes(), b"PNGDATA")
        self.assertEqual(seen["url"], "https://img.example/v1/images/generations")
        self.assertEqual(seen["headers"], {"Authorization": "Bearer IK"})
        self.assertNotIn("negative_prompt", seen["payload"])
        self.assertEqual(seen["payload"]["size"], "1536x1024")

    def test_tts_elevenlabs_and_together_wire_shapes(self):
        ep = self._ep()
        seen = {}

        class Resp:
            status_code = 200
            content = b"WAV"

        def fake_post(url, json=None, headers=None, timeout=None):
            seen.update(url=url, json=json, headers=headers)
            return Resp()

        with mock.patch.object(ep, "CONFIG",
                               {"tts_provider": "elevenlabs",
                                "tts_api_key": "EK", "tts_voice": "VOICE1"}), \
                mock.patch("httpx.post", fake_post):
            self.assertEqual(ep._tts_post("hello", 1.0), b"WAV")
        self.assertIn("/v1/text-to-speech/VOICE1", seen["url"])
        self.assertEqual(seen["headers"], {"xi-api-key": "EK"})

        with mock.patch.object(ep, "CONFIG",
                               {"tts_provider": "openai-compatible",
                                "tts_api_url": "https://api.together.ai/v1",
                                "tts_api_key": "TK", "tts_api_model": "m",
                                "tts_voice": "v"}), \
                mock.patch("httpx.post", fake_post):
            ep._tts_post("hello", 1.25)
        self.assertEqual(seen["url"], "https://api.together.ai/v1/audio/speech")
        self.assertEqual(seen["headers"], {"Authorization": "Bearer TK"})
        self.assertNotIn("speed", seen["json"])  # Together 400s on speed

        with mock.patch.object(ep, "CONFIG",
                               {"tts_provider": "openai-compatible",
                                "tts_api_url": ""}), \
                mock.patch("httpx.post", side_effect=fake_post) as mp:
            with self.assertRaises(RuntimeError):
                ep._tts_post("hello", 1.0)
            mp.assert_not_called()


class SingletonAndForeignRenderTests(AnimeAppCase):
    """Plan #2 (singleton before boot recovery) and #1 (foreign renders
    count as active). Dead pid 999999999: OpenProcess fails with
    ERROR_INVALID_PARAMETER, deterministically 'no such process'."""

    def _store(self, db="j.db"):
        return JobStore(db_path=self.tmp / db, root=self.root,
                        progress_file=self.progress, stop_file=self.stop_file,
                        log_dir=self.tmp / "logs")

    def test_second_store_same_db_raises_and_leaves_running_job(self):
        self.store = self._store()
        job = self.store.create("testnovel", 1)
        self.store._update(job["id"], status="running")
        with self.assertRaises(RuntimeError) as ctx:
            self._store()
        # Names the holder pid, and the refused boot sweep must NOT have
        # marked the live instance's running job interrupted.
        self.assertIn(str(os.getpid()), str(ctx.exception))
        self.assertEqual(self.store.get(job["id"])["status"], "running")

    def test_after_stop_new_store_works_and_stop_is_idempotent(self):
        first = self._store()
        first.stop()
        first.stop()  # idempotent
        first.close()  # close == stop, also idempotent
        self.store = self._store()
        job = self.store.create("testnovel", 1)
        self.assertEqual(job["status"], "queued")

    def test_dead_pid_lock_file_is_stolen(self):
        lock = self.tmp / "j.db.singleton"
        lock.write_text("999999999", encoding="utf-8")
        with self.assertLogs("jobs", level="WARNING") as logs:
            self.store = self._store()
        self.assertTrue(any("stealing" in m for m in logs.output), logs.output)
        # Pid rewritten to the new holder.
        self.assertEqual(int(lock.read_text().strip()), os.getpid())

    def test_has_active_sees_foreign_render_pid_and_lock(self):
        self.store = self._store()
        self.assertFalse(self.store.has_active())
        # Dead pid file: stale pid files must not read as a live render.
        (self.root / "render.pid").write_text("999999999", encoding="utf-8")
        self.assertFalse(self.store.has_active())
        # Live pid whose cmdline verifies as the producer (ours stands in
        # for the foreign producer): active, even with zero jobs here.
        # A live pid belonging to anything else is NOT a render (PID
        # reuse must not wedge every job forever).
        (self.root / "render.pid").write_text(str(os.getpid()), encoding="utf-8")
        self.assertFalse(self.store.has_active())
        with mock.patch.object(jobs_mod, "_producer_cmdline",
                               return_value=["python", "episode_producer.py", "12"]):
            self.assertTrue(self.store.has_active())
            (self.root / "render.pid").unlink()
            (self.root / "render.lock").write_text(str(os.getpid()), encoding="utf-8")
            self.assertTrue(self.store.has_active())
        # Released lock = truncated to empty (producer's idle state).
        (self.root / "render.lock").write_text("", encoding="utf-8")
        self.assertFalse(self.store.has_active())
        # Garbage content: parse failure skipped, never raises.
        (self.root / "render.lock").write_text("not-a-pid", encoding="utf-8")
        self.assertFalse(self.store.has_active())


class HardeningTests(AnimeAppCase):
    """Regression tests for the full quality pass (races, paths, Windows)."""

    def test_cancel_queued_job_never_runs(self):
        store = self.make_store()  # worker not started yet
        job = store.create("testnovel", 1)
        cancelled = store.cancel(job["id"])
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertTrue(cancelled["finished_at"])
        store.start()
        time.sleep(3)  # worker polls claims every 2s; it must skip this job
        job = store.get(job["id"])
        self.assertEqual(job["status"], "cancelled", job)
        self.assertFalse((self.novel / "videos" / "ch001_youtube.mp4").exists())

    def test_cancel_before_launch_honoured(self):
        # command_fn cancels the job itself: cancel() flips status and writes
        # stop.requested BEFORE _run unlinks it. The launch must be aborted,
        # not strip the stop request and render anyway.
        store_holder = {}

        def cancelling_cmd(novel_id, chapter, platform="youtube"):
            store = store_holder["store"]
            running = [j for j in store.list() if j["status"] == "running"]
            store.cancel(running[0]["id"])
            return self.fake_command("ok")(novel_id, chapter, platform)

        self.store = JobStore(
            db_path=self.tmp / "jobs.db", command_fn=cancelling_cmd,
            progress_file=self.progress, stop_file=self.stop_file,
            root=self.root, log_dir=self.tmp / "logs")
        store_holder["store"] = self.store
        job = self.store.create("testnovel", 1)
        self.store.start()
        job = self.poll_job(self.store, job["id"], timeout=20)
        self.assertEqual(job["status"], "cancelled", job)
        self.assertEqual(job["stage"], "cancelled", job)
        self.assertTrue(job["finished_at"], job)
        self.assertFalse((self.novel / "videos" / "ch001_youtube.mp4").exists())

    def test_worker_survives_claim_errors(self):
        store = self.make_store()
        calls = [0]

        def flaky_claim():
            calls[0] += 1
            if calls[0] >= 3:
                store._stop.set()
                return None
            raise RuntimeError("database is locked")

        with mock.patch.object(store, "_claim_next", side_effect=flaky_claim):
            store._loop()  # must not raise; must keep retrying
        self.assertGreaterEqual(calls[0], 3)

    def test_store_restart_after_stop(self):
        store = self.make_store()
        store.start()
        store.stop()
        time.sleep(0.3)
        store.start()  # lifespan reuse: a stopped store must run again
        job = store.create("testnovel", 1)
        job = self.poll_job(store, job["id"])
        self.assertEqual(job["status"], "completed", job)

    def test_corrupt_db_set_aside_and_recreated(self):
        db = self.tmp / "j.db"
        db.write_bytes(b"this is not sqlite at all" * 10)
        self.store = JobStore(db_path=db, root=self.root,
                              progress_file=self.progress,
                              stop_file=self.stop_file,
                              log_dir=self.tmp / "logs")
        job = self.store.create("testnovel", 1)
        self.assertEqual(self.store.get(job["id"])["novel"], "testnovel")
        self.assertTrue(list(self.tmp.glob("j.db.corrupt-*")),
                        list(self.tmp.iterdir()))
        self.assertTrue(db.is_file())  # recreated, not the garbage bytes

    def test_find_output_chapter_matching(self):
        vids = self.novel / "videos"
        (vids / "ch012_youtube.mp4").write_bytes(b"x" * 10)
        # Chapter 1 must NOT match ch12's file (old unpadded glob did).
        self.assertIsNone(jobs_mod.find_output("testnovel", 1, root=self.root))
        found12 = jobs_mod.find_output("testnovel", 12, root=self.root)
        self.assertEqual(found12.name, "ch012_youtube.mp4")
        # Exact name is the producer's fresh publish; rotations are older.
        (vids / "ch001_youtube.mp4").write_bytes(b"e" * 10)
        (vids / "ch001_youtube.v1.mp4").write_bytes(b"v" * 10)
        self.assertEqual(jobs_mod.find_output(
            "testnovel", 1, root=self.root).name, "ch001_youtube.mp4")
        (vids / "ch001_youtube.mp4").unlink()
        self.assertEqual(jobs_mod.find_output(
            "testnovel", 1, root=self.root).name, "ch001_youtube.v1.mp4")
        # Missing novel / missing videos dir -> None, never raises.
        self.assertIsNone(jobs_mod.find_output("nope", 1, root=self.root))

    def test_sinners_world_apostrophe_path(self):
        # The real folder name: space + apostrophe ("Sinner's World").
        # novels.py treats that folder as the relocated legacy novel
        # (id sinners_world) as soon as it holds chapters -- no
        # characters.json needed, and no sinners_world_2 duplicate.
        folder = self.root / "novels" / "Sinner's World"
        (folder / "chapters").mkdir(parents=True)
        (folder / "videos").mkdir(parents=True)
        (folder / "scenes").mkdir(parents=True)
        (folder / "chapters" / "Chapter 1 - Rain.txt").write_text(
            "Rain over the city.", encoding="utf-8")

        def cmd(novel_id, chapter, platform="youtube"):
            out = folder / "videos" / "ch001_youtube.mp4"
            srt = folder / "videos" / "ch001_youtube.srt"
            return [sys.executable, "-c", FAKE_PRODUCER, str(out),
                    str(self.progress), str(srt), str(self.stop_file), "ok"]

        self.store = JobStore(db_path=self.tmp / "jobs.db", command_fn=cmd,
                              progress_file=self.progress,
                              stop_file=self.stop_file, root=self.root,
                              log_dir=self.tmp / "logs")
        from fastapi.testclient import TestClient
        app = server_mod.create_app(store=self.store, root=self.root,
                                    kit_dir=self.tmp / "kits")
        with TestClient(app) as client:
            novels = client.get("/api/novels").json()
            ids = [n["id"] for n in novels]
            self.assertIn("sinners_world", ids, novels)
            self.assertNotIn("sinners_world_2", ids, novels)
            self.assertEqual(
                client.get("/api/novels/sinners_world/chapters").json(), [1])
            r = client.post("/api/jobs",
                            json={"novel": "sinners_world", "chapter": 1})
            self.assertEqual(r.status_code, 202, r.text)
            job = self.poll_job(self.store, r.json()["job_id"])
            self.assertEqual(job["status"], "completed", job)
            self.assertIn("Sinner's World", job["output"])
            r = client.get(f"/api/jobs/{job['id']}/video")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.content, b"fake-mp4-bytes")
            r = client.get(f"/api/jobs/{job['id']}/kit")
            self.assertEqual(r.status_code, 200)  # scenes_dir etc. resolve

    def _ffmpeg_ok(self, cmd, **_kw):
        out = Path(cmd[-1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"cover-bytes")
        return mock.Mock(returncode=0, stdout="", stderr="")

    def test_concurrent_kit_builds_and_cache(self):
        # Complete kit (cover+srt+script, no "missing:") is cacheable;
        # an incomplete one rebuilds instead (see missing-cover test).
        (self.novel / "scenes" / "ch001.json").write_text("[]", encoding="utf-8")
        with mock.patch.object(clients, "llm_publish_copy", return_value=None), \
             mock.patch.object(server_mod.shutil, "which", return_value="ffmpeg"), \
             mock.patch.object(server_mod.subprocess, "run",
                               side_effect=self._ffmpeg_ok), \
             self.make_client() as client:
            job = self.run_completed_via_api(client)
            fresh = self.store.get(job["id"])
            kit_dir = self.tmp / "kits"
            with ThreadPoolExecutor(max_workers=4) as ex:
                dests = list(ex.map(
                    lambda _: server_mod.build_kit(
                        fresh, root=self.root, kit_dir=kit_dir), range(4)))
            self.assertEqual(len(set(dests)), 1, dests)
            dest = dests[0]
            self.assertTrue(dest.is_file())
            with zipfile.ZipFile(dest) as z:  # not corrupted by racing writers
                self.assertIn("ch001_youtube.mp4", z.namelist())
                self.assertIn("subs.srt", z.namelist())
                self.assertNotIn("missing:", z.read("copy.txt").decode())
            mtime = dest.stat().st_mtime_ns
            again = server_mod.build_kit(fresh, root=self.root, kit_dir=kit_dir)
            self.assertEqual(again, dest)
            self.assertEqual(dest.stat().st_mtime_ns, mtime)  # cache hit

    def test_kit_missing_cover_rebuilds_even_without_refresh(self):
        (self.novel / "scenes" / "ch001.json").write_text("[]", encoding="utf-8")
        with self.make_client() as client:
            job = self.run_completed_via_api(client)
            fresh = self.store.get(job["id"])
            kit_dir = self.tmp / "kits_missing"
            llm = mock.MagicMock(side_effect=[
                {"title": "First Title", "description": "d1", "hashtags": ["a"]},
                {"title": "Second Title", "description": "d2", "hashtags": ["b"]}])
            with mock.patch.object(clients, "llm_publish_copy", llm), \
                 mock.patch.object(server_mod.shutil, "which",
                                   return_value="ffmpeg"), \
                 mock.patch.object(
                     server_mod.subprocess, "run",
                     side_effect=subprocess.TimeoutExpired("ffmpeg", 120)):
                dest = server_mod.build_kit(
                    fresh, root=self.root, kit_dir=kit_dir)
            with zipfile.ZipFile(dest) as z:
                self.assertIn("missing: cover.jpg",
                              z.read("copy.txt").decode())
            # ffmpeg is back; no input changed, but the cached kit's
            # "missing:" makes it stale -> rebuild picks up the cover.
            with mock.patch.object(clients, "llm_publish_copy", llm), \
                 mock.patch.object(server_mod.shutil, "which",
                                   return_value="ffmpeg"), \
                 mock.patch.object(server_mod.subprocess, "run",
                                   side_effect=self._ffmpeg_ok):
                dest = server_mod.build_kit(
                    fresh, root=self.root, kit_dir=kit_dir)
            with zipfile.ZipFile(dest) as z:
                self.assertIn("Second Title", z.read("copy.txt").decode())
                self.assertIn("cover.jpg", z.namelist())

    def test_kit_survives_ffmpeg_timeout(self):
        with mock.patch.object(clients, "llm_publish_copy", return_value=None), \
             self.make_client() as client:
            job = self.run_completed_via_api(client)
            fresh = self.store.get(job["id"])
            with mock.patch.object(
                    server_mod.subprocess, "run",
                    side_effect=subprocess.TimeoutExpired("ffmpeg", 120)):
                dest = server_mod.build_kit(
                    fresh, root=self.root, kit_dir=self.tmp / "kits2")
            with zipfile.ZipFile(dest) as z:
                self.assertNotIn("cover.jpg", z.namelist())
                copy_txt = z.read("copy.txt").decode("utf-8")
            self.assertIn("missing: cover.jpg", copy_txt)

    def test_job_output_outside_videos_dir_not_served(self):
        with self.make_client() as client:
            job = self.run_completed_via_api(client)
            outside = self.tmp / "outside.mp4"
            outside.write_bytes(b"secret-bytes")
            self.store._update(job["id"], output=str(outside))
            self.assertEqual(
                client.get(f"/api/jobs/{job['id']}/video").status_code, 404)
            self.assertEqual(
                client.get(f"/api/jobs/{job['id']}/kit").status_code, 404)

    def test_quality_applied_at_launch_in_queue_order(self):
        events = self.tmp / "events.txt"
        events.write_text("", encoding="utf-8")
        out = self.novel / "videos" / "ch001_youtube.mp4"

        def cmd(novel_id, chapter, platform="youtube"):
            return [sys.executable, "-c", FAKE_RECORDING, str(out), str(events)]

        def applier(q):
            with open(events, "a", encoding="utf-8") as f:
                f.write(f"apply {q}\n")
            return True

        self.store = JobStore(
            db_path=self.tmp / "jobs.db", command_fn=cmd,
            progress_file=self.progress, stop_file=self.stop_file,
            root=self.root, quality_applier=applier,
            log_dir=self.tmp / "logs")
        j1 = self.store.create("testnovel", 1, quality="final")
        j2 = self.store.create("testnovel", 1, quality="fast")
        self.store.start()
        j1 = self.poll_job(self.store, j1["id"])
        j2 = self.poll_job(self.store, j2["id"])
        self.assertEqual(j1["status"], "completed", j1)
        self.assertEqual(j2["status"], "completed", j2)
        # Each job's quality is applied after the previous job finished and
        # immediately before its own producer launches -- never at click time.
        self.assertEqual(events.read_text(encoding="utf-8").splitlines(),
                         ["apply final", "run", "apply fast", "run"])
        self.assertEqual(self.store.get(j1["id"])["quality_applied"], 1)
        self.assertEqual(self.store.get(j2["id"])["quality_applied"], 1)

    def test_traversal_variants_404(self):
        (self.novel / "videos" / "ch001_youtube.mp4").write_bytes(b"x")
        secret = self.tmp / "secret.mp4"
        secret.write_bytes(b"secret-bytes")
        with self.make_client() as client:
            for path in ("/api/outputs/testnovel/..%5C..%5Csecret.mp4",
                         "/api/outputs/testnovel/%2e%2e%2f%2e%2e%2fsecret.mp4",
                         "/api/outputs/testnovel/....%2F....%2Fsecret.mp4"):
                r = client.get(path)
                self.assertEqual(r.status_code, 404, (path, r.status_code))
                self.assertNotIn(b"secret-bytes", r.content)

    def test_md_chapter_listed_and_accepted(self):
        (self.novel / "chapters" / "Chapter 2 - Next.md").write_text(
            "# Chapter 2\nIt continued.", encoding="utf-8")
        with self.make_client() as client:
            self.assertEqual(
                client.get("/api/novels/testnovel/chapters").json(), [1, 2])
            r = client.post("/api/jobs",
                            json={"novel": "testnovel", "chapter": 2})
            self.assertEqual(r.status_code, 202, r.text)

    def test_video_range_request(self):
        with self.make_client() as client:
            job = self.run_completed_via_api(client)
            r = client.get(f"/api/jobs/{job['id']}/video",
                           headers={"Range": "bytes=0-3"})
            self.assertEqual(r.status_code, 206)
            self.assertEqual(r.content, b"fake")  # b"fake-mp4-bytes"[:4]
            self.assertTrue(r.headers["content-range"].startswith("bytes 0-3/"))

    def test_progress_sync_rejects_stale_accepts_fresh(self):
        store = self.make_store()
        job = store.create("testnovel", 1)
        store._update(job["id"], status="running")

        def run_sync():
            halt = threading.Event()
            t = threading.Thread(
                target=store._sync_progress,
                args=(job["id"], halt, time.time()), daemon=True)
            t.start()
            time.sleep(0.7)
            halt.set()
            t.join(3)

        self.progress.write_text(json.dumps(
            {"phase": "ghost", "percent": 77, "detail": "old run",
             "heartbeat": time.time() - 3600}), encoding="utf-8")
        run_sync()
        self.assertIsNone(store.get(job["id"])["stage"])  # stale: ignored

        self.progress.write_text(json.dumps(
            {"phase": "stills", "percent": 42.5, "detail": "scene 3/6",
             "eta": "1m", "heartbeat": time.time()}), encoding="utf-8")
        run_sync()
        after = store.get(job["id"])
        self.assertEqual(after["stage"], "stills")
        self.assertEqual(after["progress"], 42)

    def test_grandchild_holding_stdout_does_not_block_job(self):
        out = self.novel / "videos" / "ch001_youtube.mp4"

        def cmd(novel_id, chapter, platform="youtube"):
            return [sys.executable, "-c", FAKE_HOLDPIPE, str(out)]

        self.store = JobStore(
            db_path=self.tmp / "jobs.db", command_fn=cmd,
            progress_file=self.progress, stop_file=self.stop_file,
            root=self.root, log_dir=self.tmp / "logs")
        job = self.store.create("testnovel", 1)
        t0 = time.time()
        self.store.start()
        job = self.poll_job(self.store, job["id"], timeout=20)
        elapsed = time.time() - t0
        self.assertEqual(job["status"], "completed", job)
        # Producer exits in ~1s; the grandchild holds the pipe for 8s.
        # Old pipe-reading loop would not finish before ~8s+startup.
        self.assertLess(elapsed, 7.0, f"job took {elapsed:.1f}s")

    def test_health_empty_and_null_cfg(self):
        h = clients.health({})
        self.assertEqual(h["llm"]["url"], "http://127.0.0.1:8080")
        self.assertEqual(h["tts"]["url"], "http://localhost:5003")
        h2 = clients.health({"llm_url": None, "comfyui_url": None,
                             "tts_url": None, "ffmpeg": None})
        self.assertEqual(h2["llm"]["url"], "http://127.0.0.1:8080")
        self.assertNotIn("None/", str(h2))


class ComparisonTests(AnimeAppCase):
    """Features borrowed from the comparison audit: batch range,
    storyboard status + still serving, dashboard scene redo, kit refresh,
    novel style reporting."""

    def _extra_chapters(self, *nums):
        for n in nums:
            (self.novel / "chapters" / f"Chapter {n}.txt").write_text(
                f"chapter {n} text", encoding="utf-8")

    def test_batch_range_creates_one_job_per_existing_chapter(self):
        self._extra_chapters(2, 3)
        with self.make_client() as client:
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1, "end_chapter": 3})
            self.assertEqual(r.status_code, 202)
            body = r.json()
            self.assertEqual([j["chapter"] for j in body["jobs"]], [1, 2, 3])
            self.assertEqual(len(body["job_ids"]), 3)
            self.assertEqual(body["job_id"], body["jobs"][0]["id"])  # compat

    def test_batch_validation(self):
        with self.make_client() as client:
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1, "end_chapter": 0})
            self.assertEqual(r.status_code, 422)
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1, "end_chapter": 500})
            self.assertEqual(r.status_code, 422)
            self.assertIn("200", r.json()["detail"])

    def test_scenes_status_and_still_serving(self):
        (self.novel / "scenes" / "ch001.json").write_text(json.dumps([
            {"scene_number": 1, "narration": "Hello world",
             "shot_size": "close-up", "mood": "tense",
             "animation_style": "noir",
             "characters": "aurore_lee nimrod"},
            {"scene_number": 2, "dialogue": "Hi there",
             "characters": ["aurore_lee"]},
        ]), encoding="utf-8")
        (self.novel / "images").mkdir(exist_ok=True)
        (self.novel / "images" / "ch001_s01_abc_00001_.png").write_bytes(b"png1")
        (self.novel / "voice").mkdir(exist_ok=True)
        (self.novel / "voice" / "ch001_s01.wav").write_bytes(b"wav")
        with self.make_client() as client:
            r = client.get("/api/novels/testnovel/chapters/1/scenes")
            self.assertEqual(r.status_code, 200)
            s1, s2 = r.json()["scenes"]
            self.assertTrue(s1["has_still"])
            self.assertTrue(s1["still"].endswith(".png"))
            self.assertTrue(s1["has_voice"])
            self.assertFalse(s1["has_clip"])
            self.assertEqual(s1["characters"], ["aurore_lee", "nimrod"])
            self.assertEqual(s1["animation_style"], "noir")
            self.assertEqual(s2["animation_style"], "")
            self.assertFalse(s2["has_still"])
            self.assertEqual(s2["line"], "Hi there")

            r = client.get("/api/novels/testnovel/media/images/"
                           + s1["still"])
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.content, b"png1")
            r = client.get("/api/novels/testnovel/media/images/..%2Fsecret.png")
            self.assertEqual(r.status_code, 404)
            r = client.get("/api/novels/testnovel/chapters/99/scenes")
            self.assertEqual(r.status_code, 404)

    def test_studio_and_settings_are_native_single_sidebar(self):
        # One app sidebar, no nested dashboard: Studio (readiness/problems)
        # and Settings are native tabs; no iframe or full-screen text.
        with self.make_client() as client:
            r = client.get("/")
            self.assertEqual(r.status_code, 200)
            html = r.text
        self.assertNotIn("<iframe", html)
        self.assertNotIn("8000/v3", html)
        self.assertNotIn("open full-screen", html)
        for marker in ('data-view="create"', 'data-view="storyboard"',
                       'data-view="history"', 'data-view="studio"',
                       'data-view="settings"', 'data-view="connect"',
                       'id="ready-check"', 'id="problems-refresh"',
                       'id="settings-form"', 'id="preset-best"',
                       'id="watch-player"', 'id="delete-novel-btn"',
                       'id="studio-render"', 'id="studio-phase"',
                       'id="studio-scenes-body"', 'id="import-file"',
                       'data-style-key', 'set-style-grid',
                       'id="studio-sub"', 'data-studio-panel="panel-studio-scenes"',
                       'data-studio-panel="panel-problems"',
                       'id="rename-novel-btn"', 'id="rename-row"',
                       'id="style-gallery"', 'id="style-preview-create"',
                       'id="studio-scene-style-img"', 'id="api-preset-hosted"',
                       'data-view="projects"', 'id="panel-projects"',
                       'id="projects-list"'):
            self.assertIn(marker, html)
        # Sidebar order pinned: Create1 Storyboard2 Studio3 History4
        # Projects5 Settings6 Connect7; VIEWS order drives keyboard 1..7.
        self.assertLess(html.index('data-view="studio"'),
                        html.index('data-view="history"'))
        self.assertLess(html.index('data-view="history"'),
                        html.index('data-view="projects"'))
        self.assertLess(html.index('data-view="projects"'),
                        html.index('data-view="connect"'))
        self.assertIn('["create", "storyboard", "studio", "history", '
                      '"projects", "settings", "connect"]', html)

    def test_style_reference_images_route(self):
        with self.make_client() as client:
            for name in ("cinematic", "retro-cel", "painterly", "gothic",
                         "noir", "soft", "chibi", "pixar3d", "stickman",
                         "flat-vector", "claymation", "pixel"):
                r = client.get(f"/static/styles/{name}.jpg")
                self.assertEqual(r.status_code, 200, name)
                self.assertTrue(r.headers["content-type"].startswith("image/jpeg"),
                                r.headers["content-type"])
                self.assertTrue(len(r.content) > 0, name)
            self.assertEqual(client.get("/static/styles/evil.jpg").status_code, 404)

    def test_desktop_bad_port_fails_cleanly(self):
        import subprocess as _sp
        desktop = Path(__file__).resolve().parent / "desktop.py"
        env = dict(os.environ, ANIME_APP_PORT="99999")
        r = _sp.run([sys.executable, str(desktop), "--smoke"],
                    capture_output=True, text=True, env=env, timeout=120)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_delete_novel_removes_folder(self):
        with self.make_client() as client:
            r = client.delete("/api/novels/testnovel")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["deleted"], "testnovel")
            self.assertFalse(self.novel.exists())
            self.assertEqual(client.get("/api/novels/testnovel/chapters").status_code, 404)
            self.assertEqual(client.delete("/api/novels/testnovel").status_code, 404)

    def test_delete_novel_refused_while_foreign_render_alive(self):
        with mock.patch.object(jobs_mod, "foreign_render_alive",
                               return_value=True), \
             self.make_client() as client:
            r = client.delete("/api/novels/testnovel")
            self.assertEqual(r.status_code, 409, r.text)
            self.assertTrue(self.novel.is_dir())  # untouched

    def test_delete_novel_restores_folder_if_render_starts_mid_delete(self):
        # Pre-check clear, re-check after the trash rename sees a live
        # foreign render -> folder restored, no trash sibling left.
        with mock.patch.object(jobs_mod, "foreign_render_alive",
                               side_effect=[False, True]), \
             self.make_client() as client:
            r = client.delete("/api/novels/testnovel")
            self.assertEqual(r.status_code, 409, r.text)
            self.assertTrue((self.novel / "novel.json").is_file())
            leftovers = [p.name for p in self.novel.parent.iterdir()
                         if "trash" in p.name]
            self.assertEqual(leftovers, [])

    def test_rename_novel_changes_title_keeps_id(self):
        with self.make_client() as client:
            r = client.post("/api/novels/testnovel/rename",
                            json={"title": "  Renamed Novel  "})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json(), {"id": "testnovel",
                                        "title": "Renamed Novel"})
            self.assertTrue(self.novel.is_dir())  # folder/id unchanged
            titles = {n["id"]: n["title"] for n in client.get("/api/novels").json()}
            self.assertEqual(titles["testnovel"], "Renamed Novel")
            data = json.loads((self.novel / "novel.json").read_text(
                encoding="utf-8"))
            self.assertEqual(data["art_direction"], {"style": "gothic"})
            self.assertEqual(client.post(
                "/api/novels/testnovel/rename",
                json={"title": "   "}).status_code, 422)
            self.assertEqual(client.post(
                "/api/novels/nope/rename",
                json={"title": "Whatever"}).status_code, 404)

    def _scenes_file(self, entries, chapter=1):
        (self.novel / "scenes" / f"ch{chapter:03d}.json").write_text(
            json.dumps(entries), encoding="utf-8")

    def test_redo_proxies_dashboard(self):
        self._scenes_file([{"scene_number": 1}, {"scene_number": 2}])
        calls = {}

        class FakeResp:
            status_code = 200
            def json(self):
                return {"ok": True, "task_id": "t1"}

        def fake_post(url, json=None, timeout=None):
            calls["url"] = url
            calls["json"] = json
            return FakeResp()

        with mock.patch.object(clients.httpx, "post", fake_post), \
             self.make_client() as client:
            r = client.post("/api/scenes/redo", json={
                "novel": "testnovel", "chapter": 1, "scene": 2})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(calls["json"],
                             {"chapter": 1, "scene": 2, "novel": "testnovel"})
            self.assertTrue(calls["url"].endswith("/api/redo"))

        def boom(url, json=None, timeout=None):
            raise clients.httpx.ConnectError("refused")

        with mock.patch.object(clients.httpx, "post", boom), \
             self.make_client() as client:
            r = client.post("/api/scenes/redo", json={
                "novel": "testnovel", "chapter": 1, "scene": 2})
            self.assertEqual(r.status_code, 502)
            self.assertIn("dashboard", r.json()["detail"])

    def test_kit_refresh_rebuilds(self):
        copies = [{"title": "First Title", "description": "d1", "hashtags": ["a"]},
                  {"title": "Second Title", "description": "d2", "hashtags": ["b"]}]
        with mock.patch.object(clients, "llm_publish_copy",
                               side_effect=copies), \
             self.make_client() as client:
            job_id = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1}).json()["job_id"]
            deadline = time.time() + 30
            while time.time() < deadline:
                if client.get(f"/api/jobs/{job_id}").json()["status"] == "completed":
                    break
                time.sleep(0.3)
            kit = self.tmp / "kits" / f"{job_id}.zip"
            r = client.get(f"/api/jobs/{job_id}/kit")
            self.assertEqual(r.status_code, 200, r.text)
            # Served kits are deleted after serve, so parse the body.
            self.assertFalse(kit.exists())
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                self.assertIn("First Title", z.read("copy.txt").decode())
                mp4 = z.getinfo("ch001_youtube.mp4")
                self.assertEqual(mp4.compress_type, zipfile.ZIP_STORED)
            r = client.get(f"/api/jobs/{job_id}/kit?refresh=1")
            self.assertEqual(r.status_code, 200, r.text)
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                self.assertIn("Second Title", z.read("copy.txt").decode())

    def test_kit_range_request_preserves_kit(self):
        with mock.patch.object(clients, "llm_publish_copy",
                               return_value=None), \
             self.make_client() as client:
            job_id = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1}).json()["job_id"]
            deadline = time.time() + 30
            while time.time() < deadline:
                if client.get(f"/api/jobs/{job_id}").json()["status"] == "completed":
                    break
                time.sleep(0.3)
            kit = self.tmp / "kits" / f"{job_id}.zip"
            r = client.get(f"/api/jobs/{job_id}/kit",
                           headers={"Range": "bytes=0-3"})
            self.assertEqual(r.status_code, 206, r.text)
            self.assertTrue(kit.exists(), "range probe must not consume the kit")
            r = client.get(f"/api/jobs/{job_id}/kit")
            self.assertEqual(r.status_code, 200, r.text)
            self.assertFalse(kit.exists(), "plain GET consumes the one-shot kit")

    def test_kit_head_probe_does_not_build(self):
        with mock.patch.object(clients, "llm_publish_copy",
                               return_value=None) as copy_mock, \
             self.make_client() as client:
            job_id = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1}).json()["job_id"]
            deadline = time.time() + 30
            while time.time() < deadline:
                if client.get(f"/api/jobs/{job_id}").json()["status"] == "completed":
                    break
                time.sleep(0.3)
            # GET-only route 405s HEAD at the router, so a probe can
            # never trigger the expensive build in the first place.
            r = client.head(f"/api/jobs/{job_id}/kit")
            self.assertEqual(r.status_code, 405, r.text)
            copy_mock.assert_not_called()  # no build happened at all

    def test_batch_skips_missing_requires_start_and_validates_first(self):
        self._extra_chapters(3)  # novel now has chapters 1 and 3, not 2
        with self.make_client() as client:
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1, "end_chapter": 3})
            self.assertEqual(r.status_code, 202)
            self.assertEqual([j["chapter"] for j in r.json()["jobs"]], [1, 3])
            # Start chapter missing -> 404 even though chapter 3 exists.
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 2, "end_chapter": 3})
            self.assertEqual(r.status_code, 404)
            # Malformed range (422) is reported before existence (404).
            r = client.post("/api/jobs", json={
                "novel": "nope", "chapter": 5, "end_chapter": 1})
            self.assertEqual(r.status_code, 422)
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 99, "end_chapter": 300})
            self.assertEqual(r.status_code, 422)
            # Cap counts the span: 1..500 is too large even though only
            # chapters 1 and 3 exist in it (cap raised 25 -> 200 once the
            # token bucket landed in the worker, per plan #9 sequencing).
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1, "end_chapter": 500})
            self.assertEqual(r.status_code, 422)
            self.assertIn("500", r.json()["detail"])

    def test_batch_quality_and_equal_endpoints(self):
        self._extra_chapters(2, 3)
        with self.make_client() as client:
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1, "end_chapter": 1,
                "quality": "final"})
            self.assertEqual([j["chapter"] for j in r.json()["jobs"]], [1])
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1, "end_chapter": 3,
                "quality": "final"})
            self.assertEqual(r.status_code, 202)
            self.assertEqual([j["quality"] for j in r.json()["jobs"]],
                             ["final", "final", "final"])

    def test_batch_empty_targets_404_not_500(self):
        # Chapter files vanishing between the existence check and the
        # range scan must not become an IndexError on jobs[0].
        with mock.patch.object(server_mod, "chapter_numbers", return_value=[]), \
             self.make_client() as client:
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1, "end_chapter": 3})
            self.assertEqual(r.status_code, 404)

    def test_scenes_weird_numbers_and_characters_do_not_500(self):
        self._scenes_file([
            {"scene_number": "abc", "narration": "a", "characters": None},
            {"scene_number": None, "narration": "b", "characters": 5},
            {"scene_number": -7, "narration": "c", "characters": {"x": 1}},
            {"narration": "d", "characters": [1, "aurore"]},
            "not-a-dict",
            {"scene_number": 2.0, "narration": 123,
             "characters": "aurore lee"},
        ])
        (self.novel / "images").mkdir(exist_ok=True)
        for name in ("ch001_s01_a.png", "ch001_s02_c.png", "ch001_s04_b.png"):
            (self.novel / "images" / name).write_bytes(b"png")
        with self.make_client() as client:
            r = client.get("/api/novels/testnovel/chapters/1/scenes")
            self.assertEqual(r.status_code, 200, r.text)
            scenes = r.json()["scenes"]
            # junk scene_number -> positional; null/-7 likewise; 2.0 -> 2
            self.assertEqual([s["scene"] for s in scenes], [1, 2, 3, 4, 2])
            self.assertEqual([s["characters"] for s in scenes],
                             [[], [], [], ["1", "aurore"], ["aurore", "lee"]])
            self.assertEqual([s["has_still"] for s in scenes],
                             [True, True, False, True, True])
            self.assertEqual(scenes[-1]["line"], "123")

    def test_scenes_newest_still_tiebreak_exclusions_and_clips(self):
        self._scenes_file([{"scene_number": n} for n in (1, 2, 3, 4, 5)])
        img = self.novel / "images"
        img.mkdir(exist_ok=True)
        t = time.time()
        files = {
            "ch001_s01_old.png": t - 100, "ch001_s01_new.png": t,
            "ch001_s01b_newest.png": t + 100, "ch001_s01c_new.png": t + 50,
            "ch001_s02_aaa.png": t, "ch001_s02_bbb.png": t,
        }
        for name, mt in files.items():
            p = img / name
            p.write_bytes(b"png")
            os.utime(p, (mt, mt))
        for name in ("ch001_scenean03.mp4", "ch001_h304.mp4",
                     "ch001_ltx05.mp4"):
            (img / name).write_bytes(b"mp4")
        with self.make_client() as client:
            scenes = client.get(
                "/api/novels/testnovel/chapters/1/scenes").json()["scenes"]
            self.assertTrue(scenes[0]["still"].endswith("s01_new.png"), scenes[0])
            # Equal mtimes: dashboard workbench picks max by (mtime, name).
            self.assertTrue(scenes[1]["still"].endswith("s02_bbb.png"), scenes[1])
            self.assertEqual([s["has_clip"] for s in scenes],
                             [False, False, True, True, True])

    def test_scenes_many_entries(self):
        self._scenes_file([{"scene_number": n + 1, "narration": f"s{n}"}
                           for n in range(120)])
        with self.make_client() as client:
            r = client.get("/api/novels/testnovel/chapters/1/scenes")
            self.assertEqual(r.status_code, 200)
            scenes = r.json()["scenes"]
            self.assertEqual(len(scenes), 120)
            self.assertEqual(scenes[-1]["scene"], 120)

    def test_media_route_extensions_traversal_and_symlink(self):
        img = self.novel / "images"
        (img / "sub").mkdir(parents=True)
        (img / "ch001_s01_x.png").write_bytes(b"png")
        (img / "ch001_s01_y.PNG").write_bytes(b"png-upper")
        (img / "secret.txt").write_bytes(b"secret")
        (img / "movie.mp4").write_bytes(b"movie")
        (img / "sub" / "inner.png").write_bytes(b"inner")
        outside = self.tmp / "outside.png"
        outside.write_bytes(b"outside-secret")
        with self.make_client() as client:
            base = "/api/novels/testnovel/media/images/"
            r = client.get(base + "ch001_s01_x.png")
            self.assertEqual((r.status_code, r.content), (200, b"png"))
            if os.name == "nt":  # NTFS is case-insensitive; POSIX is not
                r = client.get(base + "ch001_s01_y.PNG")
                self.assertEqual((r.status_code, r.content), (200, b"png-upper"))
            for path in ("secret.txt", "movie.mp4", "sub%2Finner.png",
                         "..%2Fsecret.png", "..%5C..%5Csecret.png",
                         "%2e%2e%2foutside.png", "ch001_s01_x.png%00.png"):
                r = client.get(base + path)
                self.assertEqual(r.status_code, 404, path)
                self.assertNotIn(b"secret", r.content)
            try:
                os.symlink(outside, img / "ch001_s01_link.png")
            except (OSError, NotImplementedError):
                pass  # no symlink privilege on this box; resolve() check is code-read
            else:
                r = client.get(base + "ch001_s01_link.png")
                self.assertEqual(r.status_code, 404)
                self.assertNotIn(b"outside-secret", r.content)

    def _dashboard_fake(self, status, body=None, text="", raises_json=False):
        calls = []

        class FakeResp:
            status_code = status
            def json(self):
                if raises_json:
                    raise ValueError("not json")
                return body

        def fake_post(url, json=None, timeout=None):
            calls.append((url, json))
            resp = FakeResp()
            resp.text = text
            return resp
        return fake_post, calls

    def test_redo_started_false_passthrough(self):
        self._scenes_file([{"scene_number": 1}, {"scene_number": 2}])
        fake, _calls = self._dashboard_fake(
            200, {"started": False, "reason": "a task is already running"})
        with mock.patch.object(clients.httpx, "post", fake), \
             self.make_client() as client:
            r = client.post("/api/scenes/redo", json={
                "novel": "testnovel", "chapter": 1, "scene": 2})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json(), {"started": False,
                                        "reason": "a task is already running"})

    def test_redo_non200_detail_and_status_sanitized(self):
        self._scenes_file([{"scene_number": 1}, {"scene_number": 2}])
        cases = [
            # slowapi answers {"error": ...}, not {"detail": ...}
            ((429, {"error": "Rate limit exceeded"}), 429, "Rate limit"),
            ((302, {"detail": "elsewhere"}), 502, "elsewhere"),
            ((201, {"started": True}), 502, "201"),
            ((503, ["down", "busy"]), 503, "down"),
        ]
        for (status, body), want_status, want_text in cases:
            fake, _ = self._dashboard_fake(status, body)
            with mock.patch.object(clients.httpx, "post", fake), \
                 self.make_client() as client:
                r = client.post("/api/scenes/redo", json={
                    "novel": "testnovel", "chapter": 1, "scene": 1})
                self.assertEqual(r.status_code, want_status, (status, r.text))
                self.assertIn(want_text, r.json()["detail"])

    def test_redo_nonjson_dashboard_body(self):
        self._scenes_file([{"scene_number": 1}])
        fake, _ = self._dashboard_fake(200, text="not json", raises_json=True)
        with mock.patch.object(clients.httpx, "post", fake), \
             self.make_client() as client:
            r = client.post("/api/scenes/redo", json={
                "novel": "testnovel", "chapter": 1, "scene": 1})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["detail"], "not json")
        fake, _ = self._dashboard_fake(500, text="oops", raises_json=True)
        with mock.patch.object(clients.httpx, "post", fake), \
             self.make_client() as client:
            r = client.post("/api/scenes/redo", json={
                "novel": "testnovel", "chapter": 1, "scene": 1})
            self.assertEqual(r.status_code, 500)
            self.assertIn("oops", r.json()["detail"])

    def test_redo_local_validation_blocks_proxy(self):
        self._scenes_file([{"scene_number": 1}, {"scene_number": 2}])
        fake, calls = self._dashboard_fake(200, {"started": True})
        with mock.patch.object(clients.httpx, "post", fake), \
             self.make_client() as client:
            r = client.post("/api/scenes/redo", json={
                "novel": "nope", "chapter": 1, "scene": 1})
            self.assertEqual(r.status_code, 404)
            r = client.post("/api/scenes/redo", json={
                "novel": "testnovel", "chapter": 99, "scene": 1})
            self.assertEqual(r.status_code, 404)
            r = client.post("/api/scenes/redo", json={
                "novel": "testnovel", "chapter": 1, "scene": 9})
            self.assertEqual(r.status_code, 422)
            self.assertIn("out of range", r.json()["detail"])
            (self.novel / "scenes" / "ch001.json").unlink()
            r = client.post("/api/scenes/redo", json={
                "novel": "testnovel", "chapter": 1, "scene": 1})
            self.assertEqual(r.status_code, 404)
            (self.novel / "scenes" / "ch001.json").write_text(
                "{not json", encoding="utf-8")
            r = client.post("/api/scenes/redo", json={
                "novel": "testnovel", "chapter": 1, "scene": 1})
            self.assertEqual(r.status_code, 422)
            self.assertIn("unparsable", r.json()["detail"])
            self.assertEqual(calls, [])  # dashboard never spent a call

    def test_redo_refused_while_own_job_active(self):
        self._scenes_file([{"scene_number": 1}])
        self.store = self.make_store()  # worker deliberately not started
        job = self.store.create("testnovel", 1)  # stays queued
        fake, calls = self._dashboard_fake(200, {"started": True})
        app = server_mod.create_app(store=self.store, root=self.root,
                                    kit_dir=self.tmp / "kits")
        from fastapi.testclient import TestClient
        with mock.patch.object(clients.httpx, "post", fake):
            client = TestClient(app)  # no lifespan: queued job cannot run off
            r = client.post("/api/scenes/redo", json={
                "novel": "testnovel", "chapter": 1, "scene": 1})
        self.assertEqual(r.status_code, 409, r.text)
        self.assertIn("queued or running", r.json()["detail"])
        self.assertEqual(calls, [])
        self.assertEqual(self.store.get(job["id"])["status"], "queued")

    def test_has_active_tracks_queue(self):
        store = self.make_store()
        self.assertFalse(store.has_active())
        job = store.create("testnovel", 1)
        self.assertTrue(store.has_active())
        store.cancel(job["id"])
        self.assertFalse(store.has_active())
        store._procs["ghost"] = object()  # cancelled job's lingering producer
        self.assertTrue(store.has_active())
        store._procs.clear()
        self.assertFalse(store.has_active())

    def test_kit_concurrent_refresh_and_locked_replace_fallback(self):
        copy = {"title": "T", "description": "d", "hashtags": ["a"]}
        with mock.patch.object(clients, "llm_publish_copy",
                               return_value=copy), \
             self.make_client() as client:
            job = self.run_completed_via_api(client)
            fresh = self.store.get(job["id"])
            kit_dir = self.tmp / "kits"
            with ThreadPoolExecutor(max_workers=4) as ex:
                dests = list(ex.map(
                    lambda i: server_mod.build_kit(
                        fresh, root=self.root, kit_dir=kit_dir,
                        refresh=bool(i % 2)), range(4)))
            dest = dests[0]
            with zipfile.ZipFile(dest) as z:
                self.assertIn("ch001_youtube.mp4", z.namelist())
            # Windows: a reader holds dest open, every replace is denied --
            # refresh must fall back to the cached kit, not 500 or corrupt.
            with mock.patch.object(
                    clients, "llm_publish_copy",
                    return_value={**copy, "title": "Should Not Land"}), \
                 mock.patch.object(Path, "replace",
                                   side_effect=PermissionError("locked")):
                got = server_mod.build_kit(fresh, root=self.root,
                                           kit_dir=kit_dir, refresh=True)
            self.assertEqual(got, dest)
            with zipfile.ZipFile(dest) as z:
                self.assertNotIn("Should Not Land",
                                 z.read("copy.txt").decode())
            self.assertEqual(list(kit_dir.glob("*.tmp")), [])

    def test_novel_style_reported(self):
        with self.make_client() as client:
            novels = client.get("/api/novels").json()
            me = [n for n in novels if n["id"] == "testnovel"][0]
            self.assertEqual(me["style"], "gothic")


class DedupeTests(AnimeAppCase):
    def test_create_many_dedupes_active_and_is_atomic(self):
        store = JobStore(db_path=self.tmp / "j.db", root=self.root,
                         progress_file=self.progress, stop_file=self.stop_file,
                         log_dir=self.tmp / "logs")
        first = store.create("testnovel", 1)  # stays queued: no worker
        jobs, deduped = store.create_many(
            [("testnovel", 1, "fast"), ("testnovel", 2, "fast"),
             ("testnovel", 2, "fast")])
        self.assertEqual(deduped, [1, 2])
        self.assertEqual([j["chapter"] for j in jobs], [1, 2, 2])
        self.assertEqual(jobs[0]["id"], first["id"])
        self.assertEqual(jobs[1]["id"], jobs[2]["id"])
        self.assertEqual(store.find_active("testnovel", 1)["id"], first["id"])
        self.assertEqual(len(store.list(limit=10)), 2)

    def test_create_many_dedupes_only_same_platform_and_kind(self):
        store = JobStore(db_path=self.tmp / "j.db", root=self.root,
                         progress_file=self.progress, stop_file=self.stop_file,
                         log_dir=self.tmp / "logs")
        jobs, deduped = store.create_many([
            ("testnovel", 1, "fast", "youtube", "render"),
            ("testnovel", 1, "fast", "tiktok", "render"),
            ("testnovel", 1, "fast", "youtube", "continue"),
            ("testnovel", 1, "fast", "youtube", "render")])
        self.assertEqual(deduped, [1])  # only the exact repeat dedupes
        self.assertEqual(len({j["id"] for j in jobs}), 3)
        self.assertEqual(jobs[3]["id"], jobs[0]["id"])
        self.assertEqual(jobs[3]["platform"], "youtube")
        self.assertEqual(jobs[1]["platform"], "tiktok")
        self.assertEqual(jobs[2]["kind"], "continue")

    def test_list_running_first_then_queued_then_terminal(self):
        store = JobStore(db_path=self.tmp / "j.db", root=self.root,
                         progress_file=self.progress, stop_file=self.stop_file,
                         log_dir=self.tmp / "logs")
        running = store.create("testnovel", 1)
        store._update(running["id"], status="running")
        made = [store.create("testnovel", ch) for ch in range(2, 57)]
        terminal = made[::2]
        for j in terminal:
            store._update(j["id"], status="completed")
        queued = [j for j in made if j not in terminal]
        rows = store.list(limit=50)
        self.assertEqual(rows[0]["id"], running["id"])  # oldest, still first
        self.assertEqual([r["id"] for r in rows[1:1 + len(queued)]],
                         [j["id"] for j in queued])  # queued oldest-first
        self.assertEqual(rows[1 + len(queued)]["status"], "completed")
        self.assertEqual(len(rows), 50)  # terminal fills the window
        # Actives may exceed the limit: all of them come back anyway.
        narrow = store.list(limit=2)
        self.assertEqual(len(narrow), 1 + len(queued))
        self.assertEqual(narrow[0]["id"], running["id"])

    def test_api_double_submit_returns_existing_job(self):
        with self.make_client(mode="sleep") as client:
            r1 = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1})
            self.assertEqual(r1.status_code, 202)
            deadline = time.time() + 15
            while time.time() < deadline:
                j = client.get(f"/api/jobs/{r1.json()['job_id']}").json()
                if j["status"] == "running":
                    break
                time.sleep(0.2)
            r2 = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1})
            self.assertEqual(r2.json()["job_id"], r1.json()["job_id"])
            self.assertEqual(r2.json()["deduplicated"], [1])
            client.post(f"/api/jobs/{r1.json()['job_id']}/cancel")


class SetupTests(AnimeAppCase):
    """Installer first-run: detect installed models, apply config, start
    services only when down (never relaunch a serving model)."""

    def _setup_world(self):
        root = self.tmp / "inst"
        scripts = root / "anime_app" / "hermes-skill" / "scripts"
        scripts.mkdir(parents=True)
        (scripts / "config.template.json").write_text(json.dumps({
            "llm_exe": "__HOME__/llama-server/llama-cpp/llama-server.exe",
            "llm_gguf": "__HOME__/llama-server/models/m.gguf",
            "comfy_exe": "__HOME__/missing/comfy.exe",
            "comfyui_output": "__HOME__/AppData/Local/Comfy-Desktop/"
                              "ComfyUI-Shared/output",
            "quality": "fast",
            "nested": {"p": "__ROOT__/videos"},
        }), encoding="utf-8")
        (scripts / "launch_llm.py").write_text("# stub launcher\n", encoding="utf-8")
        home = self.tmp / "home"
        (home / "llama-server" / "llama-cpp").mkdir(parents=True)
        (home / "llama-server" / "llama-cpp" / "llama-server.exe").write_bytes(b"x")
        (home / "llama-server" / "models").mkdir(parents=True)
        (home / "llama-server" / "models" / "m.gguf").write_bytes(b"x")
        (home / "AppData" / "Local" / "Comfy-Desktop" / "ComfyUI-Shared"
         / "output").mkdir(parents=True)
        (home / "AppData" / "Local" / "Comfy-Desktop" / "ComfyUI-Shared"
         / "input").mkdir(parents=True)
        return root, home

    def test_detect_finds_installed_models(self):
        root, home = self._setup_world()
        import setup as setup_mod
        d = setup_mod.detect(root=root, cfg={}, home=home)
        self.assertTrue(d["llm_gguf"].endswith("m.gguf"), d)
        self.assertTrue(d["llama_exe"].endswith("llama-server.exe"), d)
        self.assertIn("ComfyUI-Shared", d["comfyui_output"])
        self.assertEqual(d["config_state"], "missing")
        self.assertIn("torch", d["tts_deps"])

    def test_apply_substitutes_backs_up_and_warns(self):
        root, home = self._setup_world()
        import setup as setup_mod
        cfg, warnings = setup_mod.apply(root=root, fields={}, home=home)
        self.assertEqual(cfg["nested"]["p"], str(root / "videos"))
        self.assertNotIn("__HOME__", json.dumps(cfg))
        self.assertTrue(any("comfy_exe" in w for w in warnings), warnings)
        self.assertTrue((root / "chapters").is_dir())
        self.assertTrue((root / "novels" / "index.json").is_file())
        cfg2, _ = setup_mod.apply(root=root, fields={"quality": "final"}, home=home)
        self.assertEqual(cfg2["quality"], "final")
        self.assertTrue((root / "anime_app" / "hermes-skill" / "scripts"
                         / "config.json.bak-animeapp").is_file())

    def test_apply_tolerates_bom_template(self):
        # PS 5.1 wrote the template with a UTF-8 BOM once; json.loads rejects
        # that ("Unexpected UTF-8 BOM"). utf-8-sig reads must tolerate both.
        root, home = self._setup_world()
        tpl = root / "anime_app" / "hermes-skill" / "scripts" / "config.template.json"
        tpl.write_bytes(b"\xef\xbb\xbf" + tpl.read_bytes())
        import setup as setup_mod
        cfg, _ = setup_mod.apply(root=root, fields={}, home=home)
        self.assertTrue(cfg["llm_gguf"].endswith("m.gguf"))

    def test_ref_reason_is_specific(self):
        root, home = self._setup_world()
        import setup as setup_mod
        cosy = root / "cosy-server"
        cosy.mkdir(parents=True, exist_ok=True)
        (cosy / "ref.json").write_text(json.dumps({
            "text": "hello", "wav": "missing.wav",
            "hybrid_prompt": "cosy-server/hybrid.wavprompt"}), encoding="utf-8")
        d = setup_mod.detect(root=root, cfg={}, home=home)
        self.assertFalse(d["tts_ref_ready"])
        self.assertIn("hybrid prompt file missing", d["tts_ref_reason"])
        (cosy / "hybrid.wavprompt").write_bytes(b"x")
        d = setup_mod.detect(root=root, cfg={}, home=home)
        self.assertTrue(d["tts_ref_ready"])
        self.assertEqual(d["tts_ref_reason"], "")

    def test_comfy_headless_preferred_over_gui_exe(self):
        root, home = self._setup_world()
        import setup as setup_mod
        inst = (home / "AppData" / "Local" / "Comfy-Desktop"
                / "ComfyUI-Installs" / "Inst")
        (inst / "ComfyUI").mkdir(parents=True)
        (inst / "ComfyUI" / "main.py").write_text("# stub", encoding="utf-8")
        (inst / "standalone-env").mkdir(parents=True)
        (inst / "standalone-env" / "python.exe").write_bytes(b"x")
        gui = home / "comfy.exe"
        gui.write_bytes(b"x")
        d = setup_mod.detect(root=root, cfg={}, home=home)
        self.assertTrue(d["comfy_headless"]["python"].endswith("python.exe"), d)
        calls = []

        def fake_spawn(cmd, cwd, log):
            calls.append((cmd, cwd))
            return object()

        def health(_cfg):
            return {"comfyui": {"ok": False}}

        setup_mod.start_services(root=root, want={"comfyui": True},
                                 cfg={"comfy_exe": str(gui)},
                                 spawn=fake_spawn, health_fn=health, home=home,
                                 comfy_exists_fn=lambda: False)
        self.assertEqual(calls[0][0][2:], ["--listen", "127.0.0.1",
                                           "--port", "8188"])
        self.assertTrue(calls[0][0][1].endswith("main.py"))

    def test_start_services_branches(self):
        root, home = self._setup_world()
        import setup as setup_mod
        exe = home / "llama-server" / "llama-cpp" / "llama-server.exe"
        gguf = home / "llama-server" / "models" / "m.gguf"
        comfy_exe = home / "comfy.exe"
        comfy_exe.write_bytes(b"x")
        cfg = {"llm_exe": str(exe), "llm_gguf": str(gguf),
               "comfy_exe": str(comfy_exe)}
        calls = []

        def fake_spawn(cmd, cwd, log):
            calls.append((cmd, cwd))
            return object()

        def health(_cfg):
            return {"llm": {"ok": False}, "tts": {"ok": True},
                    "comfyui": {"ok": False}, "dashboard": {"ok": True}}

        r = setup_mod.start_services(root=root, want={"llama": True, "tts": True,
                                                      "comfyui": True,
                                                      "dashboard": True},
                                     cfg=cfg, spawn=fake_spawn,
                                     health_fn=health, home=home,
                                     comfy_exists_fn=lambda: False)
        self.assertEqual(r["started"], ["llama", "comfyui"])
        self.assertEqual([s["service"] for s in r["skipped"]],
                         ["tts", "dashboard"])
        self.assertEqual(r["errors"], [])
        self.assertTrue(calls[0][0][-1].endswith("launch_llm.py"), calls)
        self.assertEqual(calls[1][0], [str(comfy_exe)])  # no cache -> GUI exe

        # Recorded launch recipe present -> powershell replay wins.
        (root / ".comfy_launch.json").write_text("{}", encoding="utf-8")
        (root / "comfy_launch.ps1").write_text("# stub", encoding="utf-8")
        calls.clear()
        setup_mod.start_services(root=root, want={"comfyui": True}, cfg=cfg,
                                 spawn=fake_spawn, health_fn=health, home=home,
                                 comfy_exists_fn=lambda: False)
        self.assertEqual(calls[0][0][0], "powershell")

        # Missing llama files -> guided error, no spawn.
        calls.clear()
        r = setup_mod.start_services(root=root, want={"llama": True},
                                     cfg={"llm_exe": "", "llm_gguf": ""},
                                     spawn=fake_spawn, health_fn=health,
                                     home=home)
        self.assertEqual(calls, [])
        self.assertIn("Connect models", r["errors"][0]["error"])

    def _add_template_keys(self, root, extra):
        tpl = root / "anime_app" / "hermes-skill" / "scripts" / "config.template.json"
        data = json.loads(tpl.read_text(encoding="utf-8"))
        data.update(extra)
        tpl.write_text(json.dumps(data), encoding="utf-8")

    def test_apply_slash_conversion_only_for_token_paths(self):
        # Regression: slash conversion used to run on EVERY string, turning
        # tts_model "Qwen/Qwen3-TTS-..." into "Qwen\Qwen3-..." on Windows.
        root, home = self._setup_world()
        self._add_template_keys(root, {
            "tts_model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            "lst": ["__ROOT__/a/b", "keep/this"],
            "__HOME__/dirkey": "v",
        })
        import setup as setup_mod
        cfg, _ = setup_mod.apply(root=root, fields={}, home=home)
        self.assertEqual(cfg["tts_model"], "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        self.assertEqual(cfg["lst"][1], "keep/this")
        self.assertEqual(Path(cfg["lst"][0]), root / "a" / "b")
        self.assertTrue(any(k.endswith("dirkey") and str(home) in k
                            for k in cfg), cfg)

    def test_apply_explicit_empty_clears_and_vlm_warnings(self):
        root, home = self._setup_world()
        self._add_template_keys(root, {
            "llm_vlm_gguf": "__HOME__/nope/vl.gguf",
            "llm_vlm_mmproj": "__HOME__/nope/mmproj.gguf",
        })
        import setup as setup_mod
        cfg, warnings = setup_mod.apply(root=root, fields={"llm_gguf": ""},
                                         home=home)
        self.assertEqual(cfg["llm_gguf"], "")
        self.assertTrue(any("llm_gguf is empty" in w for w in warnings), warnings)
        self.assertTrue(any("llm_vlm_gguf not found" in w for w in warnings),
                        warnings)
        self.assertTrue(any("llm_vlm_mmproj not found" in w for w in warnings),
                        warnings)
        # Omitted (None/absent) keeps the template value -- the wizard's
        # blank-field behaviour must not clear first-run defaults.
        cfg2, _ = setup_mod.apply(root=root, fields={}, home=home)
        self.assertTrue(cfg2["llm_gguf"].endswith("m.gguf"))

    def test_apply_concurrent_applies_leave_valid_config(self):
        root, home = self._setup_world()
        import setup as setup_mod
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda i: setup_mod.apply(
                root=root, fields={"quality": f"q{i}"}, home=home), range(4)))
        scripts = root / "anime_app" / "hermes-skill" / "scripts"
        cfg = json.loads((scripts / "config.json").read_text(encoding="utf-8"))
        self.assertIn(cfg["quality"], {"q0", "q1", "q2", "q3"})
        self.assertEqual(list(scripts.glob("config.json.tmp-*")), [])

    def test_detect_ref_ready_mirrors_cosy_server(self):
        root, home = self._setup_world()
        import setup as setup_mod
        cosy = root / "cosy-server"
        cosy.mkdir(parents=True, exist_ok=True)

        def ready(data):
            (cosy / "ref.json").write_text(json.dumps(data), encoding="utf-8")
            return setup_mod.detect(root=root, cfg={}, home=home)["tts_ref_ready"]

        # Narrator preset and finetuned voices need no wav at all (server _get).
        self.assertTrue(ready({"narrator": {"enabled": True}}))
        ft = root / "ft"
        ft.mkdir(parents=True, exist_ok=True)
        self.assertFalse(ready({"finetuned_model": "ft"}))
        (ft / "config.json").write_text("{}", encoding="utf-8")
        self.assertTrue(ready({"finetuned_model": "ft"}))
        # Hybrid prompt: ROOT-relative (server HERE.parent), file must exist.
        self.assertFalse(ready({"hybrid_prompt": "cosy-server/hybrid.pt"}))
        (cosy / "hybrid.pt").write_bytes(b"x")
        self.assertTrue(ready({"hybrid_prompt": "cosy-server/hybrid.pt"}))
        # Clone: wav+text, wav resolved ROOT-relative like the server.
        self.assertFalse(ready({"text": "hi", "wav": "cosy-server/ref.wav"}))
        (cosy / "ref.wav").write_bytes(b"x")
        self.assertTrue(ready({"text": "hi", "wav": "cosy-server/ref.wav"}))
        # A wav that only exists cosy-server-relative is NOT ready for the
        # server (it would look at <root>/ref.wav) -- documented convention.
        self.assertFalse(ready({"text": "hi", "wav": "ref.wav"}))

    def test_ref_malformed_narrator_blocks(self):
        # Server _narrator() calls narrator.get(...) -- a truthy non-dict
        # narrator kills TTS startup even with a valid wav+text clone.
        root, home = self._setup_world()
        import setup as setup_mod
        cosy = root / "cosy-server"
        cosy.mkdir(parents=True, exist_ok=True)
        (cosy / "ref.wav").write_bytes(b"x")
        (cosy / "ref.json").write_text(json.dumps({
            "text": "hi", "wav": "cosy-server/ref.wav",
            "narrator": "yes"}), encoding="utf-8")
        d = setup_mod.detect(root=root, cfg={}, home=home)
        self.assertFalse(d["tts_ref_ready"])
        self.assertIn("narrator must be an object", d["tts_ref_reason"])

    def test_comfy_headless_prefers_cfg_install(self):
        root, home = self._setup_world()
        import setup as setup_mod
        base = (home / "AppData" / "Local" / "Comfy-Desktop"
                / "ComfyUI-Installs")
        for name in ("Ainst", "Binst"):
            inst = base / name / "ComfyUI"
            inst.mkdir(parents=True)
            (inst / "main.py").write_text("# stub", encoding="utf-8")
            (inst / "output").mkdir(parents=True, exist_ok=True)
            env = base / name / "standalone-env"
            env.mkdir(parents=True, exist_ok=True)
            (env / "python.exe").write_bytes(b"x")
        cfg = {"comfyui_output": str(base / "Binst" / "ComfyUI" / "output")}
        d = setup_mod.detect(root=root, cfg=cfg, home=home)
        self.assertIn("Binst", d["comfy_headless"]["cwd"], d)
        # No cfg pointer: alphabetically-first install (previous rule).
        d = setup_mod.detect(root=root, cfg={}, home=home)
        self.assertIn("Ainst", d["comfy_headless"]["cwd"], d)

    def test_detect_root_token_state_fallback_glob_and_relative_cfg(self):
        root, home = self._setup_world()
        import setup as setup_mod
        scripts = root / "anime_app" / "hermes-skill" / "scripts"
        (scripts / "config.json").write_text(
            json.dumps({"a": "__ROOT__/videos"}), encoding="utf-8")
        d = setup_mod.detect(root=root, cfg={}, home=home)
        self.assertEqual(d["config_state"], "unresolved template tokens")
        # Installs/*/ComfyUI/output: wildcard in the PARENT part (glob bug).
        inst = (home / "AppData" / "Local" / "Comfy-Desktop"
                / "ComfyUI-Installs" / "Inst1" / "ComfyUI" / "output")
        inst.mkdir(parents=True)
        d = setup_mod.detect(root=root, cfg={}, home=home)
        self.assertIn("Inst1", d["comfyui_output_fallback"])
        # Relative cfg paths resolve against root, not the server cwd.
        (root / "models").mkdir(parents=True)
        (root / "models" / "rel.gguf").write_bytes(b"x")
        d = setup_mod.detect(root=root, cfg={"llm_gguf": "models/rel.gguf"},
                             home=home)
        self.assertEqual(d["llm_gguf"], str(root / "models" / "rel.gguf"))

    def test_comfy_process_exists_matcher_and_start_guard(self):
        import setup as setup_mod
        rows = [
            {"ProcessId": 11, "Name": "python.exe",
             "CommandLine": r'"C:\ComfyUI\standalone-env\python.exe" '
                            r'C:\ComfyUI\ComfyUI\main.py --port 8188'},
            {"ProcessId": 12, "Name": "python.exe",
             "CommandLine": "python.exe other_tool.py"},
            {"ProcessId": 13, "Name": "notepad.exe",
             "CommandLine": r"notepad C:\ComfyUI\main.py"},
        ]
        self.assertTrue(setup_mod.comfy_process_exists(rows=rows[:1]))
        self.assertTrue(setup_mod.comfy_process_exists(rows=rows))
        self.assertFalse(setup_mod.comfy_process_exists(rows=rows[1:]))
        self.assertFalse(setup_mod.comfy_process_exists(rows=[]))

        # Guard in start_services: process already starting -> skipped,
        # no spawn, even though the port is not healthy yet.
        root, home = self._setup_world()
        comfy_exe = home / "comfy.exe"
        comfy_exe.write_bytes(b"x")
        calls = []

        def fake_spawn(cmd, cwd, log):
            calls.append(cmd)
            return object()

        r = setup_mod.start_services(
            root=root, want={"comfyui": True}, cfg={"comfy_exe": str(comfy_exe)},
            spawn=fake_spawn, health_fn=lambda c: {"comfyui": {"ok": False}},
            home=home, comfy_exists_fn=lambda: True)
        self.assertEqual(calls, [])
        self.assertEqual(r["skipped"],
                         [{"service": "comfyui", "reason": "already starting"}])

    def test_start_services_partial_health_and_tts_ref_preflight(self):
        root, home = self._setup_world()
        import setup as setup_mod
        from unittest import mock
        exe = home / "llama-server" / "llama-cpp" / "llama-server.exe"
        gguf = home / "llama-server" / "models" / "m.gguf"
        cfg = {"llm_exe": str(exe), "llm_gguf": str(gguf), "comfy_exe": ""}
        calls = []

        def fake_spawn(cmd, cwd, log):
            calls.append(cmd)
            return object()

        # A partial health shape must not KeyError the whole start call.
        r = setup_mod.start_services(root=root, want={"llama": True}, cfg=cfg,
                                     spawn=fake_spawn, health_fn=lambda c: {})
        self.assertEqual(r["started"], ["llama"])
        # TTS deps present but no reference: guided error, no doomed spawn.
        (root / "cosy-server").mkdir(parents=True, exist_ok=True)
        (root / "cosy-server" / "server.py").write_text("# stub", encoding="utf-8")
        calls.clear()
        fake_detect = {"tts_deps": {"torch": True, "qwen_tts": True,
                                    "soundfile": True},
                       "tts_ref_ready": False}
        with mock.patch.object(setup_mod, "detect", return_value=fake_detect):
            r = setup_mod.start_services(
                root=root, want={"tts": True}, cfg=cfg, spawn=fake_spawn,
                health_fn=lambda c: {"tts": {"ok": False}})
        self.assertEqual(calls, [])
        self.assertIn("reference", r["errors"][0]["error"])

    def test_spawn_detached_closes_handle_and_rotates(self):
        root, home = self._setup_world()
        import setup as setup_mod
        from unittest import mock
        log = root / "svc" / "llama.log"
        log.parent.mkdir(parents=True)
        log.write_bytes(b"x" * 10_000_001)
        seen = {}

        class FakePopen:
            def __init__(self, cmd, **kw):
                seen["stdout"] = kw["stdout"]

        with mock.patch.object(setup_mod.subprocess, "Popen", FakePopen):
            pop = setup_mod.spawn_detached(["echo", "hi"], root, log)
        self.assertTrue(seen["stdout"].closed)  # parent copy closed, not GC'd
        self.assertIn(pop, setup_mod._detached)  # retained: no ResourceWarning
        self.assertTrue((root / "svc" / "llama.log.1").is_file())  # rotated
        self.assertTrue(log.is_file())

    def test_setup_api_routes(self):
        root, home = self._setup_world()
        seen = {}

        def fake_starter(want):
            seen.update(want)
            return {"started": [], "skipped": [], "errors": []}

        from fastapi.testclient import TestClient
        app = server_mod.create_app(store=self.make_store(), root=root,
                                    service_starter=fake_starter)
        with TestClient(app) as client:
            r = client.get("/api/setup/status")
            self.assertEqual(r.status_code, 200)
            self.assertIn("config_state", r.json())
            r = client.post("/api/setup/apply", json={
                "llm_gguf": str(home / "llama-server" / "models" / "m.gguf")})
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["applied"])
            cfg = json.loads((root / "anime_app" / "hermes-skill" / "scripts"
                              / "config.json").read_text(encoding="utf-8"))
            self.assertTrue(cfg["llm_gguf"].endswith("m.gguf"))
            self.assertNotIn("__HOME__", json.dumps(cfg))
            r = client.post("/api/services/start", json={"llama": True})
            self.assertEqual(r.json()["started"], [])
            self.assertTrue(seen["llama"])

    def test_setup_api_explicit_empty_clears_omitted_keeps(self):
        root, home = self._setup_world()
        from fastapi.testclient import TestClient
        app = server_mod.create_app(store=self.make_store(), root=root)
        cfg_path = root / "anime_app" / "hermes-skill" / "scripts" / "config.json"
        with TestClient(app) as client:
            r = client.post("/api/setup/apply", json={"llm_gguf": ""})
            self.assertEqual(r.status_code, 200, r.text)
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg["llm_gguf"], "")
            # Omitted field: template value returns (apply rebases on the
            # template every time) -- proving "" above was a real clear,
            # not the old filter-empty-and-keep behaviour.
            r = client.post("/api/setup/apply", json={})
            self.assertEqual(r.status_code, 200, r.text)
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertTrue(cfg["llm_gguf"].endswith("m.gguf"))


class ParityTests(AnimeAppCase):
    """Pipeline-parity surface: platform/continue jobs, cancel-all, schema
    migration, board sheet, new novel, pipeline proxy, supervisor rules,
    scene grip."""

    def test_platform_and_continue_jobs(self):
        seen = {}

        def cont_cmd(novel_id, chapter, platform="youtube"):
            seen["platform"] = platform
            return self.fake_command("ok")(novel_id, chapter, platform)

        self.store = JobStore(
            db_path=self.tmp / "jobs.db", command_fn=self.fake_command("ok"),
            continue_command_fn=cont_cmd,
            progress_file=self.progress, stop_file=self.stop_file,
            root=self.root, log_dir=self.tmp / "logs")
        job = self.store.create("testnovel", 1, platform="tiktok",
                                kind="continue")
        self.assertEqual(job["platform"], "tiktok")
        self.store.start()
        job = self.poll_job(self.store, job["id"], timeout=30)
        self.assertEqual(job["status"], "completed", job)
        self.assertEqual(seen["platform"], "tiktok")

    def test_cancel_all(self):
        store = JobStore(db_path=self.tmp / "j.db", root=self.root,
                         progress_file=self.progress, stop_file=self.stop_file,
                         log_dir=self.tmp / "logs")
        a = store.create("testnovel", 1)
        b = store.create("testnovel", 2)
        done = store.cancel_all()
        self.assertEqual(len(done), 2)
        self.assertEqual(store.get(a["id"])["status"], "cancelled")
        self.assertEqual(store.get(b["id"])["status"], "cancelled")

    def test_old_schema_migrates(self):
        import sqlite3 as _sq
        db = self.tmp / "old.db"
        c = _sq.connect(db)
        c.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, novel TEXT NOT NULL,"
                  " chapter INTEGER NOT NULL, quality TEXT DEFAULT 'fast',"
                  " quality_applied INTEGER DEFAULT 0, status TEXT NOT NULL,"
                  " stage TEXT, detail TEXT, progress INTEGER, eta TEXT,"
                  " error TEXT, output TEXT, log_tail TEXT,"
                  " created_at REAL NOT NULL, updated_at REAL NOT NULL,"
                  " started_at REAL, finished_at REAL)")
        c.commit()
        c.close()
        store = JobStore(db_path=db, root=self.root,
                         progress_file=self.progress, stop_file=self.stop_file,
                         log_dir=self.tmp / "logs")
        job = store.create("testnovel", 5, platform="tiktok", kind="continue")
        self.assertEqual(job["platform"], "tiktok")
        self.assertEqual(job["kind"], "continue")

    def test_scenes_grip(self):
        (self.novel / "scenes" / "ch001.json").write_text(json.dumps([
            {"scene_number": 1, "narration": "A secret nobody knew was hidden here...",
             "shot_size": "close-up", "mood": "tense", "characters": []},
        ]), encoding="utf-8")
        (self.novel / "images").mkdir(exist_ok=True)
        with self.make_client() as client:
            s = client.get("/api/novels/testnovel/chapters/1/scenes").json()["scenes"][0]
            self.assertIsInstance(s["grip"], str)
            self.assertTrue(s["grip"])

    def test_board_and_new_novel(self):
        from types import SimpleNamespace

        def fake_run(cmd, cwd=None, capture_output=None, text=None,
                     timeout=None, encoding=None, errors=None):
            if "--board" in cmd:
                sheet = self.novel / "videos" / "ch001_storyboard.jpg"
                sheet.parent.mkdir(parents=True, exist_ok=True)
                sheet.write_bytes(b"jpeg-bytes")
            elif "--new-novel" in cmd:
                created = self.root / "novels" / "created_book"
                (created / "chapters").mkdir(parents=True, exist_ok=True)
                (created / "novel.json").write_text(json.dumps(
                    {"id": "created_book", "title": "Created Book"}),
                    encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        with mock.patch.object(server_mod.subprocess, "run", fake_run), \
             self.make_client() as client:
            r = client.get("/api/novels/testnovel/chapters/1/board")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.content, b"jpeg-bytes")
            r = client.post("/api/novels", json={"title": "Created Book"})
            self.assertEqual(r.status_code, 201)
            self.assertEqual(r.json()["id"], "created_book")

    def test_pipeline_proxy_passthrough_and_502(self):
        import httpx as _httpx

        class FakeResp:
            status_code = 200
            headers = {"content-type": "application/json"}

            def aiter_bytes(self):
                async def gen():
                    yield b'{"ok": true}'
                return gen()

            async def aclose(self):
                pass

        class FakeClient:
            seen = {}

            def build_request(self, method, url, params=None, content=None,
                              headers=None):
                FakeClient.seen = {"method": method, "url": url,
                                   "params": params}
                return object()

            async def send(self, req, stream=False):
                return FakeResp()

            async def aclose(self):
                pass

        with mock.patch.object(server_mod.httpx, "AsyncClient",
                               lambda **kw: FakeClient()), \
             self.make_client() as client:
            r = client.get("/api/pipeline/status?novel=x")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json(), {"ok": True})
            self.assertTrue(FakeClient.seen["url"].endswith("/api/status"))

        class BoomClient(FakeClient):
            async def send(self, *a, **kw):
                raise _httpx.ConnectError("refused")

        with mock.patch.object(server_mod.httpx, "AsyncClient",
                               lambda **kw: BoomClient()), \
             self.make_client() as client:
            r = client.get("/api/pipeline/status")
            self.assertEqual(r.status_code, 502)
            self.assertIn("dashboard", r.json()["detail"])

    def test_pipeline_proxy_closes_client_on_failure_and_strips_length(self):
        import httpx as _httpx
        closed = []

        class FakeResp:
            status_code = 200
            headers = {"content-type": "application/json",
                       "content-length": "9999",
                       "content-encoding": "gzip",
                       "x-keep": "yes"}

            def aiter_bytes(self):
                async def gen():
                    yield b'{"ok": true}'
                return gen()

            async def aclose(self):
                closed.append("resp")

        class FakeClient:
            seen_headers = {}

            def build_request(self, method, url, params=None, content=None,
                              headers=None):
                FakeClient.seen_headers = dict(headers or {})
                return object()

            async def send(self, req, stream=False):
                return FakeResp()

            async def aclose(self):
                closed.append("client")

        with mock.patch.object(server_mod.httpx, "AsyncClient",
                               lambda **kw: FakeClient()), \
             self.make_client() as client:
            r = client.get("/api/pipeline/status",
                           headers={"Range": "bytes=0-10"})
            self.assertEqual(r.status_code, 200, r.text)
            # Range is forwarded (media seek through the proxy works)...
            self.assertEqual(FakeClient.seen_headers.get("range"),
                             "bytes=0-10")
            # ...but the upstream compressed length never is (httpx may
            # decode the body, which would truncate the response).
            self.assertNotIn("content-length", r.headers)
            self.assertNotIn("content-encoding", r.headers)
            self.assertEqual(r.headers.get("x-keep"), "yes")
            # Upstream + client closed after streaming (finally + bg).
            self.assertIn("client", closed)
            self.assertIn("resp", closed)

        class BoomClient(FakeClient):
            async def send(self, *a, **kw):
                raise _httpx.ConnectError("refused")

            async def aclose(self):
                closed.append("boom-client")

        with mock.patch.object(server_mod.httpx, "AsyncClient",
                               lambda **kw: BoomClient()), \
             self.make_client() as client:
            r = client.get("/api/pipeline/status")
            self.assertEqual(r.status_code, 502)
            # The send-failure path closes its client (no pool leak per
            # dashboard-down poll).
            self.assertIn("boom-client", closed)

    def test_api_platform_validation_and_continue_endpoint(self):
        with self.make_client() as client:
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1, "platform": "reels"})
            self.assertEqual(r.status_code, 202)
            # Stored canonical: vertical aliases normalize to tiktok
            # (producer output naming + dedupe key share the suffix).
            self.assertEqual(r.json()["platform"], "tiktok")
            reels_job = r.json()["job_id"]
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1, "platform": "bogus"})
            self.assertEqual(r.status_code, 422)
            # Case is normalized, not rejected.
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1, "platform": "YouTube"})
            self.assertEqual(r.status_code, 202)
            self.assertEqual(r.json()["platform"], "youtube")
            r = client.post("/api/jobs/continue", json={
                "novel": "testnovel", "chapter": 1})
            # NOT deduped against the still-queued reels render: dedupe
            # keys on platform+kind too, so a youtube continue is a
            # distinct job from a reels render of the same chapter.
            self.assertEqual(r.status_code, 202)
            self.assertEqual(r.json()["deduplicated"], [])
            self.assertNotEqual(r.json()["job_id"], reels_job)
            self.assertEqual(r.json()["kind"], "continue")
            self.assertEqual(r.json()["platform"], "youtube")
            r = client.post("/api/jobs/continue", json={
                "novel": "testnovel", "chapter": 1})
            self.assertIn(1, r.json()["deduplicated"])  # exact repeat

    def test_old_db_rows_survive_migration_with_defaults(self):
        import sqlite3 as _sq
        db = self.tmp / "oldrows.db"
        c = _sq.connect(db)
        c.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, novel TEXT NOT NULL,"
                  " chapter INTEGER NOT NULL, quality TEXT DEFAULT 'fast',"
                  " quality_applied INTEGER DEFAULT 0, status TEXT NOT NULL,"
                  " stage TEXT, detail TEXT, progress INTEGER, eta TEXT,"
                  " error TEXT, output TEXT, log_tail TEXT,"
                  " created_at REAL NOT NULL, updated_at REAL NOT NULL,"
                  " started_at REAL, finished_at REAL)")
        c.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  ("oldrow000001", "testnovel", 3, "final", 1, "completed",
                   "done", None, 100, None, None, "/x/ch003_youtube.mp4",
                   "log", 111.0, 222.0, 111.0, 222.0))
        c.commit()
        c.close()
        store = JobStore(db_path=db, root=self.root,
                         progress_file=self.progress, stop_file=self.stop_file,
                         log_dir=self.tmp / "logs")
        old = store.get("oldrow000001")
        self.assertEqual(old["quality"], "final")
        self.assertEqual(old["output"], "/x/ch003_youtube.mp4")
        self.assertEqual(old["platform"], "youtube")  # migration default
        self.assertEqual(old["kind"], "render")       # migration default
        # Mixed-length create_many tuples (3 / 4 / 5) all land correctly.
        jobs, deduped = store.create_many([
            ("testnovel", 5, "fast"),
            ("testnovel", 6, "fast", "tiktok"),
            ("testnovel", 7, "fast", "reels", "continue")])
        self.assertEqual(deduped, [])
        self.assertEqual([(j["platform"], j["kind"]) for j in jobs],
                         [("youtube", "render"), ("tiktok", "render"),
                          ("tiktok", "continue")])  # reels canonicalizes to tiktok

    def test_two_arg_injected_callables_still_work(self):
        # Pre-platform fakes take (novel, chapter) only for command_fn,
        # continue_command_fn AND output_finder; none may hard-fail a job.
        base = self.fake_command("ok")
        out = self.novel / "videos" / "ch001_youtube.mp4"

        def cmd2(novel_id, chapter):
            return base(novel_id, chapter)

        self.store = JobStore(
            db_path=self.tmp / "j.db", command_fn=cmd2,
            continue_command_fn=cmd2,
            output_finder=lambda n, c: out,
            progress_file=self.progress, stop_file=self.stop_file,
            root=self.root, log_dir=self.tmp / "logs")
        job = self.store.create("testnovel", 1)
        self.store.start()
        job = self.poll_job(self.store, job["id"], timeout=30)
        self.assertEqual(job["status"], "completed", job)
        cont = self.store.create("testnovel", 1, kind="continue")
        cont = self.poll_job(self.store, cont["id"], timeout=30)
        self.assertEqual(cont["status"], "completed", cont)

    def test_continue_command_fn_none_falls_back_to_default(self):
        store = JobStore(db_path=self.tmp / "j.db", root=self.root,
                         progress_file=self.progress,
                         stop_file=self.stop_file,
                         log_dir=self.tmp / "logs",
                         continue_command_fn=None)
        self.assertIs(store.continue_command_fn, jobs_mod.continue_command)

    def test_cancel_all_beyond_list_window(self):
        store = self.make_store()  # worker not started
        queued = store.create("testnovel", 1)
        store._update(queued["id"], created_at=1000.0)  # oldest row
        with store._conn() as c:
            for i in range(205):  # newer than list(limit=200) would show
                c.execute(
                    "INSERT INTO jobs (id, novel, chapter, quality, status,"
                    " created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
                    (f"bulk{i:04d}", "testnovel", 2, "fast", "completed",
                     2000.0 + i, 2000.0 + i))
        done = store.cancel_all()
        self.assertEqual([j["id"] for j in done], [queued["id"]])
        self.assertEqual(store.get(queued["id"])["status"], "cancelled")

    def test_platform_case_and_alias_normalized(self):
        store = self.make_store()
        job = store.create("testnovel", 1, platform="TikTok")
        self.assertEqual(job["platform"], "tiktok")
        self.assertEqual(jobs_mod.default_command("testnovel", 1, "TikTok")[-2:],
                         ["--platform", "tiktok"])
        self.assertEqual(jobs_mod.default_command("testnovel", 1, "reels")[-1],
                         "tiktok")
        self.assertEqual(jobs_mod._platform_file_suffix("YouTube"), "youtube")

    def test_new_novel_slug_collision_returns_created(self):
        from types import SimpleNamespace

        def fake_run(cmd, cwd=None, capture_output=None, text=None,
                     timeout=None, encoding=None, errors=None):
            if "--new-novel" in cmd:
                created = self.root / "novels" / "testnovel_2"
                (created / "chapters").mkdir(parents=True, exist_ok=True)
                (created / "novel.json").write_text(json.dumps(
                    {"id": "testnovel_2", "title": "Testnovel"}),
                    encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        with mock.patch.object(server_mod.subprocess, "run", fake_run), \
             self.make_client() as client:
            # slugify("Testnovel") == "testnovel" (already exists):
            # the endpoint must return the CREATED testnovel_2, not the
            # pre-existing novel.
            r = client.post("/api/novels", json={"title": "Testnovel"})
            self.assertEqual(r.status_code, 201, r.text)
            self.assertEqual(r.json()["id"], "testnovel_2")

    def test_board_fresh_cache_served_and_stale_not_resurrected(self):
        from types import SimpleNamespace
        img = self.novel / "images"
        img.mkdir(exist_ok=True)
        still = img / "ch001_s01_a.png"
        still.write_bytes(b"png")
        sheet = self.novel / "videos" / "ch001_storyboard.jpg"
        sheet.write_bytes(b"jpeg-bytes")
        t = time.time()
        os.utime(still, (t - 100, t - 100))
        os.utime(sheet, (t, t))  # sheet newer than every still: fresh

        def boom(*a, **kw):
            raise AssertionError("producer must not run for a fresh sheet")

        with mock.patch.object(server_mod.subprocess, "run", boom), \
             self.make_client() as client:
            r = client.get("/api/novels/testnovel/chapters/1/board")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.content, b"jpeg-bytes")

        os.utime(sheet, (t - 200, t - 200))  # sheet now stale vs the still

        def failing(cmd, cwd=None, capture_output=None, text=None,
                    timeout=None, encoding=None, errors=None):
            return SimpleNamespace(returncode=1,
                                   stdout="No reference images yet.",
                                   stderr="")

        with mock.patch.object(server_mod.subprocess, "run", failing), \
             self.make_client() as client:
            r = client.get("/api/novels/testnovel/chapters/1/board")
            self.assertEqual(r.status_code, 404, r.text)
            self.assertIn("No reference images", r.json()["detail"])

    def test_outputs_ignores_stray_mp4_names(self):
        vids = self.novel / "videos"
        (vids / "ch001_youtube.mp4").write_bytes(b"x" * 10)
        (vids / "snatch2_tiktok.mp4").write_bytes(b"x" * 10)
        (vids / "backup_ch002_tiktok.mp4").write_bytes(b"x" * 10)
        with self.make_client() as client:
            outs = [o for o in client.get("/api/outputs").json()
                    if o["novel"] == "testnovel"]
            self.assertEqual([o["file"] for o in outs], ["ch001_youtube.mp4"])

    def test_proxy_multi_value_params_and_cookie_strip(self):
        seen = {}

        class FakeResp:
            status_code = 200
            headers = {"content-type": "application/json",
                       "set-cookie": "dashboard=secret",
                       "x-keep": "yes"}

            def aiter_bytes(self):
                async def gen():
                    yield b'{"ok": true}'
                return gen()

            async def aclose(self):
                pass

        class FakeClient:
            def build_request(self, method, url, params=None, content=None,
                              headers=None):
                seen["params"] = params
                return object()

            async def send(self, req, stream=False):
                return FakeResp()

            async def aclose(self):
                pass

        with mock.patch.object(server_mod.httpx, "AsyncClient",
                               lambda **kw: FakeClient()), \
             self.make_client() as client:
            r = client.get("/api/pipeline/status?a=1&a=2&b=3")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(list(seen["params"]),
                             [("a", "1"), ("a", "2"), ("b", "3")])
            self.assertNotIn("set-cookie", r.headers)
            self.assertEqual(r.headers.get("x-keep"), "yes")

    def test_pipeline_proxy_traversal_rejected(self):
        calls = []

        class FakeResp:
            status_code = 200
            headers = {"content-type": "application/json"}

            def aiter_bytes(self):
                async def gen():
                    yield b"{}"
                return gen()

            async def aclose(self):
                pass

        class FakeClient:
            def build_request(self, method, url, params=None, content=None,
                              headers=None):
                calls.append(url)
                return object()

            async def send(self, req, stream=False):
                return FakeResp()

            async def aclose(self):
                pass

        with mock.patch.object(server_mod.httpx, "AsyncClient",
                               lambda **kw: FakeClient()), \
             self.make_client() as client:
            for p in ("/api/pipeline/%2e%2e/jobs", "/api/pipeline/..%2fjobs"):
                r = client.get(p)
                self.assertEqual(r.status_code, 404, p)
            self.assertEqual(calls, [])  # never escaped the /api prefix

    def test_quality_default_reads_root_config(self):
        scripts = self.root / "anime_app" / "hermes-skill" / "scripts"
        scripts.mkdir(parents=True)
        (scripts / "config.json").write_text(
            json.dumps({"quality": "final"}), encoding="utf-8")
        with self.make_client() as client:
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1})
            self.assertEqual(r.status_code, 202, r.text)
            self.assertEqual(r.json()["jobs"][0]["quality"], "final")


class TokenBucketTests(AnimeAppCase):
    """Plan #6: app jobs spend through pipeline/tokens.py semantics.
    The fake mirrors the real module's shape (status/spend->(ok,bal)/
    grant/balance), injected via token_bucket_loader."""

    class FakeBucket:
        def __init__(self, balance=10, enabled=True, render_cost=2):
            self.bal = balance
            self._enabled = enabled
            self._cost = render_cost
            self.spends = []
            self.grants = []

        def status(self):
            return {"enabled": self._enabled, "balance": self.bal,
                    "render_cost": self._cost, "redo_cost": 1}

        def enabled(self):
            return self._enabled

        def balance(self):
            return self.bal

        def spend(self, n):
            self.spends.append(n)
            if self.bal < n:
                return False, self.bal
            self.bal -= n
            return True, self.bal

        def grant(self, n, reason=""):
            self.grants.append(n)
            self.bal += n
            return self.bal

    def _store(self, bucket=None, loader=None, command_fn=None):
        self.store = JobStore(
            db_path=self.tmp / "jobs.db",
            command_fn=command_fn or self.fake_command("ok"),
            progress_file=self.progress, stop_file=self.stop_file,
            root=self.root, log_dir=self.tmp / "logs",
            token_bucket_loader=loader or (lambda root: bucket))
        return self.store

    def test_enabled_sufficient_balance_spends_once_and_renders(self):
        bucket = self.FakeBucket(balance=10, render_cost=2)
        store = self._store(bucket)
        store.start()
        job = store.create("testnovel", 1)
        job = self.poll_job(store, job["id"])
        self.assertEqual(job["status"], "completed", job)
        self.assertEqual(bucket.spends, [2])  # once per launch
        self.assertEqual(bucket.bal, 8)
        self.assertEqual(bucket.grants, [])  # no refund on success

    def test_enabled_insufficient_balance_fails_before_popen(self):
        bucket = self.FakeBucket(balance=1, render_cost=2)
        store = self._store(bucket)
        store.start()
        job = store.create("testnovel", 1)
        job = self.poll_job(store, job["id"])
        self.assertEqual(job["status"], "failed", job)
        self.assertIn("token bucket: insufficient balance", job["error"])
        self.assertIn("1 left", job["error"])
        self.assertEqual(bucket.bal, 1)  # unchanged: nothing charged
        # Producer never ran.
        self.assertFalse((self.novel / "videos" / "ch001_youtube.mp4").exists())
        # Worker survived: top up and the next job renders.
        bucket.grant(10)
        job2 = store.create("testnovel", 1)
        job2 = self.poll_job(store, job2["id"])
        self.assertEqual(job2["status"], "completed", job2)

    def test_disabled_bucket_never_spends(self):
        bucket = self.FakeBucket(balance=0, enabled=False)
        store = self._store(bucket)
        store.start()
        job = store.create("testnovel", 1)
        job = self.poll_job(store, job["id"])
        self.assertEqual(job["status"], "completed", job)
        self.assertEqual(bucket.spends, [])

    def test_popen_failure_refunds(self):
        bucket = self.FakeBucket(balance=10, render_cost=2)

        def bogus_cmd(novel_id, chapter, platform="youtube"):
            return [str(self.tmp / "no-such-executable-xyz")]

        store = self._store(bucket, command_fn=bogus_cmd)
        store.start()
        job = store.create("testnovel", 1)
        job = self.poll_job(store, job["id"])
        self.assertEqual(job["status"], "failed", job)
        self.assertEqual(bucket.spends, [2])
        self.assertEqual(bucket.grants, [2])  # refunded: render never started
        self.assertEqual(bucket.bal, 10)

    def test_cancel_after_spend_refunds_and_never_launches(self):
        # Cancel landing AFTER the token spend but BEFORE Popen: no
        # producer exists to honour stop.requested, so the launch must
        # be aborted and the spend refunded (not charged for a render
        # that then runs to completion under a cancelled status).
        holder = {}
        outer = self

        class CancellingBucket(self.FakeBucket):
            def spend(self, n):
                res = super().spend(n)
                store = holder["store"]
                running = [j for j in store.list()
                           if j["status"] == "running"]
                store.cancel(running[0]["id"])
                return res

        bucket = CancellingBucket(balance=10, render_cost=2)
        store = self._store(bucket)
        holder["store"] = store
        store.start()
        job = store.create("testnovel", 1)
        job = self.poll_job(store, job["id"])
        self.assertEqual(job["status"], "cancelled", job)
        # stage/finished_at are written by _run right after the gate;
        # poll_job returns on status alone, so wait for that write.
        deadline = time.time() + 10
        while time.time() < deadline and job.get("stage") != "cancelled":
            time.sleep(0.1)
            job = store.get(job["id"])
        self.assertEqual(job["stage"], "cancelled", job)
        self.assertTrue(job["finished_at"], job)
        self.assertEqual(bucket.spends, [2])
        self.assertEqual(bucket.grants, [2])  # refunded, like Popen failure
        self.assertEqual(bucket.bal, 10)
        self.assertFalse((outer.novel / "videos"
                          / "ch001_youtube.mp4").exists())

    def test_unloadable_module_fails_closed_when_enabled_in_config(self):
        (self.root / "app.config").write_text(
            "[Token]\nenabled = true\nrender_cost = 2\n", encoding="utf-8")

        def bad_loader(root):
            raise FileNotFoundError("tokens.py gone")

        store = self._store(loader=bad_loader)
        store.start()
        job = store.create("testnovel", 1)
        job = self.poll_job(store, job["id"])
        self.assertEqual(job["status"], "failed", job)
        self.assertIn("token bucket", job["error"])
        self.assertIn("could not be loaded", job["error"])
        self.assertFalse((self.novel / "videos" / "ch001_youtube.mp4").exists())

    def test_unloadable_module_proceeds_when_bucket_disabled(self):
        def bad_loader(root):
            raise FileNotFoundError("tokens.py gone")

        store = self._store(loader=bad_loader)  # no app.config: disabled
        store.start()
        job = store.create("testnovel", 1)
        job = self.poll_job(store, job["id"])
        self.assertEqual(job["status"], "completed", job)


class SnippetCommandSafetyTests(unittest.TestCase):
    """snippet_command builds `python -c` code with repr(): novel names
    and override values carrying apostrophes/quotes/newlines/unicode and
    a scripts path containing an apostrophe must round-trip exactly and
    never break out of the generated string literals."""

    def test_snippet_round_trips_hostile_strings(self):
        import tempfile as _tf
        tmp = Path(_tf.mkdtemp(prefix="snippet_test_"))
        try:
            scripts = tmp / "Sinner's scripts"
            scripts.mkdir(parents=True)
            rec_path = tmp / "recorded.json"
            (scripts / "episode_producer.py").write_text(
                "import json, os\n"
                "CONFIG = {}\n"
                "def produce_episode(chapter, novel=None, preserve=False,"
                " overrides=None):\n"
                "    rec = {'chapter': chapter, 'novel': novel,"
                " 'preserve': preserve, 'overrides': overrides,"
                " 'platform': CONFIG.get('platform')}\n"
                "    with open(os.environ['STUB_REC'], 'w',"
                " encoding='utf-8') as f:\n"
                "        json.dump(rec, f, ensure_ascii=False)\n",
                encoding="utf-8")
            novel = "Sinner's World\n\"quoted\" \\ café"
            overrides = {
                "music_track": "it's a \\track\nline.mp3",
                "voice_speeds": {"O'Brien": 1.5},
                "note": "☃ snowman — unicode",
            }
            with mock.patch.object(jobs_mod, "SCRIPTS", scripts):
                cmd = jobs_mod.snippet_command(
                    novel, 7, "reels", preserve=True, overrides=overrides)
            env = dict(os.environ, STUB_REC=str(rec_path))
            r = subprocess.run(cmd, capture_output=True, text=True,
                               env=env, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            self.assertEqual(rec["novel"], novel)
            self.assertEqual(rec["chapter"], 7)
            self.assertTrue(rec["preserve"])
            self.assertEqual(rec["platform"], "tiktok")  # reels normalized
            self.assertEqual(rec["overrides"], overrides)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class LedgerTests(AnimeAppCase):
    """Plan #5 (partial): resolve_native against a tmp issues.json."""

    # Minimal json_util stand-in staged under the tmp root: ledger no
    # longer falls back to local lock/writer copies, so a root without
    # json_util.py is a broken install (see fail-loud test below).
    _JSON_UTIL_STUB = '''
import json
from pathlib import Path


class FileLock:
    def __init__(self, path, blocking=True, timeout=15):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)
        return self

    def __exit__(self, *exc):
        return False


def dump_json_atomic(path, obj, **kw):
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, **kw), encoding="utf-8")
    tmp.replace(p)
'''

    def setUp(self):
        super().setUp()
        scripts = self.root / "hermes-skill" / "scripts"
        scripts.mkdir(parents=True)
        (scripts / "json_util.py").write_text(
            self._JSON_UTIL_STUB, encoding="utf-8")

    def tearDown(self):
        # Loading the stub replaces sys.modules["json_util"] globally;
        # restore the real module so later suites importing pid_alive
        # etc. from json_util don't get the stub.
        try:
            jobs_mod._load_json_util(jobs_mod.SCRIPTS)
        finally:
            super().tearDown()

    def _ledger_file(self, entries):
        (self.root / "issues.json").write_text(json.dumps(entries),
                                                encoding="utf-8")

    def _entries(self):
        return [
            {"severity": "critical", "symptom": "disk_full (1GB free)",
             "action": "none", "resolved": False},
            {"severity": "critical", "symptom": "new crash: boom",
             "action": "none", "resolved": False},
            {"severity": "critical", "symptom": "old crash",
             "action": "none | resolved by owner", "resolved": True},
            {"severity": "warn", "symptom": "disk_full warning",
             "action": "none", "resolved": False},
        ]

    def test_resolve_all_criticals_only(self):
        import ledger as ledger_mod
        self._ledger_file(self._entries())
        cleared = ledger_mod.resolve_native(self.root)
        self.assertEqual(cleared, 2)
        entries = json.loads((self.root / "issues.json").read_text("utf-8"))
        by_symptom = {e["symptom"]: e for e in entries}
        self.assertTrue(by_symptom["disk_full (1GB free)"]["resolved"])
        self.assertIn("resolved by owner",
                      by_symptom["disk_full (1GB free)"]["action"])
        self.assertTrue(by_symptom["new crash: boom"]["resolved"])
        self.assertFalse(by_symptom["disk_full warning"]["resolved"])
        # Same sidecar lock file the hermes ledger uses.
        self.assertTrue((self.root / "issues.lock").exists())

    def test_resolve_filtered_by_symptom(self):
        import ledger as ledger_mod
        self._ledger_file(self._entries())
        cleared = ledger_mod.resolve_native(self.root, "DISK")  # case-insens.
        self.assertEqual(cleared, 1)
        entries = json.loads((self.root / "issues.json").read_text("utf-8"))
        by_symptom = {e["symptom"]: e for e in entries}
        self.assertTrue(by_symptom["disk_full (1GB free)"]["resolved"])
        self.assertFalse(by_symptom["new crash: boom"]["resolved"])

    def test_resolve_missing_and_garbage_file_clear_zero(self):
        import ledger as ledger_mod
        self.assertEqual(ledger_mod.resolve_native(self.root), 0)
        (self.root / "issues.json").write_text("{not json", encoding="utf-8")
        self.assertEqual(ledger_mod.resolve_native(self.root), 0)
        # Untouched: a resolve must not quarantine/rewrite a torn file.
        self.assertEqual((self.root / "issues.json").read_text("utf-8"),
                         "{not json")

    def test_missing_pipeline_modules_fail_loud(self):
        import ledger as ledger_mod
        prev_ju = sys.modules.pop("json_util", None)
        shutil.rmtree(self.root / "hermes-skill")  # staged stub gone
        try:
            with self.assertRaises(RuntimeError):
                ledger_mod.resolve_native(self.root)
        finally:
            if prev_ju is not None:
                sys.modules["json_util"] = prev_ju
        prev_mod, prev_scripts = jobs_mod._novels_mod, jobs_mod.SCRIPTS
        jobs_mod._novels_mod = None
        jobs_mod.SCRIPTS = self.tmp / "no_scripts"
        try:
            with self.assertRaises(RuntimeError):
                jobs_mod.novels_module()  # no _Shim stand-in anymore
        finally:
            jobs_mod._novels_mod, jobs_mod.SCRIPTS = prev_mod, prev_scripts

    def test_concurrent_resolves_leave_valid_json_clear_once(self):
        import ledger as ledger_mod
        from concurrent.futures import ThreadPoolExecutor
        self._ledger_file(self._entries())
        with ThreadPoolExecutor(max_workers=4) as ex:
            counts = list(ex.map(
                lambda _: ledger_mod.resolve_native(self.root, "crash"),
                range(4)))
        self.assertEqual(sum(counts), 1)  # exactly one thread cleared it
        entries = json.loads((self.root / "issues.json").read_text("utf-8"))
        self.assertTrue(entries[1]["resolved"])


class SupervisorTests(AnimeAppCase):
    def _sup(self, healthy, active, port_open_map, now, comfy_state=None):
        from supervisor import Supervisor
        starts = []
        kills = []
        if comfy_state is None:
            comfy_state = [False]  # default: no ComfyUI process (real CIM off)

        class FakeStore:
            def has_active(self):
                return active

        sup = Supervisor(
            store=FakeStore(), root=self.root, interval=60,
            health_fn=lambda: {k: {"ok": v} for k, v in healthy.items()},
            starter_fn=lambda want: starts.append(dict(want)),
            port_open_fn=lambda p: port_open_map.get(p, False),
            killer_fn=lambda svc, p: kills.append((svc, p)),
            comfy_exists_fn=lambda: comfy_state[0],
            now_fn=lambda: now[0])
        return sup, starts, kills

    def test_idle_down_services_all_spawn(self):
        now = [1000.0]
        sup, starts, _ = self._sup(
            {"llm": False, "tts": False, "comfyui": False, "dashboard": False},
            active=False, port_open_map={}, now=now)
        want = sup.tick()
        self.assertEqual(set(want), {"llama", "tts", "comfyui", "dashboard"})
        self.assertEqual(starts, [want])

    def test_active_job_recovers_only_dead_comfy_and_dashboard(self):
        now = [1000.0]
        sup, starts, _ = self._sup(
            {"llm": False, "tts": False, "comfyui": False, "dashboard": False},
            active=True, port_open_map={}, now=now)
        # Comfy (dead port blocks the render) + dashboard (cheap API
        # process, watchdog parity); llama/tts stay with the producer.
        self.assertEqual(sup.tick(), {"comfyui": True, "dashboard": True})
        # Comfy port open (booting) mid-render: hands off entirely --
        # except the still-dead dashboard, which a render does not need
        # but also does not conflict with.
        now2 = [2000.0]
        sup2, starts2, _ = self._sup(
            {"llm": False, "tts": False, "comfyui": False, "dashboard": False},
            active=True, port_open_map={8188: True}, now=now2)
        self.assertEqual(sup2.tick(), {"dashboard": True})
        self.assertEqual(starts2, [{"dashboard": True}])

    def test_cooldown_and_zombie_kill(self):
        now = [1000.0]
        sup, starts, kills = self._sup(
            {"llm": False, "tts": True, "comfyui": True, "dashboard": True},
            active=False, port_open_map={}, now=now)
        sup.tick()
        self.assertEqual(len(starts), 1)
        now[0] += 10  # inside llama cooldown: no second spawn
        sup.tick()
        self.assertEqual(len(starts), 1)
        # Port opens (booting): the zombie clock starts NOW, not at the
        # first unhealthy tick -- no kill on the opening tick itself.
        now[0] += 400
        sup.port_open_fn = lambda p: p == 8080
        sup.tick()
        self.assertEqual(kills, [])
        # Still listening-but-unhealthy >180s later: zombie kill, no spawn.
        now[0] += 200
        sup.tick()
        self.assertEqual(kills, [("llama", 8080)])
        self.assertEqual(len(starts), 1)

    def test_zombie_clock_ignores_closed_port_time(self):
        # Regression: long outage with the port CLOSED (spawn keeps
        # failing), then the port opens -- the old unhealthy-since clock
        # fired the zombie kill on the very tick it opened.
        now = [1000.0]
        sup, starts, kills = self._sup(
            {"llm": False, "tts": True, "comfyui": True, "dashboard": True},
            active=False, port_open_map={}, now=now)
        sup.tick()
        now[0] += 400
        sup.tick()  # second spawn attempt, port still closed
        sup.port_open_fn = lambda p: p == 8080
        sup.tick()  # port JUST opened: booting, hands off
        self.assertEqual(kills, [])

    def _wedged_sup(self, svc_key, port, active, now):
        healthy = {"llm": True, "tts": True, "comfyui": True, "dashboard": True}
        healthy[svc_key] = False
        return self._sup(healthy, active=active,
                         port_open_map={port: True}, now=now)

    def test_wedged_listener_killed_after_180s_per_service(self):
        # Plan #3: llama/tts/dashboard all get the verified-kill clock.
        # 179s: alive. 181s: killed. Listening: never a spawn piled on.
        for svc, key, port in (("llama", "llm", 8080), ("tts", "tts", 5003),
                               ("dashboard", "dashboard", 8000)):
            now = [1000.0]
            sup, starts, kills = self._wedged_sup(key, port, False, now)
            sup.tick()  # first sight: clock starts, never kill on sight
            self.assertEqual(kills, [], svc)
            now[0] += 179
            sup.tick()
            self.assertEqual(kills, [], (svc, "179s must be alive"))
            now[0] += 2  # 181s straight listening-but-unhealthy
            sup.tick()
            self.assertEqual(kills, [(svc, port)], svc)
            self.assertEqual(starts, [], svc)

    def test_wedged_tts_and_llama_never_killed_while_active_dashboard_may(self):
        # Active includes FOREIGN renders (has_active, plan #1): TTS is
        # the producer's mid-render, dashboard keeps its exception.
        for svc, key, port in (("tts", "tts", 5003), ("llama", "llm", 8080)):
            now = [1000.0]
            sup, _starts, kills = self._wedged_sup(key, port, True, now)
            sup.tick()
            now[0] += 1000
            sup.tick()
            self.assertEqual(kills, [], (svc, "active render: hands off"))
        now = [1000.0]
        sup, _starts, kills = self._wedged_sup("dashboard", 8000, True, now)
        sup.tick()
        now[0] += 181
        sup.tick()
        self.assertEqual(kills, [("dashboard", 8000)])

    def test_comfyui_wedged_listener_never_killed(self):
        # Cold scans listen-but-unhealthy legitimately for minutes:
        # ComfyUI gets the spawn guard (#4), never the zombie kill.
        now = [1000.0]
        sup, starts, kills = self._wedged_sup("comfyui", 8188, False, now)
        sup.tick()
        now[0] += 10000
        sup.tick()
        self.assertEqual(kills, [])
        self.assertEqual(starts, [])

    def test_wedged_clock_resets_on_health_ok(self):
        now = [1000.0]
        sup, _starts, kills = self._wedged_sup("tts", 5003, False, now)
        sup.tick()  # t0: clock starts
        healthy = {"llm": True, "tts": True, "comfyui": True, "dashboard": True}
        sup.health_fn = lambda: {k: {"ok": v} for k, v in healthy.items()}
        now[0] += 100
        sup.tick()  # health ok: clock cleared
        sup.health_fn = lambda: {k: {"ok": v} for k, v in healthy.items()}
        sup.health_fn = lambda: {"llm": {"ok": True}, "tts": {"ok": False},
                                 "comfyui": {"ok": True}, "dashboard": {"ok": True}}
        now[0] += 100  # t0+200 unhealthy again: fresh clock, no kill
        sup.tick()
        self.assertEqual(kills, [])
        now[0] += 181
        sup.tick()
        self.assertEqual(kills, [("tts", 5003)])

    def test_unverified_listener_untouched_no_spawn_no_repeat_kill(self):
        # killer_fn is the verified-kill seam returning [] (no verified
        # pid): the tick attempts once per 180s window and never spawns
        # onto the busy port meanwhile.
        now = [1000.0]
        sup, starts, kills = self._wedged_sup("tts", 5003, False, now)
        sup.killer_fn = lambda svc, p: (kills.append((svc, p)), [])[1]
        sup.tick()
        now[0] += 181
        sup.tick()
        self.assertEqual(kills, [("tts", 5003)])  # one verified attempt
        now[0] += 10
        sup.tick()  # clock restarted after the attempt: no nagging
        self.assertEqual(kills, [("tts", 5003)])
        self.assertEqual(starts, [])

    def test_matching_pids_verifies_name_script_and_port(self):
        import supervisor as sup_mod
        rows = [
            {"ProcessId": 1, "Name": "python.exe",
             "CommandLine": r"python.exe C:\proj\cosy-server\server.py"},
            {"ProcessId": 2, "Name": "pythonw.exe",
             "CommandLine": r"pythonw.exe C:\proj\cosy-server/server.py --port 5003"},
            {"ProcessId": 3, "Name": "python.exe",
             "CommandLine": r"python.exe C:\proj\cosy-server\server.py --port 5004"},
            {"ProcessId": 4, "Name": "python.exe",
             "CommandLine": r"C:\proj\other\server.py"},
            {"ProcessId": 5, "Name": "notepad.exe",
             "CommandLine": r"C:\proj\cosy-server\server.py"},
            {"ProcessId": 6, "Name": "python.exe",
             "CommandLine": r"C:\proj\cosy-server\server2.py"},
        ]
        self.assertEqual(sup_mod._matching_pids(rows, "tts", 5003), [1, 2])
        dash = [
            {"ProcessId": 7, "Name": "python.exe",
             "CommandLine": r"python.exe C:\proj\hermes-skill\scripts\pipeline_server.py"},
            {"ProcessId": 8, "Name": "python.exe",
             "CommandLine": r"python pipeline_server.py --port 9000"},
            {"ProcessId": 9, "Name": "python.exe",
             "CommandLine": r"python some_pipeline_server.py"},
            {"ProcessId": 13, "Name": "python.exe",
             "CommandLine": r'python.exe "C:\Users\tester\Videos\Anime Series\hermes-skill\scripts\pipeline_server.py"'},
        ]
        self.assertEqual(sup_mod._matching_pids(dash, "dashboard", 8000), [7, 13])
        llama = [
            {"ProcessId": 10, "Name": "llama-server.exe",
             "CommandLine": "llama-server.exe --port 8080 -m m.gguf"},
            {"ProcessId": 11, "Name": "llama-server.exe",
             "CommandLine": "llama-server.exe --port=8081"},
            {"ProcessId": 12, "Name": "python.exe",
             "CommandLine": "python.exe --port 8080"},
        ]
        self.assertEqual(sup_mod._matching_pids(llama, "llama", 8080), [10])
        self.assertEqual(sup_mod._matching_pids([], "tts", 5003), [])
        self.assertEqual(sup_mod._matching_pids(None, "tts", 5003), [])

    def test_foreign_live_render_blocks_llama_tts_respawn(self):
        # Plan #1 integration: a REAL store whose only sign of life is a
        # foreign render.pid (dashboard/CLI render). The supervisor
        # must leave llama/TTS down (producer owns them mid-GPU-phase)
        # while still recovering dead comfy/dashboard ports.
        from supervisor import Supervisor
        self.store = JobStore(db_path=self.tmp / "jobs.db", root=self.root,
                              progress_file=self.progress,
                              stop_file=self.stop_file, log_dir=self.tmp / "logs")
        (self.root / "render.pid").write_text(str(os.getpid()), encoding="utf-8")
        starts = []
        sup = Supervisor(
            store=self.store, root=self.root, interval=60,
            health_fn=lambda: {k: {"ok": False} for k in
                               ("llm", "tts", "comfyui", "dashboard")},
            starter_fn=lambda w: starts.append(dict(w)),
            port_open_fn=lambda p: False, comfy_exists_fn=lambda: False,
            now_fn=lambda: 5000.0)
        with mock.patch.object(jobs_mod, "_producer_cmdline",
                               return_value=["python", "episode_producer.py", "12"]):
            self.assertEqual(sup.tick(), {"comfyui": True, "dashboard": True})
        # Foreign pid dead: the same tick shape now respawns llama/TTS.
        (self.root / "render.pid").write_text("999999999", encoding="utf-8")
        sup2 = Supervisor(
            store=self.store, root=self.root, interval=60,
            health_fn=lambda: {k: {"ok": False} for k in
                               ("llm", "tts", "comfyui", "dashboard")},
            starter_fn=lambda w: starts.append(dict(w)),
            port_open_fn=lambda p: False, comfy_exists_fn=lambda: False,
            now_fn=lambda: 5000.0)
        self.assertEqual(set(sup2.tick()),
                         {"llama", "tts", "comfyui", "dashboard"})

    def test_comfy_process_exists_stands_down_and_resets_cooldown(self):
        # Plan #4: ComfyUI already starting (cold scan, port closed,
        # cooldown long past) -> no spawn; cooldown restarts from that
        # tick, so even the process vanishing 10s later cannot spawn
        # until the full cooldown passes.
        now = [1000.0]
        comfy_state = [True]
        healthy = {"llm": True, "tts": True, "comfyui": False, "dashboard": True}
        sup, starts, _kills = self._sup(healthy, active=False,
                                        port_open_map={}, now=now,
                                        comfy_state=comfy_state)
        self.assertEqual(sup.tick(), {})
        comfy_state[0] = False
        now[0] += 10
        self.assertEqual(sup.tick(), {})  # cooldown was reset at t0
        now[0] += 300  # t0+310: past the reset window
        self.assertEqual(sup.tick(), {"comfyui": True})
        self.assertEqual(starts, [{"comfyui": True}])

    def test_health_fn_raising_tick_is_safe(self):
        from supervisor import Supervisor
        starts = []

        def boom():
            raise RuntimeError("probe exploded")

        sup = Supervisor(store=None, root=self.root, health_fn=boom,
                         starter_fn=lambda w: starts.append(w),
                         now_fn=lambda: 1000.0)
        self.assertEqual(sup.tick(), {})
        self.assertEqual(starts, [])

    def test_bad_store_fails_closed(self):
        class BadStore:
            def has_active(self):
                raise RuntimeError("database is locked")

        from supervisor import Supervisor
        starts = []
        sup = Supervisor(
            store=BadStore(), root=self.root,
            health_fn=lambda: {k: {"ok": False} for k in
                               ("llm", "tts", "comfyui", "dashboard")},
            starter_fn=lambda w: starts.append(dict(w)),
            port_open_fn=lambda p: False, comfy_exists_fn=lambda: False,
            now_fn=lambda: 5000.0)
        # Unknown render state: llama/tts (VRAM) stay down; comfy +
        # dashboard (dead-port / no-VRAM exceptions) still recover.
        self.assertEqual(sup.tick(), {"comfyui": True, "dashboard": True})

    def test_first_spawn_at_small_clock(self):
        now = [10.0]  # monotonic-style small clock: cooldown starts open
        sup, starts, _ = self._sup(
            {"llm": False, "tts": False, "comfyui": False, "dashboard": False},
            active=False, port_open_map={}, now=now)
        self.assertEqual(set(sup.tick()),
                         {"llama", "tts", "comfyui", "dashboard"})

    def test_stop_joins_and_restart_revives(self):
        from supervisor import Supervisor
        ok = lambda: {"llm": {"ok": True}, "tts": {"ok": True},
                      "comfyui": {"ok": True}, "dashboard": {"ok": True}}
        sup = Supervisor(store=None, interval=60, health_fn=ok,
                         starter_fn=lambda w: None, now_fn=time.time)
        sup.start()
        sup.stop()
        self.assertFalse(sup._thread.is_alive())  # joined, not dying later
        sup.start()  # lifespan re-entry: a NEW thread must actually run
        self.assertTrue(sup._thread.is_alive())
        sup.stop()
        self.assertFalse(sup._thread.is_alive())

    def test_supervisor_wiring_injected_store_and_env(self):
        events = []

        class FakeSup:
            def __init__(self, store=None, root=None):
                events.append("init")

            def start(self):
                events.append("start")

            def stop(self):
                events.append("stop")

        from fastapi.testclient import TestClient
        with mock.patch.object(server_mod, "Supervisor", FakeSup):
            app = server_mod.create_app(store=self.make_store(),
                                        root=self.root,
                                        supervisor_enabled=True)
            with TestClient(app) as client:
                self.assertEqual(client.get("/api/novels").status_code, 200)
            self.assertEqual(events, ["init", "start", "stop"])

            events.clear()
            with mock.patch.dict(os.environ,
                                 {"ANIME_APP_SUPERVISOR": "1"}):
                app = server_mod.create_app(store=self.make_store(),
                                            root=self.root,
                                            supervisor_enabled=False)
                with TestClient(app) as client:
                    self.assertEqual(client.get("/api/novels").status_code,
                                     200)
            self.assertEqual(events, [])  # explicit param beats env


class _FakeStore:
    """Minimal store double: lifespan start/stop, timings get, eager has_active."""

    def __init__(self, job=None, active=False):
        self._job = job
        self._active = active

    def start(self):
        pass

    def stop(self):
        pass

    def get(self, job_id):
        if self._job and job_id == self._job.get("id"):
            return dict(self._job)
        return None

    def has_active(self):
        return self._active


class CloneTimingsEagerStartTests(AnimeAppCase):
    def _client(self, store, **kw):
        from fastapi.testclient import TestClient
        app = server_mod.create_app(store=store, root=self.root,
                                    kit_dir=self.tmp / "kits", **kw)
        return TestClient(app)

    def _fake_clone(self):
        fake = mock.MagicMock(name="clone")
        fake.analyze.return_value = {"title": "X", "duration": 12}
        fake.save_template.return_value = {
            "name": "x", "path": str(self.root / "templates" / "x.json")}
        fake.list_templates.return_value = [{"name": "x"}]
        fake.load_template.return_value = {"name": "x", "style": {}}
        return fake

    def test_clone_analyze_success_value_and_runtime_errors(self):
        fake = self._fake_clone()
        with mock.patch.dict(sys.modules, {"clone": fake}), \
                self._client(_FakeStore()) as client:
            r = client.post("/api/clone/analyze", json={
                "url": "https://example/v", "include_frames": True})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json(), {"title": "X", "duration": 12})
            fake.analyze.assert_called_with("https://example/v", True)
            fake.analyze.side_effect = ValueError("bad url")
            r = client.post("/api/clone/analyze",
                            json={"url": "https://example/v"})
            self.assertEqual(r.status_code, 400, r.text)
            self.assertEqual(r.json()["detail"], "bad url")
            fake.analyze.side_effect = RuntimeError("downloader down")
            r = client.post("/api/clone/analyze",
                            json={"url": "https://example/v"})
            self.assertEqual(r.status_code, 502, r.text)
            self.assertEqual(r.json()["detail"], "downloader down")
            fake.analyze.side_effect = None
            r = client.post("/api/clone/analyze",
                            json={"url": "https://example/v"})
            self.assertEqual(r.status_code, 200, r.text)
            fake.analyze.assert_called_with("https://example/v", False)

    def test_clone_analyze_second_call_while_in_flight_409(self):
        fake = self._fake_clone()
        with mock.patch.dict(sys.modules, {"clone": fake}), \
                self._client(_FakeStore()) as client:
            self.assertTrue(
                server_mod._CLONE_ANALYZE_LOCK.acquire(blocking=False))
            try:
                r = client.post("/api/clone/analyze",
                                json={"url": "https://example/v"})
                self.assertEqual(r.status_code, 409, r.text)
                fake.analyze.assert_not_called()
            finally:
                server_mod._CLONE_ANALYZE_LOCK.release()
            r = client.post("/api/clone/analyze",
                            json={"url": "https://example/v"})
            self.assertEqual(r.status_code, 200, r.text)  # lock free again

    def test_clone_unavailable_503(self):
        with mock.patch.dict(sys.modules, {"clone": None}), \
                self._client(_FakeStore()) as client:
            r = client.post("/api/clone/analyze",
                            json={"url": "https://example/v"})
            self.assertEqual(r.status_code, 503, r.text)
            self.assertIn("clone", r.json()["detail"])

    def test_clone_save_list_get_and_missing(self):
        fake = self._fake_clone()
        with mock.patch.dict(sys.modules, {"clone": fake}), \
                self._client(_FakeStore()) as client:
            r = client.post("/api/clone/save",
                            json={"template": {"name": "x"}})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()["name"], "x")
            self.assertTrue(r.json()["path"].endswith("x.json"), r.json())
            fake.save_template.assert_called_with(self.root, {"name": "x"})

            r = client.get("/api/clone/templates")
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json(), [{"name": "x"}])
            fake.list_templates.assert_called_with(self.root)

            r = client.get("/api/clone/templates/x")
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json(), {"name": "x", "style": {}})
            fake.load_template.assert_called_with(self.root, "x")

            fake.load_template.return_value = None
            self.assertEqual(
                client.get("/api/clone/templates/missing").status_code, 404)
            fake.load_template.side_effect = FileNotFoundError("nope")
            self.assertEqual(
                client.get("/api/clone/templates/missing").status_code, 404)

    def test_clone_template_traversal_rejected(self):
        fake = self._fake_clone()
        with mock.patch.dict(sys.modules, {"clone": fake}), \
                self._client(_FakeStore()) as client:
            for url in ("/api/clone/templates/..%5Csecret",
                        "/api/clone/templates/%2e%2e%2fsecret"):
                r = client.get(url)
                self.assertEqual(r.status_code, 404, (url, r.text))
            fake.load_template.assert_not_called()

    def test_job_timings_running_phases_and_current(self):
        started = time.time() - 600

        def at(epoch):
            return time.strftime("%Y-%m-%d %H:%M", time.localtime(epoch))

        job = {"id": "job-timings", "status": "running",
               "started_at": started, "finished_at": None}
        (self.root / "perf_log.json").write_text(json.dumps([
            {"phase": "0", "seconds": 999, "at": at(started - 300)},
            {"phase": "1", "seconds": 12, "at": at(started - 60)},
            {"phase": "3", "seconds": 45, "at": at(started + 120)},
            {"phase": "9x", "seconds": 3, "at": at(started + 240)},
        ]), encoding="utf-8")
        (self.root / "progress_live.json").write_text(json.dumps({
            "phase": "images", "phase_elapsed_s": 33.5,
            "heartbeat": time.time()}), encoding="utf-8")
        with self._client(_FakeStore(job=job)) as client:
            r = client.get("/api/jobs/job-timings/timings")
            self.assertEqual(r.status_code, 200, r.text)
            body = r.json()
        self.assertEqual(body["job_id"], "job-timings")
        self.assertEqual(body["status"], "running")
        self.assertEqual(body["started_at"], started)
        self.assertIsNone(body["finished_at"])
        self.assertAlmostEqual(body["elapsed_s"], 600, delta=30)
        self.assertEqual(body["phases"], [
            {"phase": "1", "label": "Script", "seconds": 12},
            {"phase": "3", "label": "Stills", "seconds": 45},
            {"phase": "9x", "label": "9x", "seconds": 3},
        ])
        self.assertEqual(body["current"]["phase"], "images")
        self.assertEqual(body["current"]["label"], "Stills")
        self.assertAlmostEqual(body["current"]["seconds"], 33.5, delta=1.0)

    def test_job_timings_unknown_and_unreadable_perf(self):
        started = time.time() - 3600
        job = {"id": "job-done", "status": "completed",
               "started_at": started, "finished_at": started + 1800}
        (self.root / "perf_log.json").write_text("{not json",
                                                  encoding="utf-8")
        (self.root / "progress_live.json").write_text(json.dumps({
            "phase": "images", "phase_elapsed_s": 10,
            "heartbeat": started}), encoding="utf-8")
        with self._client(_FakeStore(job=job)) as client:
            self.assertEqual(
                client.get("/api/jobs/nope/timings").status_code, 404)
            r = client.get("/api/jobs/job-done/timings")
            self.assertEqual(r.status_code, 200, r.text)
            body = r.json()
        self.assertEqual(body["phases"], [])
        self.assertIsNone(body["current"])
        self.assertEqual(body["elapsed_s"], 1800.0)

    def test_eager_start_on_lifespan_when_idle(self):
        ok = {k: {"ok": True} for k in ("llm", "tts", "comfyui", "dashboard")}
        with mock.patch.object(server_mod.setup_mod, "start_services",
                               return_value={}) as start_mock, \
                mock.patch.object(clients, "health", return_value=ok):
            with self._client(_FakeStore(active=False),
                              supervisor_enabled=True) as client:
                deadline = time.time() + 5
                while time.time() < deadline and start_mock.call_count == 0:
                    time.sleep(0.05)
                self.assertEqual(client.get("/api/health").status_code, 200)
        start_mock.assert_called_once_with(
            root=self.root,
            want={"llama": True, "tts": True,
                  "comfyui": True, "dashboard": True})

    def test_eager_start_skipped_when_render_active(self):
        ok = {k: {"ok": True} for k in ("llm", "tts", "comfyui", "dashboard")}
        with mock.patch.object(server_mod.setup_mod, "start_services",
                               return_value={}) as start_mock, \
                mock.patch.object(clients, "health", return_value=ok):
            with self._client(_FakeStore(active=True),
                              supervisor_enabled=True) as client:
                self.assertEqual(client.get("/api/health").status_code, 200)
                time.sleep(0.5)
        start_mock.assert_not_called()

    def test_job_timings_excludes_later_render_phases(self):
        started = time.time() - 7200

        def at(epoch):
            return time.strftime("%Y-%m-%d %H:%M", time.localtime(epoch))

        job = {"id": "job-done2", "status": "completed",
               "started_at": started, "finished_at": started + 1800}
        (self.root / "perf_log.json").write_text(json.dumps([
            {"phase": "1", "seconds": 10, "at": at(started + 600)},
            {"phase": "3", "seconds": 99, "at": at(started + 1800 + 3600)},
        ]), encoding="utf-8")
        with self._client(_FakeStore(job=job)) as client:
            r = client.get("/api/jobs/job-done2/timings")
            self.assertEqual(r.status_code, 200, r.text)
            phases = r.json()["phases"]
        self.assertEqual([p["phase"] for p in phases], ["1"])

    def test_job_timings_stale_heartbeat_still_reports_current(self):
        job = {"id": "job-live", "status": "running",
               "started_at": time.time() - 900, "finished_at": None}
        (self.root / "perf_log.json").write_text("[]", encoding="utf-8")
        (self.root / "progress_live.json").write_text(json.dumps({
            "phase": "clips", "phase_elapsed_s": 120,
            "heartbeat": time.time() - 600}), encoding="utf-8")
        with self._client(_FakeStore(job=job)) as client:
            r = client.get("/api/jobs/job-live/timings")
            self.assertEqual(r.status_code, 200, r.text)
            current = r.json()["current"]
        self.assertIsNotNone(current)
        self.assertEqual(current["phase"], "clips")
        self.assertTrue(700 <= current["seconds"] <= 760, current)

    def test_eager_start_skipped_when_watchdog_owns(self):
        (self.root / "watchdog.lock").mkdir()  # fresh heartbeat: bat owns recovery
        ok = {k: {"ok": True} for k in ("llm", "tts", "comfyui", "dashboard")}
        with mock.patch.object(server_mod.setup_mod, "start_services",
                               return_value={}) as start_mock, \
                mock.patch.object(clients, "health", return_value=ok):
            with self._client(_FakeStore(active=False),
                              supervisor_enabled=True) as client:
                self.assertEqual(client.get("/api/health").status_code, 200)
                time.sleep(0.5)
        start_mock.assert_not_called()


class ProjectsTests(AnimeAppCase):
    def test_projects_listing_maps_novel_to_folder(self):
        with self.make_client() as client:
            r = client.get("/api/projects")
            self.assertEqual(r.status_code, 200)
            projects = r.json()
            self.assertEqual([p["id"] for p in projects], ["testnovel"])
            p = projects[0]
            self.assertEqual(p["title"], "Test Novel")
            self.assertEqual(p["folder"], "testnovel")
            self.assertEqual(p["style"], "gothic")
            self.assertEqual(p["chapters"], 1)
            self.assertIn("novel.json", [f["name"] for f in p["root_files"]])
            dirs = {d["name"]: d for d in p["dirs"]}
            self.assertEqual(dirs["chapters"]["files"], 1)
            self.assertGreater(dirs["chapters"]["size_bytes"], 0)
            self.assertIn("videos", dirs)

    def test_project_files_pagination_and_open(self):
        nested = self.novel / "images" / "sub"
        nested.mkdir(parents=True)
        (self.novel / "images" / "a.png").write_bytes(b"PNG-A")
        (nested / "b.png").write_bytes(b"PNG-BB")
        (self.novel / "images" / "c.png").write_bytes(b"PNG-CCC")
        with self.make_client() as client:
            r = client.get("/api/projects/testnovel/files",
                           params={"path": "images", "limit": 2})
            self.assertEqual(r.status_code, 200, r.text)
            body = r.json()
            self.assertEqual(body["total"], 3)
            self.assertEqual(len(body["files"]), 2)
            r2 = client.get("/api/projects/testnovel/files",
                            params={"path": "images", "limit": 2, "offset": 2})
            self.assertEqual(len(r2.json()["files"]), 1)
            paths = {f["path"] for f in body["files"] + r2.json()["files"]}
            self.assertEqual(paths, {"images/a.png", "images/c.png",
                                     "images/sub/b.png"})
            r3 = client.get("/api/projects/testnovel/file",
                            params={"path": "images/sub/b.png"})
            self.assertEqual(r3.status_code, 200)
            self.assertEqual(r3.content, b"PNG-BB")

    def test_legacy_root_layout_confined_to_known_subdirs(self):
        # Root-layout legacy novel (folder == project root): only its
        # known subdirs are browsable; the root itself and root files
        # must be refused (whole-repo walk would leak everything).
        from fastapi.testclient import TestClient
        legacy_root = self.tmp / "legacyproj"
        (legacy_root / "chapters").mkdir(parents=True)
        (legacy_root / "characters").mkdir(parents=True)
        (legacy_root / "chapters" / "Chapter 1 - Start.txt").write_text(
            "legacy chapter one", encoding="utf-8")
        (legacy_root / "characters" / "characters.json").write_text(
            "{}", encoding="utf-8")
        (legacy_root / "secret.txt").write_text("root file", encoding="utf-8")
        app = server_mod.create_app(store=self.make_store(),
                                    root=legacy_root,
                                    kit_dir=self.tmp / "kits2")
        with TestClient(app) as client:
            projects = client.get("/api/projects").json()
            entry = next(p for p in projects if p["id"] == "sinners_world")
            self.assertFalse(entry["inside_novels"])
            self.assertEqual(entry["folder"], "legacyproj")
            self.assertEqual(entry["root_files"], [])
            self.assertEqual(client.get(
                "/api/projects/sinners_world/files",
                params={"path": ""}).status_code, 400)
            self.assertEqual(client.get(
                "/api/projects/sinners_world/file",
                params={"path": "secret.txt"}).status_code, 400)
            r = client.get("/api/projects/sinners_world/files",
                           params={"path": "chapters"})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()["total"], 1)

    def test_open_folder_launches_file_manager_confined(self):
        with mock.patch.object(server_mod, "_open_in_file_manager") as opener:
            with self.make_client() as client:
                r = client.post("/api/projects/testnovel/open-folder")
                self.assertEqual(r.status_code, 200, r.text)
                self.assertTrue(opener.called)
                self.assertEqual(opener.call_args[0][0].name, "testnovel")
                opener.reset_mock()
                r = client.post("/api/projects/testnovel/open-folder",
                                params={"path": "videos"})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertTrue(opener.called)
                self.assertEqual(opener.call_args[0][0].name, "videos")
                opener.reset_mock()
                r = client.post("/api/projects/testnovel/open-folder",
                                params={"path": "../"})
                self.assertEqual(r.status_code, 400)
                self.assertFalse(opener.called)
                r = client.post("/api/projects/nope/open-folder")
                self.assertEqual(r.status_code, 404)
                self.assertFalse(opener.called)

    def test_open_in_file_manager_uses_startfile_on_windows(self):
        if not sys.platform.startswith("win"):
            self.skipTest("Windows-only launch path")
        with mock.patch.object(os, "startfile") as startfile:
            server_mod._open_in_file_manager(self.novel / "videos")
        startfile.assert_called_once_with(str(self.novel / "videos"))

    def test_project_paths_cannot_escape_novel_folder(self):
        with self.make_client() as client:
            r = client.get("/api/projects/testnovel/files",
                           params={"path": "../"})
            self.assertEqual(r.status_code, 400)
            r = client.get("/api/projects/testnovel/file",
                           params={"path": "../index.json"})
            self.assertEqual(r.status_code, 400)
            r = client.get("/api/projects/nope/files", params={"path": "videos"})
            self.assertEqual(r.status_code, 404)


if __name__ == "__main__":
    unittest.main()
