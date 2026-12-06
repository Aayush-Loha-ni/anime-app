"""Tests for anime_app. Run: cd anime_app && python -m unittest test_anime_app -v
(anime_app is not a package, so repo-root `anime_app.test_anime_app` does not work.)

A fake producer stands in for episode_producer.py: it writes the same
progress_live.json shape and the same chNNN_youtube.mp4 output, so no GPU,
llama, ComfyUI or TTS server is needed.
"""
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

import clients
import jobs as jobs_mod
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

        def cmd(novel_id, chapter):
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
            self.assertEqual([n["id"] for n in r.json()], ["sinners_world", "testnovel"])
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
            self.assertTrue(kit.is_file())
            with zipfile.ZipFile(kit) as z:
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


class StoreAndClientTests(AnimeAppCase):
    def test_boot_recovery_marks_running_interrupted(self):
        store = JobStore(db_path=self.tmp / "j.db", root=self.root,
                         progress_file=self.progress, stop_file=self.stop_file)
        job = store.create("testnovel", 1)
        store._update(job["id"], status="running")
        store2 = JobStore(db_path=self.tmp / "j.db", root=self.root,
                          progress_file=self.progress, stop_file=self.stop_file)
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

        def cancelling_cmd(novel_id, chapter):
            store = store_holder["store"]
            running = [j for j in store.list() if j["status"] == "running"]
            store.cancel(running[0]["id"])
            return self.fake_command("ok")(novel_id, chapter)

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
        # novels.py registers that relocated folder as sinners_world_2;
        # sinners_world is the legacy novel rooted at the project root.
        folder = self.root / "novels" / "Sinner's World"
        (folder / "chapters").mkdir(parents=True)
        (folder / "videos").mkdir(parents=True)
        (folder / "scenes").mkdir(parents=True)
        (folder / "chapters" / "Chapter 1 - Rain.txt").write_text(
            "Rain over the city.", encoding="utf-8")

        def cmd(novel_id, chapter):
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
            self.assertIn("sinners_world_2", [n["id"] for n in novels], novels)
            r = client.post("/api/jobs",
                            json={"novel": "sinners_world_2", "chapter": 1})
            self.assertEqual(r.status_code, 202, r.text)
            job = self.poll_job(self.store, r.json()["job_id"])
            self.assertEqual(job["status"], "completed", job)
            self.assertIn("Sinner's World", job["output"])
            r = client.get(f"/api/jobs/{job['id']}/video")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.content, b"fake-mp4-bytes")
            r = client.get(f"/api/jobs/{job['id']}/kit")
            self.assertEqual(r.status_code, 200)  # scenes_dir etc. resolve

    def test_concurrent_kit_builds_and_cache(self):
        with mock.patch.object(clients, "llm_publish_copy", return_value=None), \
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
            mtime = dest.stat().st_mtime_ns
            again = server_mod.build_kit(fresh, root=self.root, kit_dir=kit_dir)
            self.assertEqual(again, dest)
            self.assertEqual(dest.stat().st_mtime_ns, mtime)  # cache hit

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

        def cmd(novel_id, chapter):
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

        def cmd(novel_id, chapter):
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
    """Features borrowed from the comparison (COMPARISON.md): batch range,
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
                "novel": "testnovel", "chapter": 1, "end_chapter": 100})
            self.assertEqual(r.status_code, 422)
            self.assertIn("25", r.json()["detail"])

    def test_scenes_status_and_still_serving(self):
        (self.novel / "scenes" / "ch001.json").write_text(json.dumps([
            {"scene_number": 1, "narration": "Hello world",
             "shot_size": "close-up", "mood": "tense",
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
            client.get(f"/api/jobs/{job_id}/kit")
            with zipfile.ZipFile(kit) as z:
                self.assertIn("First Title", z.read("copy.txt").decode())
            client.get(f"/api/jobs/{job_id}/kit")  # cached: side_effect not consumed
            with zipfile.ZipFile(kit) as z:
                self.assertIn("First Title", z.read("copy.txt").decode())
            client.get(f"/api/jobs/{job_id}/kit?refresh=1")
            with zipfile.ZipFile(kit) as z:
                self.assertIn("Second Title", z.read("copy.txt").decode())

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
                "novel": "testnovel", "chapter": 99, "end_chapter": 200})
            self.assertEqual(r.status_code, 422)
            # Cap counts the span: 1..100 is too large even though only
            # chapters 1 and 3 exist in it.
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1, "end_chapter": 100})
            self.assertEqual(r.status_code, 422)
            self.assertIn("100", r.json()["detail"])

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
        for name in ("ch001_scenean03.mp4", "ch001_echo04.mp4",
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
                         progress_file=self.progress, stop_file=self.stop_file)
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
        scripts = root / "hermes-skill" / "scripts"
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
        self.assertTrue((root / "hermes-skill" / "scripts"
                         / "config.json.bak-animeapp").is_file())

    def test_apply_tolerates_bom_template(self):
        # PS 5.1 wrote the template with a UTF-8 BOM once; json.loads rejects
        # that ("Unexpected UTF-8 BOM"). utf-8-sig reads must tolerate both.
        root, home = self._setup_world()
        tpl = root / "hermes-skill" / "scripts" / "config.template.json"
        tpl.write_bytes(b"\xef\xbb\xbf" + tpl.read_bytes())
        import setup as setup_mod
        cfg, _ = setup_mod.apply(root=root, fields={}, home=home)
        self.assertTrue(cfg["llm_gguf"].endswith("m.gguf"))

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
                                     health_fn=health)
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
                                 spawn=fake_spawn, health_fn=health)
        self.assertEqual(calls[0][0][0], "powershell")

        # Missing llama files -> guided error, no spawn.
        calls.clear()
        r = setup_mod.start_services(root=root, want={"llama": True},
                                     cfg={"llm_exe": "", "llm_gguf": ""},
                                     spawn=fake_spawn, health_fn=health)
        self.assertEqual(calls, [])
        self.assertIn("Connect models", r["errors"][0]["error"])

    def _add_template_keys(self, root, extra):
        tpl = root / "hermes-skill" / "scripts" / "config.template.json"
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
        scripts = root / "hermes-skill" / "scripts"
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

    def test_detect_root_token_state_fallback_glob_and_relative_cfg(self):
        root, home = self._setup_world()
        import setup as setup_mod
        scripts = root / "hermes-skill" / "scripts"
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
            cfg = json.loads((root / "hermes-skill" / "scripts"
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
        cfg_path = root / "hermes-skill" / "scripts" / "config.json"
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


if __name__ == "__main__":
    unittest.main()
