"""Tests for cli.py. Run: cd anime_app && python -m unittest test_cli

No server needed: a fake transport (method, path, body=None, params=None)
-> (status, headers, bytes) is injected into cli.main().
"""
import contextlib
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))  # anime_app/ on path

import cli


def jresp(obj, status=200, headers=None):
    return (status, headers or {"Content-Type": "application/json"},
            json.dumps(obj).encode("utf-8"))


class FakeTransport:
    """Records calls; returns queued (status, headers, bytes) or raises."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, path, body=None, params=None):
        self.calls.append({"method": method, "path": path,
                           "body": body, "params": params})
        if not self.responses:
            raise AssertionError(f"unexpected call: {method} {path}")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def run_cli(argv, transport):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv, transport=transport)
    return code, out.getvalue(), err.getvalue()


HEALTH_OK = {"ok": True, "quality": "fast",
             "llm": {"ok": True, "detail": ""},
             "comfyui": {"ok": True, "detail": ""},
             "tts": {"ok": True, "detail": "ok"},
             "ffmpeg": {"ok": True, "path": "ffmpeg", "detail": ""},
             "dashboard": {"ok": False, "detail": "down"}}


class TestHealth(unittest.TestCase):
    def test_health_ok_exit0(self):
        t = FakeTransport([jresp(HEALTH_OK)])
        code, out, _err = run_cli(["health"], t)
        self.assertEqual(code, 0)
        self.assertEqual(t.calls[0]["method"], "GET")
        self.assertEqual(t.calls[0]["path"], "/api/health")
        self.assertIn("llm: ok", out)
        self.assertIn("overall: ok", out)

    def test_health_not_ok_exit1(self):
        bad = dict(HEALTH_OK, ok=False)
        code, out, _err = run_cli(["health"], FakeTransport([jresp(bad)]))
        self.assertEqual(code, 1)
        self.assertIn("overall: not ok", out)

    def test_health_json_prints_full(self):
        code, out, _err = run_cli(["--json", "health"],
                                  FakeTransport([jresp(HEALTH_OK)]))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), HEALTH_OK)

    def test_json_flag_after_subcommand(self):
        code, out, _err = run_cli(["health", "--json"],
                                  FakeTransport([jresp(HEALTH_OK)]))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), HEALTH_OK)


class TestNovelsAndChapters(unittest.TestCase):
    def test_novels_lines(self):
        payload = [{"id": "n1", "title": "Novel One", "chapters": [1, 2, 3]},
                   {"id": "n2", "title": "Novel Two", "chapters": []}]
        t = FakeTransport([jresp(payload)])
        code, out, _err = run_cli(["novels"], t)
        self.assertEqual(code, 0)
        self.assertEqual(t.calls[0]["path"], "/api/novels")
        self.assertIn("n1\tNovel One\t3 chapters", out)
        self.assertIn("n2\tNovel Two\t0 chapters", out)

    def test_chapters_lines_and_json(self):
        t = FakeTransport([jresp([1, 2, 5])])
        code, out, _err = run_cli(["chapters", "n1"], t)
        self.assertEqual(code, 0)
        self.assertEqual(t.calls[0]["path"], "/api/novels/n1/chapters")
        self.assertEqual(out.split(), ["1", "2", "5"])

        code, out, _err = run_cli(["--json", "chapters", "n1"],
                                  FakeTransport([jresp([1, 2, 5])]))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), [1, 2, 5])


class TestStartContinue(unittest.TestCase):
    def test_start_body_incl_overrides_and_end(self):
        t = FakeTransport([jresp(
            {"job_id": "j1", "job_ids": ["j1", "j2"]}, status=202)])
        code, out, _err = run_cli(
            ["start", "my-novel", "2", "--end", "4", "--quality", "final",
             "--platform", "tiktok", "--overrides", '{"voice_speed": 1.2}'], t)
        self.assertEqual(code, 0)
        self.assertEqual(len(t.calls), 1)
        call = t.calls[0]
        self.assertEqual(call["method"], "POST")
        self.assertEqual(call["path"], "/api/jobs")
        self.assertEqual(call["body"], {
            "novel": "my-novel", "chapter": 2, "end_chapter": 4,
            "quality": "final", "platform": "tiktok",
            "overrides": {"voice_speed": 1.2}})
        self.assertEqual(out.split(), ["j1", "j2"])

    def test_start_minimal_body(self):
        t = FakeTransport([jresp({"job_id": "j1", "job_ids": ["j1"]},
                                 status=202)])
        code, out, _err = run_cli(["start", "n", "1"], t)
        self.assertEqual(code, 0)
        self.assertEqual(t.calls[0]["body"],
                         {"novel": "n", "chapter": 1, "platform": "youtube"})
        self.assertEqual(out.strip(), "j1")

    def test_start_invalid_overrides_no_call(self):
        t = FakeTransport([])
        code, _out, err = run_cli(
            ["start", "n", "1", "--overrides", "{not json"], t)
        self.assertEqual(code, 2)
        self.assertIn("--overrides", err)
        self.assertEqual(t.calls, [])

    def test_continue_hits_continue_endpoint(self):
        t = FakeTransport([jresp({"job_id": "j9", "job_ids": ["j9"]},
                                 status=202)])
        code, out, _err = run_cli(["continue", "n", "3"], t)
        self.assertEqual(code, 0)
        self.assertEqual(t.calls[0]["path"], "/api/jobs/continue")
        self.assertEqual(t.calls[0]["body"]["chapter"], 3)
        self.assertEqual(out.strip(), "j9")

    def test_wait_polls_until_completed(self):
        t = FakeTransport([
            jresp({"job_id": "abc", "job_ids": ["abc"]}, status=202),
            jresp({"id": "abc", "status": "running", "stage": "stills",
                   "detail": "scene 1/6"}),
            jresp({"id": "abc", "status": "completed", "stage": "done",
                   "detail": ""}),
        ])
        code, out, err = run_cli(
            ["start", "n", "1", "--wait", "--poll", "0"], t)
        self.assertEqual(code, 0)
        self.assertEqual([c["path"] for c in t.calls],
                         ["/api/jobs", "/api/jobs/abc", "/api/jobs/abc"])
        self.assertEqual(out.strip(), "abc")  # stdout stays parseable
        self.assertIn("stills", err)          # progress goes to stderr
        self.assertIn("scene 1/6", err)

    def test_wait_failed_exit1(self):
        t = FakeTransport([
            jresp({"job_id": "abc", "job_ids": ["abc"]}, status=202),
            jresp({"id": "abc", "status": "failed", "stage": None,
                   "detail": "", "error": "producer exit code 1"}),
        ])
        code, _out, err = run_cli(
            ["start", "n", "1", "--wait", "--poll", "0"], t)
        self.assertEqual(code, 1)
        self.assertIn("producer exit code 1", err)

    def test_wait_timeout_gives_up(self):
        running = jresp({"id": "abc", "status": "running", "stage": "x"})

        class ForeverTransport:
            def __init__(self):
                self.calls = 0

            def __call__(self, method, path, body=None, params=None):
                self.calls += 1
                if method == "POST":
                    return jresp({"job_id": "abc", "job_ids": ["abc"]},
                                 status=202)
                return running

        code, _out, err = run_cli(
            ["start", "n", "1", "--wait", "--poll", "0.01",
             "--wait-timeout", "0.15"], ForeverTransport())
        self.assertEqual(code, 2)
        self.assertIn("timed out", err)


class TestStatusJobsCancel(unittest.TestCase):
    def test_status_summary(self):
        job = {"id": "j1", "novel": "n", "chapter": 2, "status": "running",
               "stage": "stills", "detail": "scene 3", "progress": 50,
               "platform": "youtube"}
        t = FakeTransport([jresp(job)])
        code, out, _err = run_cli(["status", "j1"], t)
        self.assertEqual(code, 0)
        self.assertEqual(t.calls[0]["path"], "/api/jobs/j1")
        self.assertIn("status: running", out)
        self.assertIn("chapter: 2", out)

    def test_jobs_list(self):
        jobs = [{"id": "j1", "status": "completed", "novel": "n",
                 "chapter": 1, "platform": "youtube", "stage": "done"},
                {"id": "j2", "status": "running", "novel": "n",
                 "chapter": 2, "platform": "tiktok", "stage": "stills"}]
        t = FakeTransport([jresp(jobs)])
        code, out, _err = run_cli(["jobs"], t)
        self.assertEqual(code, 0)
        self.assertIn("j1 completed n ch001", out)
        self.assertIn("j2 running n ch002", out)

    def test_cancel_one(self):
        t = FakeTransport([jresp({"id": "j1", "status": "cancelled"})])
        code, out, _err = run_cli(["cancel", "j1"], t)
        self.assertEqual(code, 0)
        self.assertEqual(t.calls[0]["method"], "POST")
        self.assertEqual(t.calls[0]["path"], "/api/jobs/j1/cancel")
        self.assertIn("j1: cancelled", out)

    def test_cancel_all_hits_cancel_all(self):
        t = FakeTransport([jresp([{"id": "j1", "status": "cancelled"},
                                  {"id": "j2", "status": "cancelled"}])])
        code, out, _err = run_cli(["cancel", "--all"], t)
        self.assertEqual(code, 0)
        self.assertEqual(t.calls[0]["method"], "POST")
        self.assertEqual(t.calls[0]["path"], "/api/jobs/cancel-all")
        self.assertIn("j2: cancelled", out)

    def test_cancel_neither_no_call(self):
        t = FakeTransport([])
        code, _out, err = run_cli(["cancel"], t)
        self.assertEqual(code, 2)
        self.assertIn("--all", err)
        self.assertEqual(t.calls, [])


class TestBoardKitSetup(unittest.TestCase):
    def test_board_writes_jpeg(self):
        jpeg = b"\xff\xd8fake-jpeg"
        t = FakeTransport([(200, {"Content-Type": "image/jpeg"}, jpeg)])
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "board.jpg"
            code, out, _err = run_cli(
                ["board", "n1", "3", "--out", str(out_path)], t)
            self.assertEqual(code, 0)
            self.assertEqual(t.calls[0]["path"],
                             "/api/novels/n1/chapters/3/board")
            self.assertEqual(out_path.read_bytes(), jpeg)
            self.assertIn(str(out_path), out)

    def test_kit_writes_zip_to_dir(self):
        blob = b"PK\x03\x04fake-zip"
        headers = {"Content-Disposition":
                   'attachment; filename="n1_ch001_kit.zip"'}
        t = FakeTransport([(200, headers, blob)])
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _err = run_cli(["kit", "j1", "--out", tmp], t)
            self.assertEqual(code, 0)
            self.assertEqual(t.calls[0]["path"], "/api/jobs/j1/kit")
            written = Path(tmp) / "n1_ch001_kit.zip"
            self.assertEqual(written.read_bytes(), blob)
            self.assertIn(str(written), out)
            self.assertIn(f"{len(blob)} bytes", out)

    def test_kit_out_zip_file_path(self):
        blob = b"PKzip"
        t = FakeTransport([(200, {}, blob)])
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "my.zip"
            code, _out, _err = run_cli(
                ["kit", "j1", "--out", str(out_path)], t)
            self.assertEqual(code, 0)
            self.assertEqual(out_path.read_bytes(), blob)

    def test_setup_status_summary(self):
        payload = {"config_state": "configured",
                   "config_path": "C:/cfg/config.json",
                   "tts_ref_ready": False, "tts_ref_reason": "no ref.wav",
                   "tts_deps": {"torch": True, "qwen_tts": False,
                                "soundfile": True}}
        t = FakeTransport([jresp(payload)])
        code, out, _err = run_cli(["setup-status"], t)
        self.assertEqual(code, 0)
        self.assertEqual(t.calls[0]["path"], "/api/setup/status")
        self.assertIn("config_state: configured", out)
        self.assertIn("tts_ref_ready: False", out)
        self.assertIn("tts_ref_reason: no ref.wav", out)
        self.assertIn("torch=True", out)
        self.assertIn("qwen_tts=False", out)


class TestErrors(unittest.TestCase):
    def test_http_422_detail_surfaces_exit2(self):
        body = json.dumps(
            {"detail": "quality must be 'fast' or 'final'"}).encode()
        t = FakeTransport([(422, {}, body)])
        code, out, err = run_cli(["start", "n", "1"], t)
        self.assertEqual(code, 2)
        self.assertIn("quality must be 'fast' or 'final'", err)
        self.assertEqual(out, "")

    def test_http_404_detail_surfaces(self):
        body = json.dumps({"detail": "unknown job: xyz"}).encode()
        t = FakeTransport([(404, {}, body)])
        code, _out, err = run_cli(["status", "xyz"], t)
        self.assertEqual(code, 2)
        self.assertIn("unknown job: xyz", err)

    def test_connection_error_hint_exit2(self):
        t = FakeTransport([urllib.error.URLError("Connection refused")])
        code, out, err = run_cli(["health"], t)
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("is the app running?", err)
        self.assertIn("run_app.bat", err)
        self.assertIn("uvicorn", err)


if __name__ == "__main__":
    unittest.main()
