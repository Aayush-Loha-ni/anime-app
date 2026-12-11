"""Wave-2 integration tests: overrides validation, chapter import, rights
approval, scene edit, publish gates, update check, costs, streaming proxy.
Run: cd anime_app && python -m unittest test_integration
"""
import json
import re
import sys
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import clients
import server as server_mod
from test_anime_app import AnimeAppCase


class Wave2Tests(AnimeAppCase):
    # -- overrides validation ---------------------------------------------
    def test_overrides_validation(self):
        self.assertEqual(server_mod.validate_overrides(None), {})
        self.assertEqual(server_mod.validate_overrides({"voice_speed": 5}),
                         {"voice_speed": 2.0})  # clamped to schema max
        self.assertEqual(server_mod.validate_overrides({"subtitles": "yes"}),
                         {"subtitles": True})
        self.assertEqual(
            server_mod.validate_overrides({"voice_speeds": {"A": 9}}),
            {"voice_speeds": {"A": 2.0}})
        for bad in ({"nope": 1}, {"fps": True}, {"animation_style": "bogus"},
                    {"platform": "tiktok"}, {"voice_speed": "loud"},
                    {"tts_replacements": {"x": "y" * 201}},
                    {"music_track": ["a.mp3"]}):
            with self.assertRaises(Exception, msg=str(bad)):
                server_mod.validate_overrides(bad)

    def test_create_job_rejects_bad_override(self):
        with self.make_client() as client:
            r = client.post("/api/jobs", json={
                "novel": "testnovel", "chapter": 1,
                "overrides": {"bogus_key": 1}})
            self.assertEqual(r.status_code, 422)

    # -- chapter import ------------------------------------------------------
    def test_import_chapter_native(self):
        with self.make_client() as client:
            r = client.post("/api/novels/testnovel/chapters/import", json={
                "text": "Chapter two text here.", "filename": "Chapter 2.txt"})
            self.assertEqual(r.status_code, 201, r.text)
            self.assertEqual(r.json()["chapter"], 2)
            # never overwrite: same filename bumps to a fresh chapter file
            r = client.post("/api/novels/testnovel/chapters/import", json={
                "text": "Another.", "filename": "Chapter 2.txt"})
            self.assertEqual(r.status_code, 201)
            self.assertNotEqual(r.json()["filename"], "Chapter 2.txt")
            r = client.post("/api/novels/testnovel/chapters/import",
                            json={"text": "   "})
            self.assertEqual(r.status_code, 400)
            r = client.post("/api/novels/testnovel/chapters/import", json={
                "text": "x", "filename": "../evil.txt"})
            self.assertEqual(r.status_code, 201)  # basename-stripped, contained
            self.assertEqual(r.json()["filename"], "chapter_4.txt")
            self.assertTrue((self.novel / "chapters" / r.json()["filename"]).is_file())
            self.assertFalse((self.novel / "evil.txt").is_file())

    def test_import_chapter_directory_collision_and_link_race(self):
        (self.novel / "chapters" / "chapter_9.txt").mkdir()
        with self.make_client() as client:
            # Target name occupied by a DIRECTORY: never crash, never
            # write into it -- bump to the next free chapter file.
            r = client.post("/api/novels/testnovel/chapters/import", json={
                "text": "Chapter nine text.", "filename": "chapter_9.txt"})
            self.assertEqual(r.status_code, 201, r.text)
            self.assertTrue((self.novel / "chapters"
                             / "chapter_9.txt").is_dir())
            self.assertTrue((self.novel / "chapters"
                             / r.json()["filename"]).is_file())
            # Lost link race (concurrent import took the name first):
            # retry with the next free name instead of overwriting.
            real_link = server_mod.os.link
            attempts = [0]

            def flaky_link(src, dst, *a, **k):
                attempts[0] += 1
                if attempts[0] == 1:
                    raise FileExistsError("simulated concurrent import")
                return real_link(src, dst, *a, **k)

            with mock.patch.object(server_mod.os, "link", flaky_link):
                r = client.post("/api/novels/testnovel/chapters/import",
                                json={"text": "Chapter two text.",
                                      "filename": "Chapter 2.txt"})
            self.assertEqual(r.status_code, 201, r.text)
            self.assertNotEqual(r.json()["filename"], "Chapter 2.txt")
            stored = (self.novel / "chapters" / r.json()["filename"])
            self.assertEqual(stored.read_text(encoding="utf-8"),
                             "Chapter two text.")
            self.assertFalse(
                (self.novel / "chapters" / "Chapter 2.txt").exists())
            leftovers = list((self.novel / "chapters").glob(".*.tmp"))
            self.assertEqual(leftovers, [])

    # -- rights approval ------------------------------------------------------
    def test_rights_approve_native(self):
        manifest = {"novel_adaptation_rights": {
                        "commercial_use": "non-commercial",
                        "owner_confirmation": False},
                    "voice": {"commercial_use": "", "owner_confirmation": False}}
        (self.novel / "rights_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8")
        with self.make_client() as client:
            r = client.post("/api/novels/testnovel/rights/approve")
            self.assertEqual(r.status_code, 200, r.text)
            body = r.json()
            saved = json.loads((self.novel / "rights_manifest.json")
                               .read_text(encoding="utf-8"))
            # confirmed, but non-commercial is NEVER flipped to yes
            self.assertTrue(saved["novel_adaptation_rights"]["owner_confirmation"])
            self.assertEqual(saved["novel_adaptation_rights"]["commercial_use"],
                             "non-commercial")
            self.assertEqual(saved["voice"]["commercial_use"], "yes")
            # render gate passes (non-commercial = warning); the PUBLISH
            # gate is what blocks, verified in test_publish_rights_blocked
            self.assertTrue(body["ok"])

    def test_rights_approve_non_dict_entry_normalized(self):
        manifest = {"novel_adaptation_rights": "junk-hand-edit",
                    "voice": {"commercial_use": "", "owner_confirmation": False}}
        (self.novel / "rights_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8")
        with self.make_client() as client:
            r = client.post("/api/novels/testnovel/rights/approve")
            self.assertEqual(r.status_code, 200, r.text)
            saved = json.loads((self.novel / "rights_manifest.json")
                               .read_text(encoding="utf-8"))
            self.assertIsInstance(
                saved["novel_adaptation_rights"], dict)
            self.assertTrue(
                saved["novel_adaptation_rights"]["owner_confirmation"])

    # -- scene update ---------------------------------------------------------
    def test_scene_update_local_validation_and_proxy(self):
        (self.novel / "scenes" / "ch001.json").write_text(json.dumps([
            {"scene_number": 1, "narration": "old", "shot_size": "close-up",
             "mood": "tense"}]), encoding="utf-8")
        seen = {}

        def fake_dash(method, path, json_body=None, params=None, timeout=120):
            seen.update(method=method, path=path, body=json_body)
            return 200, {"updated": True}

        with mock.patch.object(clients, "dash_request", fake_dash), \
             self.make_client() as client:
            r = client.post("/api/novels/testnovel/chapters/1/scenes/1", json={
                "fields": {"narration": "new line", "shot_size": "wide"}})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(seen["path"], "scene/update")
            self.assertEqual(seen["body"]["fields"]["narration"], "new line")
            r = client.post("/api/novels/testnovel/chapters/1/scenes/1", json={
                "fields": {"bogus_field": "x"}})
            self.assertEqual(r.status_code, 422)
            r = client.post("/api/novels/testnovel/chapters/1/scenes/9", json={
                "fields": {"mood": "calm"}})
            self.assertEqual(r.status_code, 404)

    # -- publish gates ----------------------------------------------------------
    def test_publish_gates(self):
        (self.novel / "videos" / "ch001_youtube.mp4").write_bytes(b"fake")
        with mock.patch.object(clients, "engine_config",
                               return_value={"publish": {"enabled": False}}), \
             self.make_client() as client:
            job_dir = self.novel / "videos"
            job = self.store.create("testnovel", 1)
            self.store._update(job["id"], status="completed",
                               output=str(job_dir / "ch001_youtube.mp4"))
            r = client.post("/api/publish", json={"job_id": job["id"]})
            self.assertEqual(r.status_code, 409)
            self.assertIn("disabled", r.json()["detail"])

    def test_publish_rights_blocked(self):
        (self.novel / "videos" / "ch001_youtube.mp4").write_bytes(b"fake")
        (self.novel / "rights_manifest.json").write_text(json.dumps({
            "novel_adaptation_rights": {"commercial_use": "non-commercial",
                                        "owner_confirmation": True}}),
            encoding="utf-8")
        with mock.patch.object(clients, "engine_config",
                               return_value={"publish": {"enabled": True}}), \
             self.make_client() as client:
            job = self.store.create("testnovel", 1)
            self.store._update(job["id"], status="completed",
                               output=str(self.novel / "videos" / "ch001_youtube.mp4"))
            r = client.post("/api/publish", json={"job_id": job["id"]})
            self.assertEqual(r.status_code, 409)
            self.assertIn("rights gate", r.json()["detail"])

    def test_publish_refused_for_non_completed_job(self):
        # A queued job whose chapter already has an episode on disk from
        # an earlier render must NOT publish that stale file.
        (self.novel / "videos" / "ch001_youtube.mp4").write_bytes(b"fake")
        with mock.patch.object(clients, "engine_config",
                               return_value={"publish": {"enabled": True}}), \
             self.make_client() as client:
            job = self.store.create("testnovel", 1)  # stays 'queued'
            self.store._update(
                job["id"], output=str(self.novel / "videos"
                                      / "ch001_youtube.mp4"))
            r = client.post("/api/publish", json={"job_id": job["id"]})
            self.assertEqual(r.status_code, 409, r.text)
            self.assertIn("only a completed job", r.json()["detail"])

    def test_publish_happy_path(self):
        (self.novel / "videos" / "ch001_youtube.mp4").write_bytes(b"fake")
        (self.novel / "rights_manifest.json").write_text(json.dumps({
            "novel_adaptation_rights": {"commercial_use": "yes",
                                        "owner_confirmation": True}}),
            encoding="utf-8")
        seen = {}

        def fake_build(*a, **kw):
            seen["build"] = kw
            return {"dir": "pkg"}

        def fake_pub(pkg, cfg, logs):
            seen["pkg"] = pkg
            logs.append("published")
            return {"results": {"youtube": {"ok": True}}}

        with mock.patch.object(clients, "engine_config",
                               return_value={"publish": {"enabled": True}}), \
             mock.patch.object(server_mod, "_build_release_package",
                               fake_build), \
             mock.patch.object(server_mod, "_publish_package", fake_pub), \
             self.make_client() as client:
            job = self.store.create("testnovel", 1)
            self.store._update(job["id"], status="completed",
                               output=str(self.novel / "videos"
                                          / "ch001_youtube.mp4"))
            r = client.post("/api/publish", json={"job_id": job["id"]})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()["results"],
                             {"youtube": {"ok": True}})
            self.assertTrue(r.json()["package_dir"].endswith(
                str(Path("release_package") / "ch001")))
            self.assertIn("rights_manifest", seen["build"])

    # -- index.html integrity -----------------------------------------------------
    def test_index_html_id_integrity(self):
        html = (Path(server_mod.__file__).resolve().parent
                / "static" / "index.html").read_text(encoding="utf-8")
        ids = set(re.findall(r'id="([^"]+)"', html))
        for ref in sorted(set(re.findall(r'\$\("([^"]+)"\)', html))):
            self.assertIn(ref, ids, f"JS references missing element #{ref}")
        for target in sorted(set(re.findall(r'<label for="([^"]+)"', html))):
            self.assertIn(target, ids, f"label for={target} has no element")
        self.assertIn("update-note", ids)
        for svc in ("llm", "comfyui", "tts", "ffmpeg"):
            self.assertIn(f"svc-{svc}", ids)  # svcPill contract
        self.assertNotIn("void r;", html)  # out-of-scope ReferenceError

    # -- update check + costs ---------------------------------------------------
    def test_update_check_shapes(self):
        class FakeResp:
            status_code = 401

            def json(self):
                return {}

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def get(self, url, headers=None):
                return FakeResp()

        with mock.patch.object(server_mod.httpx, "AsyncClient",
                               lambda **kw: FakeClient()), \
             self.make_client() as client:
            r = client.get("/api/update/check")
            self.assertEqual(r.status_code, 200)
            self.assertFalse(r.json()["update_available"])
            self.assertEqual(r.json()["current"], server_mod.APP_VERSION)

    def test_update_check_with_release_assets(self):
        release = {
            "tag_name": "v9.9.9", "html_url": "https://example.test/r",
            "assets": [
                {"name": "AnimeApp-Setup.exe",
                 "url": "https://api.example.test/assets/1",
                 "browser_download_url": "https://example.test/s.exe",
                 "size": 12345},
                {"name": "SHA256SUMS.txt",
                 "url": "https://api.example.test/assets/2"},
                {"name": "AnimeApp-Portable.zip",
                 "url": "https://api.example.test/assets/3",
                 "size": 999},
            ]}

        class FakeResp:
            status_code = 200

            def json(self):
                return release

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def get(self, url, headers=None):
                self.url, self.headers = url, headers
                return FakeResp()

        with mock.patch.object(server_mod.httpx, "AsyncClient",
                               lambda **kw: FakeClient()), \
             self.make_client() as client:
            r = client.get("/api/update/check")
            self.assertEqual(r.status_code, 200)
            d = r.json()
            self.assertEqual(d["latest"], "9.9.9")
            self.assertTrue(d["update_available"])
            self.assertEqual(d["asset"], {
                "name": "AnimeApp-Setup.exe",
                "url": "https://api.example.test/assets/1", "size": 12345})
            self.assertIn("installable", d)

    def test_update_install_guards_and_happy_path(self):
        upd = server_mod.updater_mod
        active = server_mod.jobs.JobStore.has_active
        with self.make_client() as client:
            # Mid-render: refused before anything downloads.
            with mock.patch.object(server_mod.jobs.JobStore, "has_active",
                                   lambda self: True):
                r = client.post("/api/update/install")
                self.assertEqual(r.status_code, 409)
            # Dev layout: install only exists in the packaged app.
            with mock.patch.object(server_mod.jobs.JobStore, "has_active",
                                   lambda self: False), \
                 mock.patch.object(upd, "packaged_app_dir", lambda: None):
                r = client.post("/api/update/install")
                self.assertEqual(r.status_code, 400)
            # Happy path delegates to updater.install_latest.
            with mock.patch.object(server_mod.jobs.JobStore, "has_active",
                                   lambda self: False), \
                 mock.patch.object(upd, "packaged_app_dir",
                                   lambda: Path("C:/fake/AnimeApp")), \
                 mock.patch.object(upd, "install_latest",
                                   return_value={"version": "9.9.9"}) as inst:
                r = client.post("/api/update/install")
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json(), {"ok": True, "version": "9.9.9",
                                            "restarting": True})
                inst.assert_called_once_with()
        self.assertEqual(server_mod.jobs.JobStore.has_active, active)

    def test_updater_pure_helpers(self):
        upd = server_mod.updater_mod
        info = upd.parse_release({
            "tag_name": "v1.2.3", "html_url": "u",
            "assets": [{"name": "SHA256SUMS.txt",
                        "browser_download_url": "sums"}]})
        self.assertEqual(info["version"], "1.2.3")
        self.assertIsNone(info["setup"])  # no Setup.exe asset
        self.assertEqual(info["sums_url"], "sums")
        sums = ("a" * 64 + "  AnimeApp-Portable.zip\n"
                + "B" * 64 + " *AnimeApp-Setup.exe\n")
        self.assertEqual(upd.expected_sha(sums, "AnimeApp-Setup.exe"), "b" * 64)
        self.assertIsNone(upd.expected_sha(sums, "nope.exe"))
        self.assertIn("/VERYSILENT", upd.helper_script(
            Path("C:/t/AnimeApp-Setup.exe"), Path("C:/app")))

    def test_costs_endpoint(self):
        (self.root / "cost_log.json").write_text(json.dumps([
            {"chapter": 1, "timestamp": "2026-09-30T19:08:10", "scenes": 25,
             "h3_clips": 14, "output_mb": 149.4},
            {"chapter": 2, "timestamp": "2026-10-01T10:00:00", "scenes": 9,
             "h3_clips": 3, "output_mb": 40.0},
        ]), encoding="utf-8")
        with self.make_client() as client:
            r = client.get("/api/costs?chapter=1")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["count"], 1)
            self.assertEqual(r.json()["entries"][0]["output_mb"], 149.4)


class DownloadTests(AnimeAppCase):
    def _home(self):
        home = self.tmp / "dlhome"
        (home / "llama-server" / "models").mkdir(parents=True)
        return home

    def _wait_state(self, setup_mod, item_id):
        import time as _t
        deadline = _t.time() + 10
        while _t.time() < deadline:
            for s in setup_mod.download_statuses():
                if s["item"] == item_id and s["state"] in ("done", "failed"):
                    return s
            _t.sleep(0.05)
        self.fail(f"download {item_id} never finished")

    def test_manifest_shape(self):
        import setup as setup_mod
        home = self._home()
        items = setup_mod.download_manifest(root=self.root, cfg={}, home=home)
        by_id = {i["id"]: i for i in items}
        for want in ("llama-bin", "script-model", "comfyui", "qwen-image",
                     "h3-model", "h3-text-encoder", "qwen-vae"):
            self.assertIn(want, by_id)
        self.assertTrue(by_id["script-model"]["dest"].endswith(".i1-IQ4_XS.gguf"))
        self.assertEqual(by_id["qwen-vae"]["kind"], "guide")
        self.assertFalse(by_id["script-model"]["present"])

    def test_download_checksum_refusal(self):
        import setup as setup_mod
        home = self._home()

        class FakeResp:
            status_code = 200
            headers = {"content-length": "13"}

            def iter_bytes(self, n):
                return [b"not-the-model"]

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def factory(url, headers):
            return FakeResp()

        st = setup_mod.start_download("script-model", root=self.root, cfg={},
                                      home=home, _stream_factory=factory)
        final = self._wait_state(setup_mod, "script-model")
        self.assertEqual(final["state"], "failed")
        self.assertIn("checksum mismatch", final["error"])
        dest = home / "llama-server" / "models" / \
            "gemma-4-26B-A4B-it-ultra-uncensored-heretic.i1-IQ4_XS.gguf"
        self.assertFalse(dest.exists())

    def test_download_resume_range(self):
        import setup as setup_mod
        home = self._home()
        dest = home / "llama-server" / "models" / "Qwen3VL-8B-Instruct-Q4_K_M.gguf"
        dest.with_name(dest.name + ".part").write_bytes(b"abc")
        seen_headers = {}

        class FakeResp:
            status_code = 206
            # Proven offset: only then may the resume append.
            headers = {"content-length": "3", "content-range": "bytes 3-5/6"}

            def iter_bytes(self, n):
                return [b"def"]

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def factory(url, headers):
            seen_headers.update(headers)
            return FakeResp()

        with mock.patch.object(setup_mod, "_hf_sha256", return_value=None):
            setup_mod.start_download("vlm-model", root=self.root, cfg={},
                                     home=home, _stream_factory=factory)
            final = self._wait_state(setup_mod, "vlm-model")
        self.assertEqual(final["state"], "done", final)
        self.assertEqual(seen_headers.get("Range"), "bytes=3-")
        self.assertEqual(dest.read_bytes(), b"abcdef")

    def test_download_resolve_failure_does_not_wedge(self):
        import setup as setup_mod
        home = self._home()
        # Resolution (HF/GitHub API) blows up BEFORE the worker spawns:
        # the item must land in 'failed', not stay 'running' forever
        # (which would 409 every retry).
        with mock.patch.object(setup_mod, "_resolve_files",
                               side_effect=RuntimeError("network down")):
            st = setup_mod.start_download("vlm-model", root=self.root,
                                          cfg={}, home=home)
        self.assertEqual(st["state"], "failed")
        self.assertIn("could not resolve", st["error"])

        class FakeResp:
            status_code = 200
            headers = {"content-length": "3"}

            def iter_bytes(self, n):
                return [b"abc"]

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        # ...and a later attempt for the same item can run (not wedged).
        with mock.patch.object(setup_mod, "_hf_sha256", return_value=None):
            setup_mod.start_download(
                "vlm-model", root=self.root, cfg={}, home=home,
                _stream_factory=lambda u, h: FakeResp())
            final = self._wait_state(setup_mod, "vlm-model")
        self.assertEqual(final["state"], "done", final)

    def test_download_content_range_mismatch_restarts(self):
        import setup as setup_mod
        home = self._home()
        dest = home / "llama-server" / "models" \
            / "Qwen3VL-8B-Instruct-Q4_K_M.gguf"
        dest.with_name(dest.name + ".part").write_bytes(b"abc")

        class FakeResp:
            status_code = 206
            # Server honoured a Range but at the WRONG offset (999, not
            # the 3 bytes we hold): appending would splice two files.
            headers = {"content-length": "3",
                       "content-range": "bytes 999-1001/1002"}

            def iter_bytes(self, n):
                return [b"def"]

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        with mock.patch.object(setup_mod, "_hf_sha256", return_value=None):
            setup_mod.start_download(
                "vlm-model", root=self.root, cfg={}, home=home,
                _stream_factory=lambda u, h: FakeResp())
            final = self._wait_state(setup_mod, "vlm-model")
        self.assertEqual(final["state"], "done", final)
        self.assertEqual(dest.read_bytes(), b"def")  # restarted clean

    def test_extract_zip_rejects_traversal_member(self):
        import setup as setup_mod
        evil_zip = self.tmp / "evil.zip"
        with zipfile.ZipFile(evil_zip, "w") as z:
            z.writestr("ok.txt", "ok")
            z.writestr("../evil.txt", "pwned")
        out = self.tmp / "extract"
        with self.assertRaises(ValueError):
            setup_mod._extract_zip_safe(evil_zip, out)
        self.assertFalse((self.tmp / "evil.txt").exists())
        self.assertFalse((out / "ok.txt").exists())  # nothing extracted

    def test_tar_listing_rejects_traversal(self):
        import setup as setup_mod
        for bad in ("../evil.txt", "a/../../evil.txt", "/abs/evil.txt",
                    "C:/evil.txt", "a/b -> ../../evil.txt",
                    "a -> /etc/passwd"):
            with self.assertRaises(ValueError, msg=bad):
                setup_mod._check_archive_listing(bad + "\n")
        # Legit portable-archive shapes pass (incl. an in-tree link).
        setup_mod._check_archive_listing(
            "ComfyUI_windows_portable/\n"
            "ComfyUI_windows_portable/ComfyUI/main.py\n"
            "a/b -> ../c.txt\n")

    def test_github_asset_prefers_x64(self):
        import setup as setup_mod

        class FakeResp:
            def raise_for_status(self):
                pass

            def json(self):
                return {"assets": [
                    {"name": "llama-bin-win-cuda-arm64.zip",
                     "browser_download_url": "u-arm", "digest": ""},
                    {"name": "llama-bin-win-cuda-x64.zip",
                     "browser_download_url": "u-x64",
                     "digest": "sha256:abc"},
                    {"name": "llama-bin-win-cpu-x64.zip",
                     "browser_download_url": "u-cpu", "digest": ""},
                ]}

        with mock.patch.object(setup_mod.httpx, "get",
                               lambda url, **kw: FakeResp()):
            assets = setup_mod._github_latest_asset(
                "ggml-org/llama.cpp", "win-cuda", ".zip")
        self.assertEqual([a["name"] for a in assets],
                         ["llama-bin-win-cuda-x64.zip"])

    def test_portable_comfy_detect(self):
        import setup as setup_mod
        home = self._home()
        cui = home / "ComfyUI" / "ComfyUI_windows_portable" / "ComfyUI"
        cui.mkdir(parents=True)
        (cui / "main.py").write_text("# stub", encoding="utf-8")
        py = cui.parent / "python_embeded" / "python.exe"
        py.parent.mkdir(parents=True)
        py.write_bytes(b"x")
        d = setup_mod.detect(root=self.root, cfg={}, home=home)
        self.assertIsNotNone(d["comfy_headless"])
        self.assertTrue(d["comfy_headless"]["python"].endswith(
            str(Path("python_embeded") / "python.exe")))


if __name__ == "__main__":
    unittest.main()
