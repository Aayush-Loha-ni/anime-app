"""Tests for mcp_server (IMPROVEMENTS.md §6 #18).
Run: cd anime_app && python -m unittest test_mcp -v

httpx.MockTransport stands in for the live :8010 app: no server, GPU or
SDK-server process needed (the SDK itself must be installed -- see
mcp_server.py docstring).
"""
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))  # anime_app/ on path

import httpx

try:
    import mcp_server
except ImportError as e:  # SDK absent (e.g. bare CI): whole module is moot
    raise unittest.SkipTest(f"mcp SDK not installed: {e}")

from mcp_server import (anime_cancel_all, anime_cancel_job, anime_continue_job,
                        anime_download_kit, anime_health, anime_list_jobs,
                        anime_list_novels, anime_setup_status, anime_start_job,
                        anime_job_status, anime_storyboard, create_server)


def _fake_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("copy.txt", "TITLE\nX\n")
    return buf.getvalue()


class FakeBackend:
    """Records (method, path, json-body) and answers like server.py would."""

    def __init__(self):
        self.seen = []
        self.kit = _fake_zip()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        path = request.url.path
        self.seen.append((request.method, path, body))
        routes = {
            ("GET", "/api/health"): (200, {"llm": {"ok": True}}),
            ("GET", "/api/novels"): (200, [{"id": "sin", "chapters": [1, 2]}]),
            ("POST", "/api/jobs"): (202, {"job_id": "j1", "poll_after_sec": 3}),
            ("POST", "/api/jobs/continue"): (202, {"job_id": "j2",
                                                  "poll_after_sec": 3}),
            ("GET", "/api/jobs"): (200, [{"id": "j1", "status": "completed"}]),
            ("GET", "/api/jobs/j1"): (200, {"id": "j1", "status": "completed",
                                            "progress": 100}),
            ("POST", "/api/jobs/j1/cancel"): (200, {"id": "j1",
                                                   "status": "cancelled"}),
            ("POST", "/api/jobs/cancel-all"): (200, {"cancelled": 1}),
            ("GET", "/api/novels/sin/chapters/2/scenes"):
                (200, {"novel": "sin", "chapter": 2, "scenes": [{"scene": 1}]}),
            ("GET", "/api/setup/status"): (200, {"ready": True}),
        }
        if (request.method, path) == ("GET", "/api/jobs/j1/kit"):
            return httpx.Response(
                200, content=self.kit, headers={
                    "content-type": "application/zip",
                    "content-disposition":
                        'attachment; filename="sin_ch001_kit.zip"'})
        if (request.method, path) in routes:
            status, payload = routes[(request.method, path)]
            return httpx.Response(status, json=payload)
        # anything else: FastAPI-style 404
        return httpx.Response(
            404, json={"detail": f"unknown job: {path.rsplit('/', 1)[-1]}"})


class McpToolsCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.backend = FakeBackend()
        self.client = httpx.AsyncClient(
            transport=httpx.MockTransport(self.backend), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_health_and_lists_passthrough(self):
        self.assertEqual(await anime_health(self.client), {"llm": {"ok": True}})
        self.assertEqual(await anime_list_novels(self.client),
                         [{"id": "sin", "chapters": [1, 2]}])
        self.assertEqual(await anime_list_jobs(self.client),
                         [{"id": "j1", "status": "completed"}])
        self.assertEqual([s[1] for s in self.backend.seen],
                         ["/api/health", "/api/novels", "/api/jobs"])

    async def test_start_job_minimal_uses_platform_default(self):
        out = await anime_start_job("sin", 1, client=self.client)
        self.assertEqual(out["job_id"], "j1")
        self.assertEqual(self.backend.seen[-1],
                         ("POST", "/api/jobs",
                          {"novel": "sin", "chapter": 1,
                           "platform": "youtube"}))

    async def test_start_job_full_incl_overrides_passthrough(self):
        await anime_start_job("sin", 1, end_chapter=3, quality="final",
                              platform="tiktok",
                              overrides={"voice_speed": 1.2,
                                         "subtitles": "off"},
                              client=self.client)
        self.assertEqual(self.backend.seen[-1],
                         ("POST", "/api/jobs",
                          {"novel": "sin", "chapter": 1, "platform": "tiktok",
                           "end_chapter": 3, "quality": "final",
                           "overrides": {"voice_speed": 1.2,
                                         "subtitles": "off"}}))

    async def test_continue_job_posts_to_continue(self):
        out = await anime_continue_job("sin", 2, quality="fast",
                                       client=self.client)
        self.assertEqual(out["job_id"], "j2")
        self.assertEqual(self.backend.seen[-1],
                         ("POST", "/api/jobs/continue",
                          {"novel": "sin", "chapter": 2, "quality": "fast",
                           "platform": "youtube"}))

    async def test_job_status_and_cancel(self):
        self.assertEqual((await anime_job_status("j1", self.client))["status"],
                         "completed")
        self.assertEqual(self.backend.seen[-1],
                         ("GET", "/api/jobs/j1", None))
        await anime_cancel_job("j1", self.client)
        self.assertEqual(self.backend.seen[-1],
                         ("POST", "/api/jobs/j1/cancel", None))

    async def test_cancel_all_storyboard_setup_status(self):
        await anime_cancel_all(self.client)
        self.assertEqual(self.backend.seen[-1],
                         ("POST", "/api/jobs/cancel-all", None))
        out = await anime_storyboard("sin", 2, self.client)
        self.assertEqual(out["scenes"], [{"scene": 1}])
        self.assertEqual(self.backend.seen[-1],
                         ("GET", "/api/novels/sin/chapters/2/scenes", None))
        self.assertEqual(await anime_setup_status(self.client),
                         {"ready": True})
        self.assertEqual(self.backend.seen[-1],
                         ("GET", "/api/setup/status", None))

    async def test_http_404_becomes_error_dict_not_exception(self):
        out = await anime_job_status("unknown", self.client)
        self.assertEqual(out, {"status": 404, "detail": "unknown job: unknown"})

    async def test_download_kit_writes_file_and_returns_path_size(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"ANIME_APP_KIT_DIR": td}):
                out = await anime_download_kit("j1", client=self.client)
            dest = Path(td) / "sin_ch001_kit.zip"
            self.assertEqual(out, {"path": str(dest),
                                   "size": len(self.backend.kit)})
            self.assertEqual(dest.read_bytes(), self.backend.kit)
            self.assertEqual(self.backend.seen[-1],
                             ("GET", "/api/jobs/j1/kit", None))

    async def test_download_kit_404_is_error_dict_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            out = await anime_download_kit("unknown", client=self.client,
                                           kit_dir=td)
            self.assertEqual(out["status"], 404)
            self.assertEqual(list(Path(td).iterdir()), [])

    async def test_transport_error_raises_clear_runtime_error(self):
        def boom(request):
            raise httpx.ConnectError("refused", request=request)

        async with httpx.AsyncClient(
                transport=httpx.MockTransport(boom),
                base_url="http://test") as c:
            with self.assertRaisesRegex(RuntimeError, "unreachable"):
                await anime_health(c)

    async def test_default_factory_uses_env_base_url(self):
        with mock.patch.dict(os.environ,
                             {"ANIME_APP_URL": "http://127.0.0.1:9999/"}):
            async with mcp_server._default_client_factory() as c:
                self.assertEqual(str(c.base_url).rstrip("/"),
                                 "http://127.0.0.1:9999")

    async def test_empty_env_base_url_falls_back_to_default(self):
        # An explicitly EMPTY ANIME_APP_URL must not become a relative
        # base_url (opaque httpx failures); it means "unset".
        with mock.patch.dict(os.environ, {"ANIME_APP_URL": ""}):
            self.assertEqual(mcp_server._base_url(),
                             "http://127.0.0.1:8010")
        with mock.patch.dict(os.environ,
                             {"ANIME_APP_URL": "http://127.0.0.1:9999///"}):
            self.assertEqual(mcp_server._base_url(),
                             "http://127.0.0.1:9999")

    async def test_server_constructs_tool_names_and_schemas(self):
        factory = lambda: httpx.AsyncClient(  # noqa: E731
            transport=httpx.MockTransport(self.backend),
            base_url="http://test")
        server = create_server(httpx_client_factory=factory)
        self.assertEqual(mcp_server.mcp.name, "anime-app")
        tools = await server.list_tools()
        self.assertEqual({t.name for t in tools}, {
            "anime_health", "anime_list_novels", "anime_start_job",
            "anime_continue_job", "anime_job_status", "anime_list_jobs",
            "anime_cancel_job", "anime_cancel_all", "anime_download_kit",
            "anime_storyboard", "anime_setup_status"})
        start = next(t for t in tools if t.name == "anime_start_job")
        props = start.input_schema["properties"]
        self.assertEqual(set(props), {"novel", "chapter", "end_chapter",
                                      "quality", "platform", "overrides"})
        self.assertEqual(set(start.input_schema["required"]),
                         {"novel", "chapter"})
        self.assertEqual(props["platform"]["default"], "youtube")
        # wrapper wiring: factory-made client reaches the backend
        result = await server.call_tool("anime_health", {})
        content = getattr(result, "content", None) or result[0]
        self.assertEqual(json.loads(content[0].text), {"llm": {"ok": True}})


if __name__ == "__main__":
    unittest.main()
