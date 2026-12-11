"""MCP server for anime_app (IMPROVEMENTS.md §6 #18) -- thin wrapper only.

Stdio MCP server (official ``mcp`` SDK, FastMCP) over the stabilized REST
job API in ``server.py``. No business logic, no direct DB/producer access:
every tool is one plain HTTP call to the running app (plan §6 rule).

Backend: ``ANIME_APP_URL`` env (default ``http://127.0.0.1:8010``).
Kits: ``anime_download_kit`` writes to ``ANIME_APP_KIT_DIR`` env, else cwd.

Run standalone (never imported by ``server.py``), from this folder::

    python -m mcp_server
    # or: python C:\\path\\to\\anime_app\\mcp_server.py

Client config (Claude Desktop ``claude_desktop_config.json`` / generic
``mcpServers`` clients)::

    {
      "mcpServers": {
        "anime-app": {
          "command": "python",
          "args": ["-m", "mcp_server"],
          "cwd": "C:\\\\path\\\\to\\\\anime_app",
          "env": {
            "ANIME_APP_URL": "http://127.0.0.1:8010",
            "ANIME_APP_KIT_DIR": "C:\\\\path\\\\to\\\\kits"
          }
        }
      }
    }

OpenCode equivalent: under ``"mcp"`` use the same name with
``{"type": "local", "command": ["python", "-m", "mcp_server"],
"environment": {...same env...}, "enabled": true}`` (run from anime_app/,
or pass the full path to mcp_server.py as the last command element).

Requires: ``pip install mcp`` (and httpx, already an app dependency).
"""
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    try:  # mcp >= 2 renamed FastMCP -> MCPServer; same decorator/run API
        from mcp.server.mcpserver import MCPServer as FastMCP
    except ImportError as e:
        raise ImportError(
            "anime_app MCP server requires the official 'mcp' SDK "
            "(pip install mcp); it runs standalone via `python -m mcp_server` "
            f"and is never imported by server.py. Original error: {e}"
        ) from e


def _base_url() -> str:
    # `or` not just the default: an explicitly empty env var would
    # otherwise produce a relative base_url and opaque httpx failures.
    return (os.environ.get("ANIME_APP_URL")
            or "http://127.0.0.1:8010").rstrip("/")


def _default_client_factory() -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=_base_url(),
                             timeout=httpx.Timeout(600, connect=10))


@asynccontextmanager
async def _client(client: httpx.AsyncClient | None):
    # Caller-owned clients (tests) are used as-is; otherwise make+close one.
    if client is not None:
        yield client
    else:
        async with _default_client_factory() as c:
            yield c


def _detail(resp: httpx.Response) -> str:
    try:
        data = resp.json()
    except ValueError:
        return resp.text[:500] or f"HTTP {resp.status_code}"
    if isinstance(data, dict) and "detail" in data:
        d = data["detail"]
        return d if isinstance(d, str) else str(d)
    return str(data)[:500]


def _error(resp: httpx.Response) -> dict:
    return {"status": resp.status_code, "detail": _detail(resp)}


def _unreachable(client: httpx.AsyncClient, e: Exception) -> RuntimeError:
    base = str(client.base_url).rstrip("/") or _base_url()
    return RuntimeError(f"anime_app backend unreachable at {base}: {e}")


async def _request_json(client: httpx.AsyncClient, method: str, path: str,
                          body: dict | None = None):
    try:
        resp = (await client.request(method, path, json=body)
                if body is not None else await client.request(method, path))
    except httpx.HTTPError as e:
        raise _unreachable(client, e) from e
    if not resp.is_success:
        return _error(resp)
    try:
        return resp.json()
    except ValueError:
        return {"status": resp.status_code,
                "detail": f"non-JSON response from backend: {resp.text[:200]!r}"}


def _job_body(novel, chapter, end_chapter=None, quality=None,
              platform="youtube", overrides=None):
    body = {"novel": novel, "chapter": chapter, "platform": platform}
    if end_chapter is not None:
        body["end_chapter"] = end_chapter
    if quality is not None:
        body["quality"] = quality
    if overrides is not None:
        body["overrides"] = overrides
    return body


def _kit_filename(resp: httpx.Response, job_id) -> str:
    m = re.search(r'filename="([^"]+)"|filename=([^;]+)',
                  resp.headers.get("content-disposition", ""))
    raw = ((m.group(1) or m.group(2)).strip() if m else "")
    name = Path(raw).name if raw else ""  # basename only: never escape kit dir
    if not name:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(job_id)).strip("._") or "kit"
        name = f"{safe}_kit.zip"
    return name


# -- Tool implementations (async, client-injectable for tests) ---------------
# Each takes an optional httpx.AsyncClient; None -> default factory client.
# The MCP-registered wrappers in create_server() expose only the REST params.

async def anime_health(client: httpx.AsyncClient | None = None):
    """GET /api/health"""
    async with _client(client) as c:
        return await _request_json(c, "GET", "/api/health")


async def anime_list_novels(client: httpx.AsyncClient | None = None):
    """GET /api/novels"""
    async with _client(client) as c:
        return await _request_json(c, "GET", "/api/novels")


async def anime_start_job(novel: str, chapter: int,
                          end_chapter: int | None = None,
                          quality: str | None = None,
                          platform: str = "youtube",
                          overrides: dict[str, Any] | None = None,
                          client: httpx.AsyncClient | None = None):
    """POST /api/jobs (overrides: dict|null pass-through as nested key)"""
    body = _job_body(novel, chapter, end_chapter, quality, platform, overrides)
    async with _client(client) as c:
        return await _request_json(c, "POST", "/api/jobs", body)


async def anime_continue_job(novel: str, chapter: int,
                             quality: str | None = None,
                             platform: str = "youtube",
                             client: httpx.AsyncClient | None = None):
    """POST /api/jobs/continue"""
    body = _job_body(novel, chapter, quality=quality, platform=platform)
    async with _client(client) as c:
        return await _request_json(c, "POST", "/api/jobs/continue", body)


async def anime_job_status(job_id: str, client: httpx.AsyncClient | None = None):
    """GET /api/jobs/{job_id}"""
    async with _client(client) as c:
        return await _request_json(c, "GET", f"/api/jobs/{quote(str(job_id), safe='')}")


async def anime_list_jobs(client: httpx.AsyncClient | None = None):
    """GET /api/jobs (REST has no limit param; returned as-is)"""
    async with _client(client) as c:
        return await _request_json(c, "GET", "/api/jobs")


async def anime_cancel_job(job_id: str, client: httpx.AsyncClient | None = None):
    """POST /api/jobs/{job_id}/cancel"""
    async with _client(client) as c:
        return await _request_json(
            c, "POST", f"/api/jobs/{quote(str(job_id), safe='')}/cancel")


async def anime_cancel_all(client: httpx.AsyncClient | None = None):
    """POST /api/jobs/cancel-all"""
    async with _client(client) as c:
        return await _request_json(c, "POST", "/api/jobs/cancel-all")


async def anime_download_kit(job_id: str,
                             client: httpx.AsyncClient | None = None,
                             kit_dir: str | Path | None = None):
    """GET /api/jobs/{job_id}/kit, saved under ANIME_APP_KIT_DIR or cwd."""
    async with _client(client) as c:
        try:
            resp = await c.get(f"/api/jobs/{quote(str(job_id), safe='')}/kit")
        except httpx.HTTPError as e:
            raise _unreachable(c, e) from e
        if not resp.is_success:
            return _error(resp)
        dest_dir = Path(kit_dir) if kit_dir else Path(
            os.environ.get("ANIME_APP_KIT_DIR") or Path.cwd())
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / _kit_filename(resp, job_id)
        _tmp = dest.with_name(dest.name + ".tmp")
        _tmp.write_bytes(resp.content)
        _tmp.replace(dest)  # never truncate a good kit mid-write
        return {"path": str(dest), "size": len(resp.content)}


async def anime_storyboard(novel: str, chapter: int,
                             client: httpx.AsyncClient | None = None):
    """GET /api/novels/{novel}/chapters/{chapter}/scenes"""
    path = (f"/api/novels/{quote(str(novel), safe='')}"
            f"/chapters/{chapter}/scenes")
    async with _client(client) as c:
        return await _request_json(c, "GET", path)


async def anime_setup_status(client: httpx.AsyncClient | None = None):
    """GET /api/setup/status"""
    async with _client(client) as c:
        return await _request_json(c, "GET", "/api/setup/status")


# -- MCP server ----------------------------------------------------------------

def create_server(httpx_client_factory=None):
    """Build the FastMCP server. ``httpx_client_factory`` is a zero-arg
    callable returning a fresh httpx.AsyncClient (tests inject one built
    with httpx.MockTransport); default is ANIME_APP_URL-based."""
    factory = httpx_client_factory or _default_client_factory
    server = FastMCP("anime-app")

    @server.tool(name="anime_health")
    async def anime_health_tool() -> dict:
        """Backend service health (llama/ComfyUI/TTS/ffmpeg/dashboard)."""
        async with factory() as client:
            return await anime_health(client)

    @server.tool(name="anime_list_novels")
    async def anime_list_novels_tool() -> list:
        """List novels in the registry, with their chapter numbers."""
        async with factory() as client:
            return await anime_list_novels(client)

    @server.tool(name="anime_start_job")
    async def anime_start_job_tool(
            novel: str, chapter: int, end_chapter: int | None = None,
            quality: str | None = None, platform: str = "youtube",
            overrides: dict[str, Any] | None = None) -> dict:
        """Start a render job (POST /api/jobs). Batch via end_chapter.
        overrides (dict|null) is passed through untouched."""
        async with factory() as client:
            return await anime_start_job(novel, chapter, end_chapter,
                                          quality, platform, overrides, client)

    @server.tool(name="anime_continue_job")
    async def anime_continue_job_tool(
            novel: str, chapter: int, quality: str | None = None,
            platform: str = "youtube") -> dict:
        """Resume an interrupted episode (POST /api/jobs/continue)."""
        async with factory() as client:
            return await anime_continue_job(novel, chapter, quality,
                                             platform, client)

    @server.tool(name="anime_job_status")
    async def anime_job_status_tool(job_id: str) -> dict:
        """Poll one job: status/stage/progress/error/output."""
        async with factory() as client:
            return await anime_job_status(job_id, client)

    @server.tool(name="anime_list_jobs")
    async def anime_list_jobs_tool() -> list:
        """List jobs, newest first (GET /api/jobs, returned as-is)."""
        async with factory() as client:
            return await anime_list_jobs(client)

    @server.tool(name="anime_cancel_job")
    async def anime_cancel_job_tool(job_id: str) -> dict:
        """Cancel one job (POST /api/jobs/{job_id}/cancel)."""
        async with factory() as client:
            return await anime_cancel_job(job_id, client)

    @server.tool(name="anime_cancel_all")
    async def anime_cancel_all_tool() -> dict:
        """Cancel all queued/running jobs (POST /api/jobs/cancel-all)."""
        async with factory() as client:
            return await anime_cancel_all(client)

    @server.tool(name="anime_download_kit")
    async def anime_download_kit_tool(job_id: str) -> dict:
        """Download a job's publish-kit ZIP to ANIME_APP_KIT_DIR (or cwd).
        Returns {path, size}."""
        async with factory() as client:
            return await anime_download_kit(job_id, client)

    @server.tool(name="anime_storyboard")
    async def anime_storyboard_tool(novel: str, chapter: int) -> dict:
        """Storyboard scene status for a chapter (read-only)."""
        async with factory() as client:
            return await anime_storyboard(novel, chapter, client)

    @server.tool(name="anime_setup_status")
    async def anime_setup_status_tool() -> dict:
        """First-run setup detection status (GET /api/setup/status)."""
        async with factory() as client:
            return await anime_setup_status(client)

    return server


mcp = create_server()


def main() -> None:
    mcp.run()  # stdio transport (default)


if __name__ == "__main__":
    main()
