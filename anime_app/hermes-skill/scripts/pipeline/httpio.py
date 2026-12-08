"""HTTP seam extracted from episode_producer (verbatim move).

Only the pure pieces live here: http_get (no producer state) and
ComfyUIError (the /prompt rejection carriers). http_post_json stays in
the producer because it logs through log() and raises ComfyUIError --
importing it back into ep's namespace keeps ep.http_get / ep.ComfyUIError
working for existing callers and test patch targets (patch.object(ep,
"http_get", ...) still intercepts every producer-internal caller).
New code should import from here directly.
"""
import http.client
import time
import urllib.error
import urllib.request

from json_util import loads_json


def http_get(url, timeout=30, headers=None):
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=headers or {})
            resp = urllib.request.urlopen(req, timeout=timeout)
            return loads_json(resp.read().decode("utf-8"))
        # http.client.IncompleteRead is NOT an OSError, so a body truncated in
        # transit used to escape all three attempts -- most likely on the
        # multi-MB /object_info GET. CPython closes resp at return, so only
        # the retry tuple was worth changing here.
        except (ConnectionResetError, urllib.error.URLError, TimeoutError,
                OSError, http.client.HTTPException) as e:
            last = e
            if attempt < 2:
                time.sleep(5)
    raise last


class ComfyUIError(Exception):
    """ComfyUI /prompt rejection with server-side validation details."""
    def __init__(self, code, body):
        self.code = code
        self.body = body
        super().__init__(f"ComfyUI HTTP {code}: {body[:800]}")
