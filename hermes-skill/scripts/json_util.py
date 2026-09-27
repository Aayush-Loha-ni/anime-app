"""Trailing-comma tolerant JSON parsing for LLM responses.

Some models (notably Gemini-flash-lite via OpenAI-compatible endpoints,
and occasionally Ollama) emit a trailing comma before a closing `}`/`]`.
Standard json.loads rejects it; this strips only those commas locally
before retrying, avoiding a wasted LLM call.
"""
import json
import os
import re

_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


def strip_trailing_commas(text: str) -> str:
    """Remove trailing commas before a closing brace/bracket, outside strings.

    The naive regex version also matched a `,}` living INSIDE a JSON string
    literal and silently rewrote the string's value — a data-corruption
    path in a module whose whole job is safe parsing. This walks the text
    tracking string/escape state instead.
    """
    out = []
    in_str = False
    escaped = False
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            # look ahead past whitespace for a closer
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            if j < n and text[j] in "}]":
                i += 1  # drop the comma, keep the whitespace/closer
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def loads_json(text: str) -> object:
    """Parse JSON, tolerating trailing commas (invalid but common)."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        cleaned = strip_trailing_commas(text)
        if cleaned == text:
            raise
        return json.loads(cleaned)


def oai_chat(base_url, messages, timeout=120, max_tokens=300, temperature=0.1):
    """Chat completion against an OpenAI-compatible server (llama-server).
    Returns the assistant text; raises on HTTP/parse failure."""
    import urllib.request
    payload = {"messages": messages, "temperature": float(temperature),
               "max_tokens": int(max_tokens), "stream": False}
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    resp = urllib.request.urlopen(req, timeout=timeout)
    body = resp.read().decode()
    # ponytail: name the failure. An unguarded ["choices"][0] chain turned a
    # proxy HTML error page or a truncated body into a bare KeyError with no
    # hint about which URL produced it.
    try:
        data = json.loads(body)
        return data["choices"][0]["message"]["content"] or ""
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise RuntimeError(
            f"oai_chat: malformed reply from {base_url} ({e}); "
            f"first 200 chars: {body[:200]!r}") from e


def oai_image_part(b64_png: str) -> dict:
    return {"type": "image_url",
            "image_url": {"url": "data:image/png;base64," + b64_png}}


def pid_alive(pid) -> bool:
    """Cross-platform PID check. NOTE: os.kill(pid, 0) always raises
    WinError 87 on Windows (signal 0 doesn't exist there), so POSIX-only
    code reports every process dead. Use this everywhere instead."""
    try:
        pid = int(pid)
    except (ValueError, TypeError):
        return False
    if os.name == "nt":
        # ponytail: ctypes OpenProcess beats tasklist — no subprocess,
        # no 15s hang when tasklist is wedged (that hang made supervisor
        # report render dead mid-run and restart services into the GPU).
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
            k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
            k32.GetExitCodeProcess.restype = ctypes.c_int
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return False
            try:
                code = ctypes.c_ulong()
                return bool(k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259
            finally:
                k32.CloseHandle(h)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False
