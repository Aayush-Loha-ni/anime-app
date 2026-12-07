#!/usr/bin/env python3
"""Studio dashboard (v3) — tabbed front end for the render pipeline.

Pure HTTP client of the pipeline_server REST API: no server imports, so this
module imports anywhere with zero side effects. Mounted by pipeline_server
via mount_v3(app) -> ui.run_with(app, mount_path='/v3').
"""
import inspect
import re

import httpx

BASE = "http://127.0.0.1:8000"

_PHASE_PLAIN = {
    "starting": "Starting", "script": "Writing the script",
    "characters": "Drawing characters", "voice": "Recording voices",
    "images": "Making pictures", "clips": "Animating scenes",
    "cooling": "Cooling down", "talking": "Talking heads",
    "assembly": "Putting it together", "done": "Finished",
    "error": "Stopped with a problem", "stopped": "Stopped",
    "idle": "Nothing rendering yet",
}

_STEPPER_PHASES = ["starting", "script", "characters", "voice", "images",
                   "clips", "cooling", "talking", "assembly"]

_SVC_PLAIN = {"llm": "Story writer", "comfyui": "Picture maker", "tts": "Voice maker"}

_APPR_LABEL = {"rights": "Story & voice rights", "director": "Director plan"}

_NO_REASON = "the server did not say why — check Problems & what to do next"

# Dashboard-side display labels only; stored/posted values stay the raw keys.
# animation_style labels mirror ANIMATION_STYLES in episode_producer.py.
_SETTING_SELECT_LABELS = {
    "animation_style": {
        "cinematic": "Cinematic anime", "retro-cel": "Retro 90s cel",
        "painterly": "Painterly light", "gothic": "Dark gothic",
        "noir": "Ink noir", "soft": "Soft watercolor",
    },
    "platform": {
        "youtube": "YouTube (wide)", "landscape": "Wide screen (16:9)",
        "tiktok": "TikTok (tall)", "reels": "Reels (tall)",
        "shorts": "Shorts (tall)", "vertical": "Tall phone video",
    },
    "lipsync_engine": {
        "echo": "Animate a still picture so it talks",
        "latentsync": "Adjust the lips in an existing clip",
        "s2v": "Speech-to-video fallback",
    },
    "quality": {"fast": "Fast draft", "final": "Final (best quality)"},
}


def _phase_plain(name):
    if name in _PHASE_PLAIN:
        return _PHASE_PLAIN[name]
    return str(name).replace("_", " ").title() if name else "Nothing rendering yet"


def _reason_text(res):
    """User-facing failure reason; never a dict repr."""
    if isinstance(res, dict):
        if res.get("_error"):
            return str(res["_error"])
        if res.get("reason"):
            return str(res["reason"])
        blockers = res.get("blockers") or []
        if blockers:
            return "; ".join(str(b) for b in blockers)
    elif res:
        return str(res)
    return _NO_REASON


def _plain_approval_detail(text):
    """Dashboard-side plain wording for a server approval detail/blocker."""
    s = re.sub(r"^BLOCKER:\s*", "", str(text or ""))
    s = s.replace("approved: False", "not yet confirmed")
    s = s.replace("approved: True", "confirmed")
    s = re.sub(r"ch(\d+)_director\.json not found",
               lambda m: f"director plan for chapter {int(m.group(1))} not found yet", s)
    return s



def _http_error(status, data):
    if isinstance(data, dict):
        detail = data.get("detail") or data.get("reason") or data.get("error") or data
    else:
        detail = data
    if isinstance(detail, dict):
        detail = "The server sent an answer the dashboard could not read."
    return f"{detail} ({status})"[:200]


async def _api_get(client, base, path, params=None, timeout=15):
    try:
        r = await client.get(base + path, params=params, timeout=timeout)
        data = r.json()
        if r.status_code >= 400:
            return {"_error": _http_error(r.status_code, data)}
        return data if isinstance(data, dict) else {"_error": "The server sent an answer the dashboard could not read."}
    except Exception as e:
        return {"_error": str(e)}


async def _api_post(client, base, path, payload=None, timeout=60):
    try:
        r = await client.post(base + path, json=payload or {}, timeout=timeout)
        data = r.json()
        if r.status_code >= 400:
            return {"_error": _http_error(r.status_code, data)}
        return data if isinstance(data, dict) else {"_error": "The server sent an answer the dashboard could not read."}
    except Exception as e:
        return {"_error": str(e)}


async def _load_settings(client, base=BASE):
    return await _api_get(client, base, "/api/settings")


async def _save_setting(client, base, key, value):
    return await _api_post(client, base, "/api/settings", {"key": key, "value": value})


def _log_key(line):
    """Dedupe key for a log line: strip a leading HH:MM:SS timestamp only."""
    return re.sub(r"^\d{2}:\d{2}:\d{2}\s+", "", line).strip()


def _is_problem_line(line):
    if not isinstance(line, str):
        return False
    u = line.upper()
    if re.search(r"\bPASS\b", u) or "GATE OK" in u:
        return False
    return any(m in u for m in ("ERROR", "FAILED", "[FAIL]", ": FAIL",
                                "[WARN]", "BLOCKER", "CRASH"))


def _problem_count(errors, crash, phase):
    """Distinct real problems for the Problems badge/button.

    Server `errors` is a broad log-line filter (WARN/ERROR/FAIL substrings,
    last 8) — it sweeps in PASS/gate-OK lines and repeats the same warning
    per scene. Count distinct problem messages only; a stale crash traceback
    counts as nothing in a terminal phase ("done"/"stopped"/"idle"/None —
    recovered run, clean user stop, or a fresh server with an old crash log),
    else as one.
    """
    seen = set()
    for line in errors if isinstance(errors, (list, tuple)) else []:
        # Word-boundary PASS: the bare substring also hid real warnings in
        # "bypass"/"passed"/"PASSWORD". PASS_WITH_WARNINGS still never counts
        # (it carries no problem marker). "[FAIL]" and ": FAIL" are real
        # producer log shapes; bare "FAIL" would also count meta lines swept
        # in by the server filter, e.g. "[RULES] ... sync gate (deletes on
        # fail), ...". Without a timestamp, dedupe on the whole line so
        # e.g. "[WARN] x" and "[ERROR] x" do not collide on "x".
        if _is_problem_line(line):
            seen.add(_log_key(line))
    has_crash = bool(crash.strip()) if isinstance(crash, str) else (
        any(isinstance(c, str) and c.strip() for c in crash)
        if isinstance(crash, (list, tuple)) else bool(crash))
    if has_crash and phase not in ("done", "stopped", "idle", None):
        return len(seen) + 1
    return len(seen)


def _settings_status_text(key, res):
    if isinstance(res, dict) and "_error" in res:
        extra = " (wait a minute and retry)" if "429" in str(res["_error"]) else ""
        return f"{key}: failed — {res['_error']}{extra}"
    if isinstance(res, dict):
        effective = res.get('effective')
        if isinstance(effective, dict):  # voice_speeds: never show a dict repr
            if key == "tts_replacements":
                shown = ", ".join(
                    f"{k} → {v}" for k, v in effective.items()) or "none set"
            else:
                shown = ", ".join(
                    f"{k} {v}×" if isinstance(v, (int, float)) and not isinstance(v, bool)
                    else f"{k}: {v}" for k, v in effective.items()) or "none set"
        else:
            shown = effective
        if res.get('clamped'):
            text = f"Saved. Adjusted to the nearest safe value: {shown}."
        else:
            text = f"Saved. New value: {shown}."
        if res.get('live_applied') is False:
            text += " It applies to the next episode you start — the one rendering now keeps its old settings."
        return text
    return f"{key}: failed — {_reason_text(res)}"


async def _save_settings_batch(client, base, values):
    return await _api_post(client, base, "/api/settings/batch", {"values": values})


async def _load_music_tracks(client, base=BASE):
    return await _api_get(client, base, "/api/music/tracks")


# Settings keys that only make sense to someone who already knows the
# pipeline; they render flat in the final "Expert settings" section.
EXPERT_KEYS = {
    "still_width", "still_height", "encode_crf", "burn_crf", "h3_steps",
    "image_cfg", "image_seed_base", "face_check_enabled",
    "face_check_max_reframes", "caption_safe_margin_v", "lufs_target",
}

# One-click bundles posted to /api/settings/batch. Values are the raw stored
# keys/values the server already accepts; labels are dashboard-only.
_SETTING_PRESETS = {
    "Fast draft": {"quality": "fast", "encode_crf": 23, "burn_crf": 21, "voice_speed": 1.1},
    "Balanced": {"quality": "fast", "encode_crf": 20, "burn_crf": 18, "voice_speed": 1.0},
    "Best quality": {"quality": "final", "encode_crf": 18, "burn_crf": 16, "voice_speed": 1.0},
}

_VOICE_SPEED_OPTIONS = {0.9: "Slower", 1.0: "Normal", 1.1: "A bit faster", 1.25: "Faster"}

_PLATFORM_SHAPE_OPTIONS = {
    "youtube": "Wide — YouTube & TV",
    "tiktok": "Tall — TikTok, Reels & Shorts",
}


def _preset_status_text(name, res):
    if isinstance(res, dict) and "_error" in res:
        extra = " (wait a minute and retry)" if "429" in str(res["_error"]) else ""
        return f"Preset not applied: {_reason_text(res)}{extra}"
    text = f"Preset applied: {name} — settings saved."
    if isinstance(res, dict) and res.get("clamped"):
        text += " Some values were adjusted to the nearest safe value."
    if isinstance(res, dict) and res.get("live_applied") is False:
        text += " It applies to the next episode you start — the one rendering now keeps its old settings."
    return text


def _ready_mini_text(ready, chapter, title=None):
    verdict = ("Ready ✔ — press “Render this episode”" if ready
               else "Not ready yet — fix the ✘ items below")
    ctx = f"Chapter {chapter}"
    if title:
        ctx += f' of "{title}"'
    return f"Readiness: {verdict} — {ctx}"


def _scene_num_from(value, default=1):
    try:
        n = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return n if n >= 1 else default


def _platform_shape(value):
    tall = ("tiktok", "reels", "shorts", "vertical")
    return "tiktok" if str(value or "").lower() in tall else "youtube"


def _chapter_label(c):
    """Dropdown label for a /api/chapters entry: number + finished state."""
    n = c.get("chapter") if isinstance(c, dict) else c
    done = isinstance(c, dict) and bool(c.get("done"))
    return f"Chapter {n} — finished video" if done else f"Chapter {n}"


def _last_render_novel(novels):
    """(id, chapter) of the novel with the newest finished render, from
    /api/novels entries (last_render_at/last_chapter). (None, None) if none."""
    best_id = best_ch = None
    best_mtime = None
    for n in novels or []:
        if not isinstance(n, dict) or not n.get("id"):
            continue
        m = n.get("last_render_at")
        if not isinstance(m, (int, float)) or isinstance(m, bool):
            continue
        if best_mtime is None or m > best_mtime:
            best_mtime = m
            best_id = n.get("id")
            ch = n.get("last_chapter")
            best_ch = ch if isinstance(ch, int) and not isinstance(ch, bool) else None
    return best_id, best_ch


def _overrides_from_controls(speed_value, style_value):
    ov = {}
    try:
        sp = float(speed_value or 0)
    except (TypeError, ValueError):
        sp = 0.0
    if sp:
        ov["voice_speed"] = sp
    if style_value:
        ov["animation_style"] = str(style_value)
    return ov


def _pronunciation_text(replacements):
    """Current pronunciations as plain sentences: 'Talia → TAH-lee-ah'."""
    items = []
    if isinstance(replacements, dict):
        items = [f"{k} → {v}" for k, v in replacements.items()
                 if str(k).strip()]
    return ("Pronunciations: " + ", ".join(items)) if items \
        else "Pronunciations: none set"


def _parse_chapter_list(text):
    """'9, 10-12, eleven, 9' -> [9, 10, 11, 12]: ints and a-b ranges,
    deduped, order kept, capped at 200 chapters total."""
    out, seen = [], set()

    def _add(n):
        if n >= 1 and n not in seen and len(out) < 200:
            seen.add(n)
            out.append(n)

    for tok in re.split(r"[\s,;]+", str(text or "")):
        if len(out) >= 200:
            break
        if "-" in tok and tok.count("-") == 1:
            a_s, b_s = tok.split("-", 1)
            try:
                a, b = int(a_s), int(b_s)
            except (TypeError, ValueError):
                continue
            if 1 <= a <= b:
                for n in range(a, min(b, a + 199) + 1):
                    _add(n)
            continue
        try:
            n = int(tok)
        except (TypeError, ValueError):
            continue
        _add(n)
    return out


def _queue_text(queue):
    def _ch(n):
        return n[1] if isinstance(n, (list, tuple)) and len(n) > 1 else n
    items = [str(_ch(n)) for n in queue or []]
    return ("Render queue: " + ", ".join(items)) if items \
        else "Render queue: empty"


def _queue_take(queue, available):
    """One queue step -> (chapter_to_render|None, skipped|None, remaining).

    `available` is the chapter numbers currently in the Chapter list. A
    queued number that isn't there is dropped (skipped), never rendered
    blind; the caller pops by adopting `remaining`."""
    if not queue:
        return None, None, []
    _raw, rest = queue[0], list(queue[1:])
    first = _raw[1] if isinstance(_raw, (list, tuple)) and len(_raw) > 1 else _raw
    if first in (available or []):
        return first, None, rest
    return None, first, rest


def _chapter_import_payload(text, filename=None):
    payload = {"text": text or ""}
    if filename:
        payload["filename"] = filename
    return payload


def _start_payload(chapter, novel, overrides=None):
    payload = {"chapter": chapter, "novel": novel}
    if overrides:
        payload["overrides"] = overrides
    return payload


def _steps_text(phases):
    return " → ".join(
        f"{'✔' if p.get('state') == 'done' else '▶' if p.get('state') == 'active' else '·'} {_phase_plain(p.get('name', '?'))}"
        for p in phases or [] if isinstance(p, dict))




#Creator violet→pink theme on plum-black (aligned with anime_app): bg #0C0913,
# surface #171224, raised #1E1832, inset #0A0714, sidebar #120E1E, primary
# #7C3AED, hi #A78BFA, pink accent #EC4899, text #F4F1FA/#C9C2DC/#9A92B3.
_DASH_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,100..900&family=JetBrains+Mono:wght@400;600&display=swap');
body{background:#0C0913;font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#F4F1FA;font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
.nicegui-content{max-width:1280px;margin-inline:auto;width:100%;padding:24px;background:#0C0913;font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.q-layout,.q-page-container,.q-page{background:#0C0913}
.q-btn{text-transform:none;letter-spacing:0;font-weight:550;border-radius:8px}
.q-card{background:#171224;border:1px solid rgba(255,255,255,.08);border-radius:12px;box-shadow:none}
.q-dialog .q-card{border-radius:16px;background:#1E1832;box-shadow:0 24px 48px rgba(0,0,0,.45)}
.q-field--outlined .q-field__control{background:#0A0714;border-radius:8px}
.q-field--outlined .q-field__control:before{border-color:rgba(255,255,255,.14)}
.q-field--outlined .q-field__control:hover:before{border-color:rgba(255,255,255,.28)}
.q-field--outlined.q-field--highlighted .q-field__control:after{border-color:#A78BFA}
.q-field--outlined .q-field__label{color:#9A92B3}
.q-tabs .q-tab{text-transform:none;font-weight:500;color:#C9C2DC}
.q-tabs .q-tab--active{color:#C4B5FD}
.q-tab__indicator{background:linear-gradient(90deg,#7C3AED,#EC4899);height:2px}
.q-tabs{max-width:100%}
.q-tabs__content{overflow-x:auto}
.q-separator{background:rgba(255,255,255,.08)}
:focus-visible{outline:2px solid #A78BFA;outline-offset:2px}
.q-btn:focus-visible,.q-tab:focus-visible{box-shadow:inset 0 0 0 2px #A78BFA}
.q-table th{color:#9A92B3;font-size:12px;font-weight:500;text-transform:none}
.q-table tbody td{font-size:13px;color:#C9C2DC}
.q-linear-progress{height:6px}
.q-linear-progress__track{background:rgba(255,255,255,.08);opacity:1}
.q-expansion-item .q-item{font-weight:500}
.tx1{color:#F4F1FA}
.tx2{color:#C9C2DC}
.tx3{color:#9A92B3}
.font-semibold{letter-spacing:-.01em}
.hint{font-size:13px;color:#94A3C0}
.q-field__native::placeholder{color:#8E95A1;opacity:1}
.q-btn.btn-ghost{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.10)}
.q-btn.btn-ghost .q-btn__content{color:#F2F4F8}
.q-btn.btn-ghost:hover{background:rgba(255,255,255,.10)}
.nicegui-markdown ul{padding-inline-start:1.25rem}
.q-stepper{background:transparent;box-shadow:none;color:#A3A8B3}
.q-btn.btn-danger{background:transparent}
.q-btn.btn-danger .q-btn__content{color:#FCA5A5}
.q-btn.btn-danger:hover{background:rgba(248,113,113,.12)}
.log-well{background:#0E0F11;border:1px solid rgba(255,255,255,.07);border-radius:8px;padding:12px;color:#A3A8B3;font-family:"JetBrains Mono",ui-monospace,Consolas,monospace;font-size:12.5px}
.ok-tx{color:#6EE7B7}
.err-tx{color:#FCA5A5}
.q-btn.preset-best{background:rgba(245,158,11,.10);border:1px solid rgba(245,158,11,.40)}
.q-btn.preset-best .q-btn__content{color:#FBBF24}
.q-btn.btn-ghost.preset-best:hover{background:rgba(245,158,11,.18)}
body.body--light{background:#F7F7F8;color:#17181C}
body.body--light .nicegui-content{background:#F7F7F8}
body.body--light .q-layout,body.body--light .q-page-container,body.body--light .q-page{background:#F7F7F8}
body.body--light .q-card{background:#FFFFFF;border-color:#E4E4E7}
body.body--light .q-dialog .q-card{background:#FFFFFF;box-shadow:0 24px 48px rgba(0,0,0,.18)}
body.body--light .q-field--outlined .q-field__control{background:#F9FAFB}
body.body--light .q-field--outlined .q-field__control:before{border-color:#D4D4D8}
body.body--light .q-field--outlined .q-field__control:hover:before{border-color:#A1A1AA}
body.body--light .q-field--outlined.q-field--highlighted .q-field__control:after{border-color:#7C3AED}
body.body--light .q-field--outlined .q-field__label{color:#52525B}
body.body--light .q-tabs .q-tab{color:#52525B}
body.body--light .q-tabs .q-tab--active{color:#7C3AED}
body.body--light .q-tab__indicator{background:linear-gradient(90deg,#7C3AED,#EC4899)}
body.body--light .q-separator{background:rgba(0,0,0,.08)}
body.body--light :focus-visible{outline-color:#7C3AED}
body.body--light .q-btn:focus-visible,body.body--light .q-tab:focus-visible{box-shadow:inset 0 0 0 2px #7C3AED}
body.body--light .q-table th{color:#71717A}
body.body--light .q-table tbody td{color:#3F3F46}
body.body--light .q-linear-progress__track{background:rgba(0,0,0,.08)}
body.body--light .q-stepper{color:#71717A}
body.body--light .tx1{color:#17181C}
body.body--light .tx2{color:#52525B}
body.body--light .tx3{color:#71717A}
body.body--light .hint{color:#52525B}
body.body--light .q-btn.btn-ghost{background:rgba(0,0,0,.04);border-color:#E4E4E7}
body.body--light .q-btn.btn-ghost .q-btn__content{color:#17181C}
body.body--light .q-btn.btn-ghost:hover{background:rgba(0,0,0,.07)}
body.body--light .q-btn.btn-danger .q-btn__content{color:#DC2626}
body.body--light .q-btn.btn-danger:hover{background:rgba(220,38,38,.08)}
body.body--light .log-well{background:#F4F4F5;border-color:#E4E4E7;color:#3F3F46}
body.body--light .ok-tx{color:#047857}
body.body--light .err-tx{color:#DC2626}
body.body--light .q-btn.preset-best{background:rgba(245,158,11,.12);border-color:rgba(217,119,6,.45)}
body.body--light .q-btn.preset-best .q-btn__content{color:#B45309}
body.body--light .q-btn.btn-ghost.preset-best:hover{background:rgba(245,158,11,.20)}
body.body--light .q-field__native::placeholder{color:#71717A;opacity:1}
body.body--light .bg-white\\/10{background-color:rgba(0,0,0,.07)}
.settings-nav .q-btn__content{color:#A3A8B3}
.settings-nav .bg-white\\/10 .q-btn__content{color:#F2F4F8}
body.body--light .settings-nav .q-btn__content{color:#52525B}
body.body--light .settings-nav .bg-white\\/10 .q-btn__content{color:#17181C;font-weight:600}
.q-tabs .q-tab{position:relative}
.q-tabs .q-tab .q-badge{position:absolute;top:4px;right:6px}
.q-btn.disabled{opacity:.38!important}
@layer quasar{.q-btn.disabled{opacity:.38!important}.q-btn.btn-danger.disabled{opacity:1!important}}
.q-btn.btn-danger.disabled .q-btn__content{color:#8E95A1}
body.body--light .q-btn.btn-danger.disabled .q-btn__content{color:#71717A}
.q-tab-panel{padding:0}
.q-tabs .q-tab__content{flex-direction:row;align-items:center;gap:6px}
.q-tabs .q-tab{min-height:40px}
.q-stepper .q-stepper__title{font-size:12px;color:#A3A8B3}
.q-stepper .q-stepper__tab--active .q-stepper__title{color:#F2F4F8}
body.body--light .q-stepper .q-stepper__title{color:#52525B}
body.body--light .q-stepper .q-stepper__tab--active .q-stepper__title{color:#17181C}
@media (max-width:900px){.settings-nav-col{flex-direction:row;flex-wrap:wrap;width:100%!important}.settings-nav-col .q-btn{width:auto}}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
.dash-side{position:fixed;left:0;top:0;width:240px;height:100vh;overflow-y:auto;padding:16px 12px;background:#120E1E;border-right:1px solid rgba(255,255,255,.08);z-index:6}
.nicegui-content{margin-left:256px!important}
.dash-side .q-tabs .q-tab{justify-content:flex-start;color:#C9C2DC;min-height:44px;border-radius:8px;margin:2px 0}
.dash-side .q-tabs .q-tab--active{color:#EEF1F9;background:rgba(124,58,237,.20)}
.dash-side .q-tab__indicator{background:linear-gradient(180deg,#8B5CF6,#EC4899);width:3px;height:auto;left:0!important}
@media (max-width:640px){.dash-side{position:static;width:auto;height:auto}.nicegui-content{margin-left:auto!important}.dash-side .q-tabs__content{flex-direction:row!important;overflow-x:auto}}
body.body--light .dash-side{background:#FFFFFF;border-right-color:#E4E4E7}
body.body--light .dash-side .q-tabs .q-tab{color:#52525B}
body.body--light .dash-side .q-tabs .q-tab--active{color:#17181C;background:rgba(124,58,237,.12)}
"""


def mount_v3(app, base=BASE, mount_path="/v3"):
    """Tabbed dashboard: Episode / Progress / Readiness / Scenes / Watch / Problems / Settings."""
    from nicegui import ui  # lazy: server stays importable without nicegui
    from starlette.requests import Request

    @ui.page("/")
    def index(request: Request):
        els = {}
        state = {"reloading": False, "wb_scenes": [], "wb_styles": [],
                 "wb_style_labels": {}, "prev_phase": None, "settings_section": None,
                 "render_cost": None, "tokens_enabled": False, "starting": False,
                 "queue": []}  # guard: chapter set_options/set_value refires on_change
        ui.add_css(_DASH_CSS)
        ui.colors(primary="#7C3AED", secondary="#241B38", accent="#EC4899",
                  info="#F472B6", positive="#10B981", warning="#E6B23C",
                  negative="#F43F5E", dark="#171224", dark_page="#0C0913")
        # Theme persisted in a cookie (DarkMode itself has no storage);
        # no cookie -> dark, matching the previous default.
        dm = ui.dark_mode(value=request.cookies.get("studio_theme") != "light")

        def _toggle_theme():
            dm.toggle()
            theme = "dark" if dm.value else "light"
            ui.run_javascript(f"document.cookie = 'studio_theme={theme}; path=/; max-age=31536000; SameSite=Lax'")

        def _novel_id():
            if els["novel"].value:
                return els["novel"].value
            opts = els["novel"].options or {} if "novel" in els else {}
            return next(iter(opts)) if isinstance(opts, dict) and opts else "sinners_world"

        def _scene_num():
            return _scene_num_from(els["scene"].value if "scene" in els else None)

        def _video_url(name):
            """Absolute URL for the media file. The bare path is rewritten by the
            NiceGUI mount (/v3) and 404s; the full URL resolves as-is."""
            nid = _novel_id()
            if nid == "sinners_world":
                return f"{base}/videos/{name}"
            return f"{base}/novels/{nid}/videos/{name}"
        with ui.row().classes("items-center gap-4"):
            ui.space()
            els["b_tasks"] = ui.button("Progress", on_click=lambda: _switch_tab(tab_progress)).props("flat").classes("btn-ghost rounded-lg")
            els["b_problems"] = ui.button("Problems", on_click=lambda: _switch_tab(tab_problems)).props("flat").classes("btn-ghost rounded-lg")
            with ui.button(icon="contrast", on_click=_toggle_theme).props("flat dense round").classes("btn-ghost") as b_theme:
                ui.tooltip("Light / dark mode")
        els["msg"] = ui.label("Pick a novel and chapter, then press Render this episode.").classes("text-sm tx1 hidden")
        with ui.row().classes("gap-6 items-center flex-wrap"):
            els["crumb"] = ui.label("").classes("text-sm tx2")
            els["svc"] = {k: ui.label(f"{_SVC_PLAIN[k]} …").classes("text-sm tx2") for k in ("llm", "comfyui", "tts")}
            els["gpu"] = ui.label("Graphics card …").classes("text-sm tx2")
            els["tokens"] = ui.label("Credits …").classes("text-sm tx2")
        ui.separator().classes("w-full")

        with ui.dialog() as new_dlg, ui.card().classes("w-full p-6"):
            ui.label("New novel").classes("text-base font-semibold tx1")
            els["new_title"] = ui.input("Title", placeholder="My Novel").props("outlined").classes("w-full")
            with ui.row().classes("gap-2"):
                ui.button("Cancel", on_click=new_dlg.close).props("flat").classes("btn-ghost rounded-lg")
                ui.button("Create", on_click=lambda: _new_novel_create()).props("color=primary unelevated").classes("rounded-lg")

        with ui.dialog() as import_dlg, ui.card().classes("w-full p-6"):
            ui.label("Add chapter text").classes("text-base font-semibold tx1")
            els["import_text"] = ui.textarea("Paste chapter text", placeholder="Paste the whole chapter here…").props("outlined").classes("w-full")
            ui.upload(label="Or choose a .txt or .md file", auto_upload=True,
                      max_file_size=2_000_000,
                      on_upload=lambda e: _on_import_upload(e),
                      on_rejected=lambda e: _on_import_rejected(e)).props("accept=.txt,.md").classes("w-full")
            with ui.row().classes("gap-2"):
                ui.button("Cancel", on_click=import_dlg.close).props("flat").classes("btn-ghost rounded-lg")
                ui.button("Add chapter", on_click=lambda: _submit_import_text()).props("color=primary unelevated").classes("rounded-lg")

        with ui.dialog() as dlg, ui.card().classes("w-full p-6"):
            ui.label("Stop the current render?").classes("text-base font-semibold tx1")
            with ui.row().classes("gap-2"):
                ui.button("Keep going", on_click=dlg.close).props("flat").classes("btn-ghost rounded-lg")
                ui.button("Yes, stop", on_click=lambda: _do_stop()).props("color=negative unelevated").classes("rounded-lg")

        with ui.dialog() as start_dlg, ui.card().classes("w-full p-6"):
            els["start_summary"] = ui.label("").classes("text-base font-semibold tx1").style("white-space:pre-line")
            with ui.row().classes("gap-2"):
                ui.button("Not yet", on_click=start_dlg.close).props("flat").classes("btn-ghost rounded-lg")
                ui.button("Yes, render it", on_click=lambda: _do_start()).props("color=primary unelevated").classes("rounded-lg")

        async def _on_tab_change(e):
            # Refresh settings from disk whenever the user opens the tab, so
            # edits made in config.json outside the dashboard show up here.
            # Defined before ui.tabs: NiceGUI fires the initial value-change
            # during construction, before later defs in this scope exist.
            try:
                _v = getattr(e, "value", "")
                _name = str(getattr(_v, "name", _v) or "")
                if _name.endswith("Settings") or _name == "Settings":
                    await _load_settings_ui()
            except Exception:
                pass

        with ui.element("div").classes("dash-side"):
            ui.label("Studio").classes("text-lg font-semibold tx1 pt-2 pb-1")
            ui.label("Anime pipeline").classes("text-xs tx2 pb-2")
            with ui.tabs(on_change=lambda e: _on_tab_change(e)).props('vertical dense') as tabs:
                tab_episode = ui.tab("Episode", icon="movie")
                tab_progress = ui.tab("Progress", icon="sync")
                tab_ready = ui.tab("Readiness", icon="check_circle")
                tab_scenes = ui.tab("Scenes", icon="photo_library")
                tab_watch = ui.tab("Watch", icon="play_circle")
                tab_problems = ui.tab("Problems", icon="warning")
                tab_settings = ui.tab("Settings", icon="settings")
                with tab_progress:
                    els["tab_badge_progress"] = ui.badge("", color="warning").props("round")
                    els["tab_badge_progress"].set_visibility(False)
                with tab_ready:
                    els["tab_badge_ready"] = ui.badge("!", color="negative")
                    els["tab_badge_ready"].set_visibility(False)
                with tab_problems:
                    els["tab_badge_problems"] = ui.badge("", color="negative").props("round")
                    els["tab_badge_problems"].set_visibility(False)
        _initial_tab = {"Episode": tab_episode, "Progress": tab_progress,
                        "Readiness": tab_ready, "Scenes": tab_scenes,
                        "Watch": tab_watch, "Problems": tab_problems,
                        "Settings": tab_settings}.get(
            request.query_params.get("tab", ""), tab_episode)
        with ui.tab_panels(tabs, value=_initial_tab).classes("w-full pt-4"):
            with ui.tab_panel(tab_episode):
                with ui.card().classes("w-full p-5"):
                    ui.label("Make an episode").classes("text-base font-semibold tx1")
                    with ui.row().classes("items-center gap-2"):
                        els["novel"] = ui.select({}, value=None, label="Novel",
                                                 on_change=lambda: _on_novel_change()).props("outlined").classes("w-56")
                        els["chapter"] = ui.select({}, value=None, label="Chapter",
                                                   on_change=lambda: _reload()).props("outlined").classes("w-40")
                        els["b_start"] = ui.button("Render this episode", on_click=lambda: _act("start")).props("color=primary unelevated").classes("rounded-lg")
                        els["b_cont"] = ui.button("Resume last episode", on_click=lambda: _act("continue")).props("flat").classes("btn-ghost rounded-lg")
                        els["b_stop"] = ui.button("Stop", on_click=lambda: _ask_stop()).props("flat").classes("btn-danger rounded-lg")
                    with ui.row().classes("items-center gap-2"):
                        ui.button("Start the maker tools (writer, pictures, voice)", on_click=lambda: _act("services")).props("flat").classes("btn-ghost rounded-lg")
                        ui.button("Check readiness", on_click=lambda: _act("preflight")).props("flat").classes("btn-ghost rounded-lg")
                        ui.button("New novel", on_click=lambda: new_dlg.open()).props("flat").classes("btn-ghost rounded-lg")
                        ui.button("Add chapter text", on_click=lambda: import_dlg.open()).props("flat").classes("btn-ghost rounded-lg")
                        ui.label("Each novel is its own folder (chapters, videos, cast).").classes("text-xs tx3")
                    with ui.row().classes("items-center gap-2"):
                        els["ov_speed"] = ui.number(label="Episode voice speed (0 = use Settings)", value=0,
                                                    min=0, max=2.0, step=0.05).props("outlined").classes("w-64")
                        els["ov_style"] = ui.select({"": "Use my Settings style"}, value="",
                                                    label="Episode style").props("outlined").classes("w-56")
                    ui.label("A character's own speed (Settings tab) wins over this episode speed, "
                             "which wins over the global speed. A scene's own style (Scenes tab) wins over "
                             "this episode style, which wins over Settings.").classes("text-sm tx2")
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        els["queue_text"] = ui.input("Chapters to render in order (e.g. 9,10,11)").props("outlined").classes("w-80")
                        ui.button("Add to render queue", on_click=lambda: _queue_add()).props("flat").classes("btn-ghost rounded-lg")
                    els["queue_label"] = ui.label(_queue_text([])).classes("text-sm tx2")
                    ui.label("Queued chapters render one after another in this browser tab only — closing the tab clears the queue, and Stop clears it too.").classes("text-xs tx3")
                    # Display-only mirror of the Readiness verdict; updated in
                    # _show_preflight only — NEVER from the 5s refresh timer
                    # (preflight can take up to 180s).
                    els["ready_mini"] = ui.label(
                        "Readiness: not checked yet for this chapter.").classes("text-sm tx2")

            with ui.tab_panel(tab_progress):
                with ui.card().classes("w-full p-5"):
                    ui.label("Progress").classes("text-base font-semibold tx1")
                    els["phase"] = ui.label("Nothing rendering yet").classes("text-base font-semibold tx1")
                    els["bar"] = ui.linear_progress(value=0, size="6px", color="primary", show_value=False).props("rounded").classes("w-full")
                    els["detail"] = ui.label("").classes("text-sm tx2")
                    els["steps"] = ui.label("").classes("text-sm tx3 hidden")
                    _step_titles = {"starting": "Start", "script": "Script",
                                    "characters": "Characters", "voice": "Voice",
                                    "images": "Pictures", "clips": "Clips",
                                    "cooling": "Cooling", "talking": "Talking heads",
                                    "assembly": "Assemble"}
                    with ui.stepper(value="starting").props("horizontal").classes("w-full") as _stepper:
                        for _ph in _STEPPER_PHASES:
                            ui.step(_ph, title=_step_titles[_ph])
                    els["stepper"] = _stepper
                    els["b_stop_p"] = ui.button("Stop", on_click=lambda: _ask_stop()).props("flat").classes("btn-danger rounded-lg")
                    with ui.expansion("Details").classes("w-full") as _log_exp:
                        els["log"] = ui.markdown("").classes("log-well w-full")
                    els["log_exp"] = _log_exp

            with ui.tab_panel(tab_ready):
                with ui.card().classes("w-full p-5"):
                    ui.label("Is it ready?").classes("text-base font-semibold tx1")
                    els["ready"] = ui.label("press “Check readiness”").classes("text-base font-semibold")
                    els["hints"] = ui.markdown("").classes("text-sm tx2 w-full")
                    els["appr"] = {}
                    for item in ("rights", "director"):
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            lab = ui.label(f"{_APPR_LABEL[item]}: not checked yet").classes("text-sm font-medium tx1 w-72 shrink-0")
                            btn = ui.button("Confirm rights" if item == "rights" else "Confirm director plan",
                                            on_click=lambda i=item: _act(f"approve:{i}")).props("flat").classes("btn-ghost rounded-lg")
                            ui.label("I confirm I may adapt this novel and use this voice."
                                     if item == "rights"
                                     else "Approves this chapter's director plan file for rendering.").classes("text-sm tx2 flex-1 min-w-0")
                            els["appr"][item] = (lab, btn)
                    els["appr_all"] = ui.button("Confirm both for this chapter", on_click=lambda: _act("approve-all")).props("flat").classes("btn-ghost rounded-lg")

            with ui.tab_panel(tab_scenes):
                with ui.card().classes("w-full p-5"):
                    ui.label("Scenes (what will render)").classes("text-base font-semibold tx1")
                    with ui.row().classes("items-center gap-2"):
                        els["scene"] = ui.select({1: "Scene 1"}, value=1, label="Scene",
                                                 on_change=lambda: _sync_scene_style()).props("outlined").classes("w-52")
                        els["scene_of"] = ui.label("").classes("text-sm tx2 hidden")
                        els["scene_style"] = ui.select({}, value=None, label="Scene style").props("outlined").classes("w-48")
                        ui.button("Set scene style", on_click=lambda: _set_scene_style()).props("flat").classes("btn-ghost rounded-lg")
                        els["b_redo"] = ui.button("Redo this scene (re-renders picture, voice and clip)", on_click=lambda: _act("redo")).props("flat").classes("btn-ghost rounded-lg")
                        ui.button("Reload scenes", on_click=lambda: _reload()).props("flat").classes("btn-ghost rounded-lg")
                    els["stable"] = ui.table(columns=[
                        {"name": "scene", "label": "Scene", "field": "scene", "align": "left"},
                        {"name": "grip", "label": "Hook", "field": "grip", "align": "left"},
                        {"name": "shot", "label": "Shot", "field": "shot", "align": "left"},
                        {"name": "still", "label": "Still", "field": "still", "align": "left"},
                        {"name": "clip", "label": "Clip", "field": "clip", "align": "left"},
                        {"name": "voice", "label": "Voice", "field": "voice", "align": "left"},
                        {"name": "line", "label": "Line", "field": "line", "align": "left"},
                    ], rows=[]).props("flat dense").classes("w-full")
                    els["stable"].set_visibility(False)
                    els["scene_empty"] = ui.label("No script yet — render once on the Episode tab").classes("text-sm tx2")
                    els["scene_empty"].set_visibility(False)

            with ui.tab_panel(tab_watch):
                with ui.card().classes("w-full p-5"):
                    ui.label("Watch").classes("text-base font-semibold tx1")
                    with ui.row().classes("w-full items-start gap-4 flex-wrap"):
                        # flex-basis (not flex-1's 0%) so the row wraps instead of crushing the player.
                        with ui.column().classes("flex-1 min-w-0 gap-2").style("flex-basis:384px"):
                            els["player"] = ui.video("").classes("w-full rounded-xl")
                            els["watch_empty"] = ui.label("").classes("text-sm tx2")
                        with ui.column().classes("w-80 shrink-0 gap-2"):
                            ui.label("Finished episodes").classes("text-sm font-semibold tx1")
                            els["videos"] = ui.select({}, value=None, label="Episode file").props("outlined").classes("w-full")

            with ui.tab_panel(tab_problems):
                with ui.card().classes("w-full p-5"):
                    ui.label("Problems & what to do next").classes("text-base font-semibold tx1")
                    with ui.row().classes("gap-2"):
                        ui.button("Refresh problems", on_click=lambda: _act("problems")).props("flat").classes("btn-ghost rounded-lg")
                    els["errors"] = ui.markdown("Press “Refresh problems” to check for problems.").classes("text-sm tx2 w-full")

            with ui.tab_panel(tab_settings):
                with ui.card().classes("w-full p-5"):
                    ui.label("Settings").classes("text-base font-semibold tx1")
                    ui.button("Reload settings", on_click=lambda: _load_settings_ui()).props("flat").classes("btn-ghost rounded-lg")
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        ui.button("Fast draft",
                                  on_click=lambda: _apply_preset("Fast draft")).props("flat").classes("btn-ghost rounded-lg")
                        ui.button("Balanced (recommended)",
                                  on_click=lambda: _apply_preset("Balanced")).props("flat").classes("btn-ghost rounded-lg")
                        ui.button("Best quality",
                                  on_click=lambda: _apply_preset("Best quality")).props("flat").classes("btn-ghost rounded-lg preset-best")
                    ui.label("Fast draft = quickest, softer picture, smaller files · Balanced = good quality without very long waits · Best quality = slowest and sharpest").classes("text-sm tx2")
                    els["settings_status"] = ui.label("").classes("text-sm tx2")
                    with ui.row().classes("w-full items-start gap-4 flex-wrap"):
                        els["settings_nav"] = ui.column().classes("w-52 shrink-0 gap-1 settings-nav settings-nav-col")
                        els["settings_sections"] = ui.column().classes("flex-1 min-w-0 gap-4")
                    with ui.row().classes("items-center gap-2"):
                        els["vs_name"] = ui.input("Character", placeholder="character name").props("outlined").classes("w-56")
                        els["vs_speed"] = ui.number(label="Speed", value=1.0, min=0.5, max=2.0, step=0.05).props("outlined").classes("w-32")
                        ui.button("Add/Set voice speed", on_click=lambda: _save_voice_speed()).props("flat").classes("btn-ghost rounded-lg")
                    els["vs_current"] = ui.label("").classes("text-sm tx2")
                    with ui.row().classes("items-center gap-2"):
                        els["tts_written"] = ui.input("Written", placeholder="Talia").props("outlined").classes("w-40")
                        els["tts_spoken"] = ui.input("Spoken as", placeholder="TAH-lee-ah").props("outlined").classes("w-48")
                        ui.button("Add/Set pronunciation", on_click=lambda: _save_tts_replacement()).props("flat").classes("btn-ghost rounded-lg")
                    els["tts_current"] = ui.label("Pronunciations: none set").classes("text-sm tx2")
                    ui.label("How the voice should say a word — the written form is swapped for the spoken form before recording.").classes("text-sm tx2")


        def _show_msg(text):
            els["msg"].classes(remove="hidden")
            els["msg"].set_text(text)

        async def _say(text):
            _show_msg(text)
            ui.notify(text)

        async def _save_setting_ui(key, value):
            async with httpx.AsyncClient() as client:
                res = await _save_setting(client, base, key, value)
            text = _settings_status_text(key, res)
            els["settings_status"].set_text(text)
            ui.notify(text)

        async def _save_voice_speed():
            name = (els["vs_name"].value or "").strip()
            if not name:
                els["settings_status"].set_text("voice_speeds: give a character name first.")
                return
            try:
                speed = float(els["vs_speed"].value)
            except (TypeError, ValueError):
                els["settings_status"].set_text("voice_speeds: speed must be a number.")
                return
            await _save_setting_ui("voice_speeds", {name: speed})
            await _load_settings_ui(announce=False)

        async def _save_tts_replacement():
            written = (els["tts_written"].value or "").strip()
            spoken = (els["tts_spoken"].value or "").strip()
            if not written:
                els["settings_status"].set_text("tts_replacements: give the written word first.")
                return
            if not spoken:
                els["settings_status"].set_text("tts_replacements: give how it should be spoken first.")
                return
            await _save_setting_ui("tts_replacements", {written: spoken})
            await _load_settings_ui(announce=False)

        async def _apply_preset(name):
            async with httpx.AsyncClient() as client:
                res = await _save_settings_batch(client, base, dict(_SETTING_PRESETS[name]))
            text = _preset_status_text(name, res)
            els["settings_status"].set_text(text)
            ui.notify(text)
            if "_error" not in res:
                await _load_settings_ui(announce=False)

        async def _load_settings_ui(announce=True):
            async with httpx.AsyncClient() as client:
                res = await _load_settings(client, base)
                if "_error" not in res:
                    # Best effort: failure falls back to today's text input.
                    mres = await _load_music_tracks(client, base)
            if "_error" in res:
                els["settings_status"].set_text(f"Settings failed to load: {res['_error']}")
                return
            tracks = None
            if "_error" not in (mres or {}):
                got = (mres or {}).get("tracks")
                if isinstance(got, list):
                    tracks = [t for t in got if isinstance(t, str) and t]
            values = res.get("values") or {}
            vs = values.get("voice_speeds") or {}
            speeds = [f"{k} {v}×" for k, v in vs.items()] if isinstance(vs, dict) else []
            els["vs_current"].set_text("Character speeds: " + ", ".join(speeds) if speeds else "Character speeds: none set")
            els["tts_current"].set_text(_pronunciation_text(values.get("tts_replacements")))
            for box in ("settings_nav", "settings_sections"):
                try:
                    els[box].clear()
                except Exception:
                    pass
            groups, expert_specs = {}, []
            for spec in res.get("schema") or []:
                if not (isinstance(spec, dict) and spec.get("key")):
                    continue
                if spec["key"] in EXPERT_KEYS:
                    expert_specs.append(spec)
                else:
                    groups.setdefault(spec.get("group") or "Other", []).append(spec)

            def _render_spec(spec):
                key, typ = spec["key"], spec.get("type")
                val = values.get(key)
                with ui.row().classes("items-center gap-2"):
                    if key == "voice_speed":
                        opts = dict(_VOICE_SPEED_OPTIONS)
                        cur = None
                        try:
                            cur = float(val)
                        except (TypeError, ValueError, OverflowError):
                            pass
                        if cur is not None and cur not in opts:
                            shown = val if isinstance(val, (int, float)) else cur
                            opts[cur] = f"Custom ({shown}×)"
                        ui.select(opts, value=cur if cur in opts else 1.0,
                                  label=spec.get("label") or key,
                                  on_change=lambda e, k=key: _save_setting_ui(k, float(e.value))).props("outlined").classes("w-80")
                    elif key == "platform":
                        ui.select(_PLATFORM_SHAPE_OPTIONS, value=_platform_shape(val),
                                  label=spec.get("label") or key,
                                  on_change=lambda e, k=key: _save_setting_ui(k, e.value)).props("outlined").classes("w-80")
                    elif key == "music_track" and tracks is not None:
                        opts = {"": "Automatic — choose a suitable track for me"}
                        for fn in tracks:
                            opts[fn] = fn
                        cur = str(val or "")
                        if cur and cur not in opts:
                            opts[cur] = f"{cur} (not found)"
                        ui.select(opts, value=cur if cur in opts else "",
                                  label=spec.get("label") or key,
                                  on_change=lambda e, k=key: _save_setting_ui(k, e.value or "")).props("outlined").classes("w-80")
                    elif typ == "bool":
                        ui.switch(spec.get("label") or key, value=bool(val),
                                  on_change=lambda e, k=key: _save_setting_ui(k, bool(e.value)))
                    elif typ == "select":
                        opts = list(spec.get("options") or [])
                        labels = _SETTING_SELECT_LABELS.get(key)
                        shown = {o: labels.get(o, o) for o in opts} if labels else opts
                        ui.select(shown, value=val if val in opts else (opts[0] if opts else None),
                                  label=spec.get("label") or key,
                                  on_change=lambda e, k=key: _save_setting_ui(k, e.value)).props("outlined").classes("w-80")
                    elif typ in ("int", "float"):
                        ui.number(label=spec.get("label") or key,
                                  value=(val if isinstance(val, (int, float)) else 0),
                                  min=spec.get("min"), max=spec.get("max"),
                                  step=1 if typ == "int" else 0.05,
                                  on_change=lambda e, k=key, t=typ: _save_setting_ui(
                                      k, int(e.value) if t == "int" and e.value is not None else e.value)).props("outlined").classes("w-80")
                    elif typ == "string":
                        _inp = ui.input(spec.get("label") or key, value=str(val or "")).props("outlined").classes("w-80")
                        ui.button("Save", on_click=lambda k=key, el=_inp: _save_setting_ui(k, el.value or "")).props("flat").classes("btn-ghost rounded-lg")
                    else:
                        ui.label(f"{key}: {val}").classes("text-sm tx2")
                    if spec.get("hint"):
                        ui.label(spec["hint"]).classes("hint")

            section_cols, nav_btns = {}, {}

            def _show_section(name):
                state["settings_section"] = name
                for sec_name, col in section_cols.items():
                    try:
                        col.set_visibility(sec_name == name)
                    except Exception:
                        pass
                for sec_name, btn in nav_btns.items():
                    try:
                        if sec_name == name:
                            btn.classes(add="bg-white/10 font-medium")
                        else:
                            btn.classes(remove="bg-white/10 font-medium")
                    except Exception:
                        pass

            with els["settings_sections"]:
                for group, specs in groups.items():
                    with ui.column().classes("w-full gap-2") as col:
                        section_cols[group] = col
                        ui.label(group).classes("text-sm font-semibold tx1")
                        for spec in specs:
                            _render_spec(spec)
                with ui.column().classes("w-full gap-2") as col:
                    section_cols["Expert"] = col
                    ui.label("Expert settings").classes("text-sm font-semibold tx1")
                    for spec in expert_specs:
                        _render_spec(spec)
            with els["settings_nav"]:
                for sec_name in list(section_cols):
                    nav_btns[sec_name] = ui.button(
                        sec_name, on_click=lambda n=sec_name: _show_section(n)
                    ).props("flat align=left").classes("w-full")
            selected = state.get("settings_section")
            if selected not in section_cols:
                selected = next(iter(section_cols), None)
            if selected is not None:
                _show_section(selected)
            if announce:
                els["settings_status"].set_text("Settings loaded.")

        async def _set_scene_style():
            style = els["scene_style"].value
            if not style:
                await _say("Pick a scene style first.")
                return
            sc = _scene_num()
            async with httpx.AsyncClient() as client:
                res = await _api_post(client, base, "/api/scene/update",
                                      {"chapter": els["chapter"].value or 1, "scene": sc,
                                       "novel": _novel_id(),
                                       "fields": {"animation_style": style}})
            if "_error" in res:
                await _say(f"Scene style not saved: {res['_error']}")
            else:
                label = (state.get("wb_style_labels") or {}).get(style, style)
                await _say(f"Scene {sc} style set to {label}.")

        def _switch_tab(tab):
            try:
                tabs.set_value(tab)
            except Exception:
                pass

        async def _act(kind):
            ch = els["chapter"].value or 1
            nid = _novel_id()
            async with httpx.AsyncClient() as client:
                if kind == "start":
                    if not els["chapter"].value:
                        await _say("This novel has no chapter files yet — add chapter text (.txt or .md) to its Chapters folder, then pick the chapter here.")
                        return
                    ov = _overrides_from_controls(els["ov_speed"].value, els["ov_style"].value)
                    try:
                        opts = els["novel"].options or {}
                        title = opts.get(nid, nid) if isinstance(opts, dict) else nid
                    except Exception:
                        title = nid
                    lines = [f'Render Chapter {ch} of "{title}"?']
                    if state.get("tokens_enabled"):
                        lines.append(f"This costs about {state.get('render_cost')} credits.")
                    if ov:
                        bits = []
                        if "voice_speed" in ov:
                            bits.append(f"voice speed {ov['voice_speed']}")
                        if "animation_style" in ov:
                            raw = ov["animation_style"]
                            lab = (state.get("wb_style_labels") or {}).get(raw) \
                                or _SETTING_SELECT_LABELS.get("animation_style", {}).get(raw, raw)
                            bits.append(f"style {lab}")
                        lines.append("For this episode only: " + ", ".join(bits) + ".")
                    lines.append("You can close this browser tab while it renders — it keeps going while the Studio server stays running.")
                    els["start_summary"].set_text("\n".join(lines))
                    start_dlg.open()
                elif kind == "continue":
                    res = await _api_post(client, base, "/api/continue")
                    await _say("Continuing." if res.get("started")
                               else f"Not continued: {_reason_text(res)}")
                elif kind == "services":
                    res = await _api_post(client, base, "/api/services/start", timeout=180)
                    await _say("Services starting — badges turn green as they come up."
                               if res.get("started") else _reason_text(res))
                elif kind == "preflight":
                    await _say("Checking readiness…")
                    res = await _api_get(client, base, "/api/preflight",
                                         {"chapter": ch, "novel": nid}, timeout=180)
                    if "_error" in res:
                        await _say(f"Check failed: {res['_error']}")
                    else:
                        _show_preflight(res)
                        _switch_tab(tab_ready)
                        await _say("Ready to render." if res.get("ready")
                                   else "Not ready — see the Readiness tab.")
                elif kind.startswith("approve:"):
                    item = kind.split(":")[1]
                    res = await _api_post(client, base, "/api/approve",
                                          {"item": item, "chapter": ch,
                                           "novel": nid})
                    if res.get("ok"):
                        await _say("Confirmed — rights saved." if item == "rights"
                                   else "Confirmed — director plan saved.")
                    else:
                        await _say(_reason_text(res))
                    await _reload_preflight(client, ch, nid)
                elif kind == "approve-all":
                    res = await _api_post(client, base, "/api/approve-all",
                                          {"chapters": [ch], "novel": nid})
                    if res.get("ok"):
                        n = len(res.get("approved_director") or [])
                        await _say(f"Confirmed: rights saved, and {n} director plan(s) approved.")
                    else:
                        await _say(_reason_text(res))
                    await _reload_preflight(client, ch, nid)
                elif kind == "redo":
                    sc = _scene_num()
                    res = await _api_post(client, base, "/api/redo",
                                          {"chapter": ch, "scene": sc, "novel": nid})
                    if res.get("started"):
                        _switch_tab(tab_progress)
                    await _say(f"Redoing scene {sc}." if res.get("started")
                               else f"Not started: {_reason_text(res)}")
                elif kind == "problems":
                    await _load_problems(client)
                    await _say("Problems refreshed.")
            await refresh()

        def _queue_show():
            try:
                els["queue_label"].set_text(_queue_text(state.get("queue") or []))
            except Exception:
                pass

        async def _queue_add():
            parsed = _parse_chapter_list(els["queue_text"].value)
            if not parsed:
                await _say("Type chapter numbers first, like 9,10,11.")
                return
            queue = state.setdefault("queue", [])
            _qnid = _novel_id()
            added = [(_qnid, n) for n in parsed if (_qnid, n) not in queue]
            queue.extend(added)
            _queue_show()
            if added:
                await _say(f"Render queue: {_queue_text(queue)[len('Render queue: '):]} — "
                           "renders in order when nothing else is rendering.")
            else:
                await _say("Those chapters are already in the queue.")

        async def _queue_step(available):
            """One queue step, called only from refresh() ticks (no new timers):
            pop the first chapter, select it, and run the same start flow the
            confirm dialog uses. A queued chapter missing from the list is
            dropped with a plain message."""
            _q = state.get("queue") or []
            if _q and isinstance(_q[0], (list, tuple)) and len(_q[0]) > 1 \
                    and _q[0][0] != _novel_id():
                _gone = _q[0][1]
                state["queue"] = list(_q[1:])
                _queue_show()
                await _say(f"Chapter {_gone} was queued for a different novel — skipped in the queue.")
                return
            chapter, skipped, rest = _queue_take(state.get("queue") or [], available)
            if skipped is not None:
                state["queue"] = rest
                _queue_show()
                await _say(f"Chapter {skipped} is not in the Chapter list — skipped in the queue.")
                return
            if chapter is None:
                return
            state["queue"] = rest
            _queue_show()
            try:
                els["chapter"].set_value(chapter)
            except Exception:
                pass
            await _do_start(chapter=chapter)

        async def _do_start(chapter=None):
            # Guard flag: the POST can take ~2min (server preflight/service
            # auto-start) while status still says not-running, so the 5s
            # refresh timer would re-enable b_start mid-POST and allow a
            # double submit. refresh() checks this flag before enabling.
            if state.get("starting"):
                return
            state["starting"] = True
            try:
                els["b_start"].disable()
            except Exception:
                pass
            _refreshed = False
            try:
                ch = chapter if chapter is not None else (els["chapter"].value or 1)
                nid = _novel_id()
                start_dlg.close()
                ov = _overrides_from_controls(els["ov_speed"].value, els["ov_style"].value)
                async with httpx.AsyncClient() as client:
                    res = await _api_post(client, base, "/api/start",
                                          _start_payload(ch, nid, ov))
                if res.get("started"):
                    _switch_tab(tab_progress)
                await _say(f"Rendering chapter {ch} — you can close this browser tab; rendering keeps going while the Studio server stays running."
                           if res.get("started") else f"Not started: {_reason_text(res)}")
                await refresh()
                _refreshed = True
            finally:
                state["starting"] = False
                if not _refreshed:
                    try:
                        els["b_start"].enable()
                    except Exception:
                        pass

        async def _ask_stop():
            dlg.open()

        async def _do_stop():
            dlg.close()
            if state.get("queue"):
                state["queue"] = []
                _queue_show()
            async with httpx.AsyncClient() as client:
                res = await _api_post(client, base, "/api/stop")
                await _say("Stop requested." if res.get("stopped") else _reason_text(res))
            await refresh()

        async def _reload():
            if state["reloading"]:
                return
            state["reloading"] = True
            try:
                await _load_scenes()
                await refresh()
                # The chapter selector used to reload scenes and progress only,
                # so the Readiness panel kept painting the PREVIOUS chapter's verdict:
                # switch off a blocked ch4 and ch5 shows "Blocked - fix the X
                # rows" while /api/preflight answers ready=true. _show_preflight
                # ran only from the Check-readiness button and the approve
                # paths. Re-check here, where the chapter actually changes.
                # Deliberately not in refresh(): that runs on a 5s timer and
                # preflight can take up to 180s.
                ch = els["chapter"].value
                if ch is not None:
                    async with httpx.AsyncClient() as client:
                        await _reload_preflight(client, ch, _novel_id())
            finally:
                state["reloading"] = False

        async def _on_novel_change():
            """Switching novel re-reads that novel's chapter list."""
            if state["reloading"]:
                return
            state["reloading"] = True
            try:
                els["chapter"].set_value(None)
                await refresh()
            finally:
                state["reloading"] = False
            await _load_scenes()
            ch = els["chapter"].value
            if ch is not None:
                async with httpx.AsyncClient() as client:
                    await _reload_preflight(client, ch, _novel_id())

        async def _new_novel_create():
            title = (els["new_title"].value or "").strip()
            if not title:
                await _say("Give the novel a title first.")
                return
            async with httpx.AsyncClient() as client:
                res = await _api_post(client, base, "/api/novels", {"title": title})
            if "_error" in res:
                await _say(f"Could not create the novel: {res['_error']}")
                return
            new_dlg.close()
            els["new_title"].set_value("")
            nid = (res.get("novel") or {}).get("id")
            await _say(f"Novel '{title}' created. Next: put chapter text files for this novel in its chapters folder on this computer, then reopen — they will appear in the Chapter list.")
            if nid:
                els["novel"].set_value(nid)
            await refresh()

        async def _submit_import_text():
            await _do_chapter_import(els["import_text"].value or "", None)

        async def _on_import_upload(e):
            try:
                f = e.file
                data = f.read()
                if inspect.isawaitable(data):
                    data = await data
                text = data.decode("utf-8", errors="replace") \
                    if isinstance(data, (bytes, bytearray)) else str(data)
                name = getattr(f, "name", None)
            except Exception as exc:
                await _say(f"Could not read that file: {exc}")
                return
            await _do_chapter_import(text, name)

        async def _on_import_rejected(e):
            await _say("That file was not accepted — choose a .txt or .md file under 2 MB.")

        async def _do_chapter_import(text, filename=None):
            if not (text or "").strip():
                await _say("Paste chapter text or choose a .txt or .md file first.")
                return
            async with httpx.AsyncClient() as client:
                res = await _api_post(
                    client, base, f"/api/novels/{_novel_id()}/chapters/import",
                    _chapter_import_payload(text, filename))
            if "_error" in res:
                await _say(f"Chapter not added: {res['_error']}")
                return
            import_dlg.close()
            try:
                els["import_text"].set_value("")
            except Exception:
                pass
            await _say(f"Chapter {res.get('chapter')} added — pick it in the Chapter list.")
            await refresh()

        async def _reload_preflight(client, ch, nid=None):
            res = await _api_get(client, base, "/api/preflight",
                                 {"chapter": ch, "novel": nid or _novel_id()}, timeout=180)
            if "_error" not in res:
                _show_preflight(res)

        def _show_preflight(pf):
            verdict = "Ready ✔ — press “Render this episode”" if pf.get("ready") else "Not ready yet — fix the ✘ items below"
            els["ready"].set_text(verdict)
            els["ready"].classes(add="ok-tx" if pf.get('ready') else "err-tx", remove="err-tx" if pf.get('ready') else "ok-tx")
            state["ready_not_ok"] = not pf.get("ready")
            try:
                if "tab_badge_ready" in els:
                    els["tab_badge_ready"].set_visibility(bool(state["ready_not_ok"]))
            except Exception:
                pass
            # Mirror on the Episode tab (display-only; also re-applied by
            # refresh() from state, which never calls preflight itself).
            try:
                opts = els["novel"].options or {}
                nid = _novel_id()
                title = opts.get(nid, nid) if isinstance(opts, dict) else nid
            except Exception:
                title = None
            mini = _ready_mini_text(pf.get("ready"), els["chapter"].value or 1,
                                    title if title and title != _novel_id() else None)
            state["ready_mini_text"] = mini
            if "ready_mini" in els:
                els["ready_mini"].set_text(mini)
                els["ready_mini"].classes(add="ok-tx" if pf.get('ready') else "err-tx", remove="err-tx" if pf.get('ready') else "ok-tx")
            hints = pf.get("hints") or []
            lines = [f"- {h}" for h in hints] or ["- No blockers found."]
            els["hints"].set_content("\n".join(lines))
            _appr_seen = {}
            for a in pf.get("approvals") or []:
                if not isinstance(a, dict) or a.get("item") not in els["appr"]:
                    continue
                lab, appr_btn = els["appr"][a["item"]]
                _appr_seen[a["item"]] = bool(a.get("ok"))
                mark = "✔" if a.get("ok") else "✘"
                extra = "; ".join(_plain_approval_detail(b) for b in (a.get("blockers") or [])) \
                    or _plain_approval_detail(a.get("detail", ""))
                plain = _APPR_LABEL.get(a["item"], a["item"])
                lab.set_text(f"{mark} {plain}: {extra}" if extra else f"{mark} {plain}")
                lab.classes(add="ok-tx" if a.get('ok') else "err-tx", remove="err-tx" if a.get('ok') else "ok-tx")
                if a.get("ok"):
                    appr_btn.disable()
                else:
                    appr_btn.enable()
            if "appr_all" in els and len(_appr_seen) == 2:
                try:
                    if all(_appr_seen.values()):
                        els["appr_all"].disable()
                    else:
                        els["appr_all"].enable()
                except Exception:
                    pass

        def _sync_scene_style():
            try:
                sc_now = _scene_num()
                total = state.get("scene_total")
                if total is None:
                    total = len(state.get("wb_scenes") or [])
                if "scene_of" in els:
                    els["scene_of"].set_text(f"Scene {sc_now} of {total}")
                cur = next((c.get("animation_style") for c in state.get("wb_scenes") or []
                            if isinstance(c, dict) and c.get("scene") == sc_now), "")
                els["scene_style"].set_value(cur if cur in (state.get("wb_styles") or []) else None)
            except Exception:
                pass

        async def _load_scenes():
            ch = els["chapter"].value or 1
            async with httpx.AsyncClient() as client:
                res = await _api_get(client, base, "/api/scenes/status",
                                     {"chapter": ch, "novel": _novel_id()})
                wb = await _api_get(client, base, "/api/workbench",
                                    {"chapter": ch, "novel": _novel_id()})
            styles = wb.get("styles") or []
            style_labels = wb.get("style_labels") or {}
            state["wb_scenes"] = wb.get("scenes") or []
            state["wb_styles"] = styles
            state["wb_style_labels"] = style_labels if isinstance(style_labels, dict) else {}
            if styles:
                try:
                    labels = state["wb_style_labels"]
                    els["scene_style"].set_options({s: labels.get(s, s) for s in styles})
                    _sync_scene_style()
                    ov_opts = {"": "Use my Settings style", **{s: labels.get(s, s) for s in styles}}
                    if sorted(map(str, ov_opts)) != sorted(map(str, els["ov_style"].options or {})):
                        keep = els["ov_style"].value
                        els["ov_style"].set_options(ov_opts)
                        els["ov_style"].set_value(keep if keep in ov_opts else "")
                except Exception:
                    pass
            rows = []
            for s in res.get("scenes") or []:
                if not isinstance(s, dict):
                    continue
                tick = lambda v: "Yes" if v else "Not yet"  # noqa: E731
                grip_raw = s.get("grip", "") or ""
                if grip_raw == "weak":
                    grip = "Weak — add a question or surprise"
                elif grip_raw == "loop":
                    grip = "Open loop (unfinished thread)"
                elif grip_raw:
                    grip = f"Hook word: {grip_raw}"
                else:
                    grip = "—"
                _line_raw = str(s.get("line") or "")
                _line = _line_raw[:80] + ("…" if len(_line_raw) > 80 else "")
                rows.append({"scene": s.get("scene"), "grip": grip,
                             "shot": s.get("shot", ""),
                             "still": tick(s.get("has_still")), "clip": tick(s.get("has_clip")),
                             "voice": tick(s.get("has_voice")),
                             "line": _line})
            els["stable"].rows = rows
            els["stable"].update()
            _no_script_err = "No script for chapter" in str(res.get("_error") or "")
            if "scene_empty" in els:
                # Friendly label only for a genuine empty script, not a real
                # API error (that goes to msg below).
                els["scene_empty"].set_visibility(
                    not rows and ("_error" not in res or _no_script_err))
            els["stable"].set_visibility(bool(rows))
            n = len(rows)
            state["scene_total"] = n
            opts = {i: f"Scene {i} of {n}" for i in range(1, n + 1)} or {1: "Scene 1"}
            keep = _scene_num()
            if keep not in opts:
                keep = 1
            try:
                els["scene"].set_options(opts)
                els["scene"].set_value(keep)
            except Exception:
                pass
            els["scene_of"].set_text(f"Scene {keep} of {n}" if n else "Scene 1")
            # The 404 here is the expected no-script-yet state, not a failure:
            # scene_empty says so (no "(404)"); msg stays untouched so a
            # visible _say message is never overwritten by a scenes reload.
            if "_error" in res and not _no_script_err:
                _show_msg(f"Scenes: {res['_error']}")

        async def _load_problems(client):
            st = await _api_get(client, base, "/api/status")
            if "_error" in st:
                lines = [f"- Could not reach the running status: `{st['_error']}`"]
            else:
                lines, _seen_err = [], set()
                for e in (st.get("errors") or []):
                    if not _is_problem_line(e):
                        continue
                    key = _log_key(e)
                    if key in _seen_err:
                        continue
                    _seen_err.add(key)
                    lines.append(f"- `{str(e).replace('`', chr(39))}`")
                # A crash log recovered by a finished run is stale, not a problem.
                if (st.get("progress") or {}).get("phase") not in ("done", "stopped", "idle", None):
                    lines += [f"- crash: `{str(e).replace('`', chr(39))}`" for e in (st.get("crash") or [])[-4:]]
            iss = await _api_get(client, base, "/api/issues")
            if "_error" in iss:
                lines.append(f"- issues feed: `{iss['_error']}` — wait a minute, then press Refresh problems again")
            else:
                for i in (iss.get("issues") or []):
                    if isinstance(i, dict) and i.get("severity") == "critical" and not i.get("resolved"):
                        lines.append(f"- Needs fixing: {i.get('symptom')} → {i.get('action')}")
            aud = await _api_get(client, base, "/api/audit")
            if "_error" in aud:
                lines.append(f"- audit feed: `{aud['_error']}`")
            else:
                for f in (aud.get("findings") or [])[:8]:
                    if isinstance(f, dict) and f.get("level") in ("error", "warn"):
                        lines.append(f"- next: {f.get('message')} → {f.get('action')}")
            els["errors"].set_content("\n".join(lines) or "No problems found.")

        async def _load_problems_ui():
            async with httpx.AsyncClient() as client:
                await _load_problems(client)

        async def refresh():
            ch = els["chapter"].value
            nid = _novel_id()
            async with httpx.AsyncClient() as client:
                st = await _api_get(client, base, "/api/status", {"novel": nid})
                chs = await _api_get(client, base, "/api/chapters", {"novel": nid})
                tok = await _api_get(client, base, "/api/tokens")
                nvs = await _api_get(client, base, "/api/novels")
            if "_error" in st:
                _show_msg(f"Dashboard API offline ({st['_error']}) — is the server running?")
                try:
                    if not state.get("starting"):
                        els["b_start"].enable()
                except Exception:
                    pass
                return
            try:
                running = bool((st.get("run") or {}).get("running"))
                if running:
                    els["b_start"].disable()
                    els["b_cont"].disable()
                    els["b_stop"].enable()
                    els["b_redo"].disable()
                    if els.get("b_stop_p"):
                        els["b_stop_p"].enable()
                else:
                    if not state.get("starting"):
                        els["b_start"].enable()
                    els["b_cont"].enable()
                    els["b_stop"].disable()
                    els["b_redo"].enable()
                    if els.get("b_stop_p"):
                        els["b_stop_p"].disable()
                prog = st.get("progress") or {}
                # progress_live.json survives an aborted run; label it stale
                # instead of showing a dead "script" step as live.
                cur_phase = prog.get("phase") or "idle"
                prev_phase = state.get("prev_phase")
                state["prev_phase"] = cur_phase
                if prev_phase is not None and prev_phase != "done" and cur_phase == "done":
                    ui.notify("Finished — the new episode is in the Watch tab.")
                    try:
                        await _load_scenes()
                    except Exception:
                        pass
                stale_tag = "Last run (stopped): " if st.get("stale") else ""
                total = prog.get("total") or 0
                count = f" · {prog.get('current')} of {total}" if isinstance(total, (int, float)) and total > 1 else ""
                els["phase"].set_text(f"{stale_tag}{_phase_plain(prog.get('phase') or 'idle')}{count} · {prog.get('percent', 0)}% of this step")
                els["bar"].set_value(float(prog.get("percent", 0) or 0) / 100)
                els["detail"].set_text(f"{prog.get('detail', '')}  {('about ' + prog['eta'] + ' left in this step (rough)') if prog.get('eta') else ''}")
                els["steps"].set_text(_steps_text(st.get("phases")))
                try:
                    _ph = prog.get("phase") or "idle"
                    if _ph in _STEPPER_PHASES:
                        _target = _ph
                    elif _ph == "done":
                        _target = "assembly"
                    elif _ph in ("idle", "error", "stopped"):
                        _target = "starting"
                    else:
                        # Unknown phase (e.g. server "stopping"): hold the
                        # current step instead of jumping back to step 1.
                        _cur = els["stepper"].value if "stepper" in els else None
                        _target = _cur if _cur in _STEPPER_PHASES else "starting"
                    if "stepper" in els:
                        els["stepper"].set_value(_target)
                        els["stepper"].set_visibility(_ph not in ("done", "idle"))
                except Exception:
                    pass
                try:
                    _n_err = _problem_count(st.get("errors"), st.get("crash"), prog.get("phase"))
                    if "b_tasks" in els:
                        els["b_tasks"].set_text("Progress · running" if running else "Progress")
                    if "b_problems" in els:
                        els["b_problems"].set_text(f"Problems ({_n_err})" if _n_err else "Problems")
                    if "tab_badge_progress" in els:
                        els["tab_badge_progress"].set_visibility(bool(running))
                    if "tab_badge_problems" in els:
                        els["tab_badge_problems"].set_visibility(_n_err > 0)
                except Exception:
                    pass
                log = (prog.get("log") or [])[-12:]
                els["log"].set_content("```\n" + "\n".join(
                    str(x)[-160:].replace("```", "'''") for x in log) + "\n```" if log else "")
                try:
                    if cur_phase == "error" and "log_exp" in els:
                        els["log_exp"].set_value(True)
                except Exception:
                    pass
                for k, badge in els["svc"].items():
                    ok = (st.get("services") or {}).get("services", {}).get(k)
                    badge.set_text(f"{_SVC_PLAIN.get(k, k)}: {'Ready' if ok else 'Not ready'} {'●' if ok else '○'}")
                    badge.classes(add="ok-tx" if ok else "err-tx", remove="err-tx" if ok else "ok-tx")
                gpu = st.get("gpu") or {}
                temp = gpu.get("temp")
                els["gpu"].set_text(f"Graphics card: {temp:g}°C" if isinstance(temp, (int, float)) else "Graphics card: unknown")
                state["render_cost"] = tok.get("render_cost")
                state["tokens_enabled"] = bool(tok.get("enabled"))
                if tok.get("enabled"):
                    els["tokens"].set_text(f"Credits left: {tok.get('balance')} · one episode costs {tok.get('render_cost')}")
                else:
                    els["tokens"].set_text("Credits: not used here (renders are not charged)")
                novels = nvs.get("novels") or []
                opts = {n.get("id"): (n.get("title") or n.get("id"))
                        for n in novels if isinstance(n, dict) and n.get("id")}
                _auto_ch = None
                _switched_novel = False
                _cand_id, _cand_ch = _last_render_novel(novels)
                if opts:
                    try:
                        cur = els["novel"].options or {}
                    except Exception:
                        cur = {}
                    if cur != opts:
                        els["novel"].set_options(opts)
                    _cur_nid = els["novel"].value
                    if _cand_id in opts and (_cur_nid is None or _cur_nid not in opts
                                              or _cur_nid == state.get("auto_novel")):
                        # Default to the novel with the last completed render
                        # until the user picks a different one themselves.
                        if _cur_nid != _cand_id:
                            els["novel"].set_value(_cand_id)
                            _auto_ch = _cand_ch
                            _switched_novel = True
                            # chs/names below were fetched for the PREVIOUS
                            # novel (nid captured at refresh top). Reset the
                            # chapter so the handler/next poll re-derives it
                            # from the new novel's list; forcing a value from
                            # the stale list here can stick when the follow-up
                            # _on_novel_change is lost to the reloading guard.
                            els["chapter"].set_value(None)
                            state["auto_chapter"] = None
                        state["auto_novel"] = _cand_id
                    elif _cur_nid is None or _cur_nid not in opts:
                        els["novel"].set_value(nid if nid in opts else next(iter(opts)))
                        _switched_novel = True
                _chs_list = [c for c in (chs.get("chapters") or [])
                             if isinstance(c, dict) and isinstance(c.get("chapter"), int)]
                names = [c.get("chapter") for c in _chs_list]
                opts_ch = {c.get("chapter"): _chapter_label(c) for c in _chs_list}
                try:
                    cur_opts = els["chapter"].options or {}
                except Exception:
                    cur_opts = {}
                if cur_opts != opts_ch:
                    els["chapter"].set_options(opts_ch)
                _desired_ch = None
                if _cand_id is not None and els["novel"].value == _cand_id \
                        and state.get("auto_novel") == _cand_id:
                    _cur_ch = els["chapter"].value
                    if _auto_ch is not None or _cur_ch is None \
                            or _cur_ch == state.get("auto_chapter"):
                        _desired_ch = _cand_ch
                if _switched_novel:
                    pass  # names is the previous novel's list; chapter (reset
                    # to None above) is re-derived next refresh from the new
                    # novel's own list.
                elif names:
                    if _desired_ch in names:
                        if els["chapter"].value != _desired_ch:
                            els["chapter"].set_value(_desired_ch)
                        state["auto_chapter"] = _desired_ch
                    elif els["chapter"].value not in names:
                        els["chapter"].set_value(names[0])
                elif els["chapter"].value is not None:
                    els["chapter"].set_value(None)
                try:
                    if not names:
                        els["b_start"].disable()
                    elif not running and not state.get("starting"):
                        els["b_start"].enable()
                except Exception:
                    pass
                vids = st.get("videos") or []
                els["videos"].set_options(vids)
                if vids:
                    els["player"].set_visibility(True)
                    if els["videos"].value not in vids:
                        els["videos"].set_value(vids[-1])
                        _want_src = _video_url(vids[-1])
                    else:
                        _want_src = _video_url(els["videos"].value)
                    # Same filename under a different novel: without this the
                    # stored src keeps pointing at the previous novel's folder.
                    if state.get("video_src") != _want_src:
                        els["player"].set_source(_want_src)
                        state["video_src"] = _want_src
                else:
                    els["player"].set_visibility(False)
                    state["video_src"] = ""
                    if els["videos"].value:
                        els["videos"].set_value(None)
                        els["player"].set_source("")
                if els.get("watch_empty"):
                    els["watch_empty"].set_text(
                        "No finished episodes yet — press Render this episode on the Episode tab."
                        if not vids else "")
                try:
                    _nid = _novel_id()
                    _opts = els["novel"].options or {}
                    _title = _opts.get(_nid, _nid) if isinstance(_opts, dict) else _nid
                    _ch = els["chapter"].value
                    if "crumb" in els:
                        els["crumb"].set_text(f"{_title} › Chapter {_ch}" if _ch is not None else str(_title or _nid or ""))
                except Exception:
                    pass
                try:
                    if "tab_badge_ready" in els and state.get("ready_not_ok") is not None:
                        els["tab_badge_ready"].set_visibility(bool(state.get("ready_not_ok")))
                except Exception:
                    pass
                # Display-only: re-apply the last verdict _show_preflight
                # stored. This 5s timer must NEVER call preflight itself.
                if state.get("ready_mini_text") and "ready_mini" in els:
                    els["ready_mini"].set_text(state["ready_mini_text"])
                # Render queue: only ever advanced here, on a refresh tick,
                # while nothing is running and no start POST is in flight.
                # _do_start's own refresh re-enters this function with
                # state["starting"] still True, so the step cannot recurse.
                try:
                    if not running and not state.get("starting") and state.get("queue"):
                        await _queue_step(names)
                except Exception:
                    pass
            except Exception as e:
                _show_msg(f"Dashboard hiccup ({e}) — retrying…")

        async def _on_video_change():
            v = els["videos"].value
            if v:
                els["player"].set_source(_video_url(v))
                state["video_src"] = _video_url(v)

        els["videos"].on_value_change(lambda _: _on_video_change())
        ui.timer(5.0, refresh)
        ui.timer(0.5, refresh, once=True)
        ui.timer(1.0, _reload, once=True)
        ui.timer(1.5, _load_settings_ui, once=True)
        ui.timer(2.5, _load_problems_ui, once=True)

    ui.run_with(app, mount_path=mount_path, title="Studio", dark=True)


if __name__ == "__main__":
    # Standalone smoke-run: python nicegui_dashboard.py (API expected on :8000).
    import uvicorn
    from fastapi import FastAPI
    _app = FastAPI()
    mount_v3(_app)
    uvicorn.run(_app, host="127.0.0.1", port=8001)
