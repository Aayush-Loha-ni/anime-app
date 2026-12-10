"""Clone-a-video template backend (YouTube + TikTok links).

Analyzes a video link into a reusable template (pacing + style + suggested
render settings) via yt-dlp captions/metadata and, optionally, ffmpeg
frames. TikTok videos usually have no caption track — those degrade to
frames/metadata-only templates (scenes=0). No video generation happens here.

Errors: ValueError for a bad URL or (YouTube) missing captions, RuntimeError when
yt-dlp is missing/fails. Frame description is best-effort and never fails
an analysis. Host wiring (routes) lives elsewhere; this is the pure-ish
core with an injectable subprocess runner for tests.
"""
import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import parse_qs, urlparse

__all__ = [
    "validate_video_url", "validate_youtube_url", "parse_vtt", "segment_scenes",
    "build_template", "analyze", "save_template", "load_template",
    "list_templates", "slugify",
]

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")
_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com",
          "music.youtube.com", "youtu.be", "www.youtu.be"}
_TIKTOK_HOSTS = {"tiktok.com", "www.tiktok.com", "m.tiktok.com",
                 "vt.tiktok.com", "vm.tiktok.com"}
_TIKTOK_ID_RE = re.compile(r"^\d{10,25}$")
_TT_SHORT_RE = re.compile(r"^[A-Za-z0-9_-]{4,40}$")
# Style keyword map, priority order for tie-breaks (earlier wins).
# "dark fantasy" is gothic-phrase: it also hits noir's "dark", so gothic
# is listed first (and usually scores higher via the extra "gothic" hit).
_STYLE_KEYWORDS = [
    ("pixar3d", ("pixar", "3d animation", "3d animated", "cgi animation")),
    ("stickman", ("stickman", "stick figure", "stick-figure")),
    ("flat-vector", ("flat vector", "minimalist", "explainer")),
    ("claymation", ("claymation", "clay animation", "stop-motion",
                    "stop motion", "plasticine")),
    ("pixel", ("pixel art", "pixelart", "16-bit", "8-bit", "retro game")),
    ("gothic", ("dark fantasy", "gothic")),
    ("noir", ("noir", "dark", "night")),
    ("chibi", ("cute", "kawaii", "chibi")),
    ("retro-cel", ("retro", "90s", "90's")),
    ("soft", ("watercolor", "soft")),
    ("painterly", ("painterly", "paint")),
]
_TS_RE = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d{2})(?:[.,](\d+))?$")
_TAG_RE = re.compile(r"<[^>]+>")
_TS_IN_TEXT_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?[.,]\d{1,3}\b")


def slugify(title):
    slug = re.sub(r"[^a-z0-9]+", "-", str(title or "").lower()).strip("-")
    return slug or "untitled"


def _validate_tiktok_url(parsed, host, url):
    """Normalize a TikTok link for yt-dlp, or raise ValueError.

    Canonical /@user/video/<id> links are rebuilt clean; short links
    (vt./vm.tiktok.com/<code>, www.tiktok.com/t/<code>) pass through
    with their opaque code — yt-dlp follows the redirect itself."""
    segments = [s for s in parsed.path.split("/") if s]
    if host in ("vt.tiktok.com", "vm.tiktok.com"):
        token = segments[0] if segments else ""
        if not _TT_SHORT_RE.match(token):
            raise ValueError(f"invalid TikTok URL: missing short-link code in {url!r}")
        return f"https://{host}/{token}"
    if len(segments) >= 2 and segments[0] == "t":
        if not _TT_SHORT_RE.match(segments[1]):
            raise ValueError(f"invalid TikTok URL: missing short-link code in {url!r}")
        return f"https://www.tiktok.com/t/{segments[1]}"
    if (len(segments) >= 3 and segments[0].startswith("@")
            and segments[1].lower() == "video"
            and _TIKTOK_ID_RE.match(segments[2])):
        return f"https://www.tiktok.com/{segments[0]}/video/{segments[2]}"
    raise ValueError(
        f"invalid TikTok URL: expected tiktok.com/@user/video/<id> "
        f"or a vt.tiktok.com short link, in {url!r}")


def validate_video_url(url):
    """Normalize a YouTube or TikTok video URL, or raise ValueError.

    YouTube returns the canonical watch URL; TikTok returns a clean
    canonical/short URL for yt-dlp to resolve."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError(
            "invalid video URL: a URL is required; paste a YouTube or TikTok link")
    raw = url.strip()
    if raw.startswith("//"):
        raw = "https:" + raw
    elif "://" not in raw:
        raw = "https://" + raw
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"invalid video URL: unsupported scheme in {url!r}; "
            "expected a YouTube or TikTok URL")
    host = (parsed.hostname or "").lower().rstrip(".")
    if host in _TIKTOK_HOSTS:
        return _validate_tiktok_url(parsed, host, url)
    if host not in _HOSTS:
        raise ValueError(
            f"invalid video URL: unsupported host {host!r}; "
            "expected a YouTube or TikTok URL")
    segments = [s for s in parsed.path.split("/") if s]
    video_id = ""
    if host in ("youtu.be", "www.youtu.be"):
        video_id = segments[0] if segments else ""
    elif parsed.path.rstrip("/") == "/watch":
        video_id = parse_qs(parsed.query).get("v", [""])[0]
    elif len(segments) >= 2 and segments[0] in ("shorts", "live"):
        video_id = segments[1]
    if not _VIDEO_ID_RE.match(video_id or ""):
        raise ValueError(
            f"invalid YouTube URL: missing or invalid video id in {url!r}")
    return f"https://www.youtube.com/watch?v={video_id}"


def validate_youtube_url(url):
    """Back-compat alias: accepts TikTok links too (see validate_video_url)."""
    return validate_video_url(url)


def _parse_ts(token):
    m = _TS_RE.match(token.strip())
    if not m:
        return None
    hours, minutes, seconds, frac = m.groups()
    ms = int((frac or "0").ljust(3, "0")[:3])
    total = ((int(hours or 0) * 3600) + (int(minutes) * 60)
             + int(seconds) + ms / 1000.0)
    return round(total, 3)


def _clean_vtt_line(line):
    line = _TAG_RE.sub(" ", line)
    line = html.unescape(line)
    line = _TS_IN_TEXT_RE.sub(" ", line)
    return re.sub(r"\s+", " ", line).strip()


def parse_vtt(text):
    """Parse WebVTT into [{start,end,text}] (seconds, 3dp).

    Strips tags/inline timestamps, drops empty cues and rolling auto-caption
    duplicates (identical consecutive cues, shorter repeats, a cue extending
    the previous one keeps only the new suffix, and a leading line repeated
    from the previous cue). Consecutive cues with gap <0.4s merge into one.
    """
    raw_cues = []
    times = None
    lines = []

    def flush():
        nonlocal times, lines
        if times is not None:
            raw_cues.append((times[0], times[1], lines))
        times, lines = None, []

    for line in str(text or "").lstrip("\ufeff").splitlines():
        stripped = line.strip()
        if "-->" in stripped:
            start_s, _, end_s = stripped.partition("-->")
            end_tok = end_s.strip().split()[0] if end_s.strip() else ""
            start, end = _parse_ts(start_s), _parse_ts(end_tok)
            if start is None or end is None:
                continue
            flush()
            times = (start, end)
        elif not stripped:
            flush()
        elif times is not None:
            lines.append(stripped)
    flush()

    kept = []
    prev_raw_text, prev_raw_lines = "", []
    for start, end, cue_lines in raw_cues:
        cleaned = [c for c in (_clean_vtt_line(ln) for ln in cue_lines) if c]
        deduped = []
        for ln in cleaned:
            if not deduped or deduped[-1] != ln:
                deduped.append(ln)
        while deduped and prev_raw_lines and deduped[0] == prev_raw_lines[-1]:
            deduped.pop(0)
        raw_text = " ".join(deduped).strip()
        if not raw_text or raw_text == prev_raw_text:
            continue
        if prev_raw_text and prev_raw_text.startswith(raw_text + " "):
            continue
        if prev_raw_text and raw_text.startswith(prev_raw_text + " "):
            effective = raw_text[len(prev_raw_text) + 1:].strip()
        else:
            effective = raw_text
        if not effective:
            continue
        kept.append({"start": start, "end": end, "text": effective})
        prev_raw_text, prev_raw_lines = raw_text, deduped

    merged = []
    for cue in kept:
        if merged and cue["start"] - merged[-1]["end"] < 0.4:
            merged[-1]["end"] = max(merged[-1]["end"], cue["end"])
            merged[-1]["text"] = (merged[-1]["text"] + " " + cue["text"]).strip()
        else:
            merged.append(dict(cue))
    return merged


def segment_scenes(cues):
    """Group cues into scenes [{start,end,text}].

    Break BEFORE a cue when any rule fires (checked against the scene so
    far and the previous cue):
      - gap >= 1.2s, or
      - scene length so far >= 6.0s, or
      - previous cue text ends with . ! ? and gap >= 0.6s.
    """
    scenes, cur = [], None
    prev_end, prev_text = None, ""
    for cue in cues or []:
        start = float(cue.get("start") or 0.0)
        end = float(cue.get("end") or start)
        text = str(cue.get("text") or "").strip()
        if cur is not None:
            gap = start - prev_end
            terminal = prev_text.rstrip("\"'”’")[-1:] in (".", "!", "?")
            if gap >= 1.2 or (prev_end - cur["start"]) >= 6.0 or (terminal and gap >= 0.6):
                scenes.append(cur)
                cur = None
        if cur is None:
            cur = {"start": start, "end": end, "text": text}
        else:
            cur["end"] = max(cur["end"], end)
            cur["text"] = (cur["text"] + " " + text).strip()
        prev_end, prev_text = end, text
    if cur is not None:
        scenes.append(cur)
    return scenes


def _frame_parts(frames):
    colors, descriptions = [], []
    for frame in frames or []:
        color, desc = None, ""
        if isinstance(frame, dict):
            color = frame.get("avg_color") or frame.get("color") or frame.get("rgb")
            desc = frame.get("description") or frame.get("desc") or frame.get("text") or ""
        elif isinstance(frame, (list, tuple)) and len(frame) >= 3 and all(
                isinstance(x, (int, float)) for x in frame[:3]):
            color = frame
        elif isinstance(frame, str):
            desc = frame
        if color:
            try:
                colors.append([int(round(float(c))) for c in list(color)[:3]])
            except (TypeError, ValueError):
                pass
        if desc and str(desc).strip():
            descriptions.append(str(desc).strip())
    return colors, descriptions


ANIMATION_STYLES = ["cinematic", "retro-cel", "painterly", "gothic",
                    "noir", "soft", "chibi", "pixar3d", "stickman",
                    "flat-vector", "claymation", "pixel"]


def _style_vote_from_text(text):
    """Map free text (VLM reply / caption) to one of ANIMATION_STYLES."""
    t = str(text or "").lower().strip()
    if t in ANIMATION_STYLES:
        return t
    checks = [
        ("pixar3d", ("pixar", "3d animation", "3d animated", "cgi animation")),
        ("stickman", ("stickman", "stick figure", "stick-figure")),
        ("flat-vector", ("flat vector", "minimalist", "explainer")),
        ("claymation", ("claymation", "clay animation", "stop-motion",
                        "stop motion", "plasticine")),
        ("pixel", ("pixel art", "pixelart", "16-bit", "8-bit")),
        ("retro-cel", ("retro-cel", "retro cel", "90s anime", "cel-shaded",
                       "hand-drawn cel")),
        ("chibi", ("chibi", "super-deformed", "super deformed", "kawaii")),
        ("noir", ("noir", "film noir", "black and white", "monochrome detective")),
        ("gothic", ("gothic", "dark fantasy")),
        ("painterly", ("painterly", "oil painting", "impasto")),
        ("soft", ("watercolor", "watercolour", "soft pastel", "pastel")),
        ("cinematic", ("cinematic", "photoreal", "3d render", "cgi",
                       "live-action", "live action")),
    ]
    for style, kws in checks:
        if any(k in t for k in kws):
            return style
    return None


def _shot_from_text(text):
    t = str(text or "").lower()
    if any(k in t for k in ("close-up", "closeup", "close up", "face fills",
                            "head and shoulders")):
        return "close-up"
    if any(k in t for k in ("wide shot", "establishing", "full body",
                            "wide angle", "aerial", "landscape view")):
        return "wide"
    if any(k in t for k in ("medium shot", "waist-up", "waist up", "torso",
                            "upper body")):
        return "medium"
    return None


def _vlm_classify_frame(path):
    """One VLM call classifying a frame (style forced-choice + shot + note).

    Returns {"style","shot","note"} or None (VLM unavailable/failure).
    Uses the producer's vision chat path (json_util.oai_chat + image part),
    same as vlm_grade_image, with our own style prompt."""
    try:
        import episode_producer as ep
    except Exception:  # noqa: BLE001 - VLM is optional
        return None
    try:
        if not ep.vlm_available():
            return None
        from json_util import oai_chat, oai_image_part
        import base64 as _b64
        with open(path, "rb") as f:
            b64 = _b64.b64encode(f.read()).decode()
        txt = oai_chat(ep._llm_base(), [{
            "role": "user",
            "content": [
                {"type": "text", "text":
                    "Classify this anime/video frame. Reply ONLY valid JSON: "
                    '{"style": "cinematic|retro-cel|painterly|gothic|noir|soft|chibi|pixar3d|stickman|flat-vector|claymation|pixel", '
                    '"shot": "wide|medium|close-up", "note": "max 8 words on look and palette"}. '
                    "Style guide: cinematic=photoreal/live-action filmic; retro-cel=90s hand-drawn cel; "
                    "painterly=painted/oil; gothic=dark-fantasy ornate; "
                    "noir=high-contrast detective mood; soft=watercolor pastel gentle; "
                    "chibi=cute super-deformed characters; "
                    "pixar3d=smooth Pixar-style 3D movie characters; "
                    "stickman=simple black stick figures on plain background; "
                    "flat-vector=minimalist flat shapes explainer look; "
                    "claymation=plasticine clay stop-motion models; "
                    "pixel=16-bit pixel art with visible chunky pixels."},
                oai_image_part(b64)]}],
            timeout=90, max_tokens=120,
            model=ep._pick_vlm() or ep._llm_model(),
            api_key=ep.CONFIG.get("llm_api_key") or None)
        m = re.search(r"\{.*\}", txt or "", flags=re.DOTALL)
        if not m:
            return None
        data = json.loads(m.group(0))
        if not isinstance(data, dict):
            return None
        return data
    except Exception:  # noqa: BLE001
        return None


def _classify_frames(paths, describer=None, color_fn=None, deadline=None):
    """Aggregate frame color + VLM style votes over sampled frame paths.

    Returns {animation_style, votes, avg_color, brightness, saturation,
    shot_scale, descriptions} with descriptions aligned to `paths`.
    VLM calls are capped at 8 evenly-spaced frames; color is cheap and
    computed for all. describer(path) -> dict|str|None is injectable
    for tests; default is the producer VLM forced-choice call, falling
    back to the captioner descriptions when the VLM is unavailable."""
    import colorsys
    describer = describer or _vlm_classify_frame
    color_fn = color_fn or _frame_avg_color
    paths = list(paths or [])
    colors = []
    for p in paths:
        try:
            c = color_fn(str(p))
        except Exception:  # noqa: BLE001
            c = None
        if c and len(c) >= 3:
            try:
                colors.append([max(0, min(255, int(round(float(x))))) for x in c[:3]])
            except (TypeError, ValueError):
                pass
    avg_color = None
    if colors:
        avg_color = [int(round(sum(c[i] for c in colors) / len(colors)))
                     for i in range(3)]
    votes = {}
    shots = {"wide": 0, "medium": 0, "close-up": 0}
    descriptions = [""] * len(paths)
    if paths:
        if len(paths) <= 8:
            sample_idx = list(range(len(paths)))
        else:
            sample_idx = sorted({round(i * (len(paths) - 1) / 7) for i in range(8)})
        raw = {}
        for i in sample_idx:
            if deadline is not None and time.monotonic() > deadline:
                raw[i] = None  # budget spent: stop starting VLM calls
                continue
            try:
                raw[i] = describer(str(paths[i]))
            except Exception:  # noqa: BLE001
                raw[i] = None
        # Per-frame fallback: sampled frames the VLM missed still get a
        # captioner description (partial VLM coverage must not silently
        # bias the vote to the frames it happened to answer). Skipped
        # past the deadline — the captioner's first load can download
        # a model with no timeout of its own.
        _missing = [i for i in sample_idx if raw.get(i) is None]
        if _missing and (deadline is None or time.monotonic() <= deadline):
            for i, desc in zip(_missing,
                               _describe_frames([paths[i] for i in _missing],
                                                deadline=deadline)):
                if raw.get(i) is None and desc:
                    raw[i] = desc
        for i in sample_idx:
            out = raw.get(i)
            style = shot = None
            if isinstance(out, dict):
                _raw = str(out.get("style") or "").strip().lower()
                _note = str(out.get("note") or "")
                style = _style_vote_from_text(_raw) or _style_vote_from_text(_note)
                s = str(out.get("shot") or "").strip().lower().replace("closeup", "close-up")
                if s in shots:
                    shot = s
                elif s.startswith("medium"):
                    shot = "medium"  # "medium close-up" is a medium shot
                elif "close" in s:
                    shot = "close-up"
                elif "wide" in s or "full" in s:
                    shot = "wide"
                elif "medium" in s:
                    shot = "medium"
                else:
                    shot = _shot_from_text(_note)
                descriptions[i] = _note.strip()
            elif out:
                text = _desc_text(out)
                style = _style_vote_from_text(text)
                shot = _shot_from_text(text)
                descriptions[i] = text
            if style in ANIMATION_STYLES:
                votes[style] = votes.get(style, 0) + 1
            if shot in shots:
                shots[shot] += 1
    winner = None
    if votes:
        winner = max(ANIMATION_STYLES,
                     key=lambda s: (votes.get(s, 0), -ANIMATION_STYLES.index(s)))
        if not votes.get(winner):
            winner = None
    brightness = saturation = None
    if avg_color is not None:
        _h, _s, _v = colorsys.rgb_to_hsv(avg_color[0] / 255, avg_color[1] / 255,
                                         avg_color[2] / 255)
        brightness = round(_v * 100, 1)
        saturation = round(_s * 100, 1)
    return {"animation_style": winner, "votes": votes, "avg_color": avg_color,
            "brightness": brightness, "saturation": saturation,
            "shot_scale": shots, "descriptions": descriptions}


def build_template(meta, scenes, frames=None, frame_style=None):
    """Build the exact template dict from meta + scenes (+ optional frames).

    frames: iterable of [r,g,b] or {"avg_color":[r,g,b],"description":str}.
    frame_style: output of _classify_frames (VLM votes + color stats);
    its animation_style wins over the keyword heuristic when present.
    Settings heuristic (deterministic): beat_min_sec =
    clamp(avg_scene_sec*0.5, 1.0, 8.0) rounded 1dp; animation_style by
    keyword hits in title+hook+sample_descriptions using _STYLE_KEYWORDS
    (dark/night/noir->noir, cute/kawaii->chibi, retro/90s->retro-cel,
    watercolor/soft->soft, gothic/dark fantasy->gothic,
    paint/painterly->painterly, else cinematic); caption_outline by
    avg_color luminance (0.2126R+0.7152G+0.0722B): <64->8, <128->6,
    <192->4, else 2; 5 when no frames/colors. video_style/caption_style
    sections summarize aspect/fps/color/shot-scale and caption settings
    so a saved template describes the source's look, not just pacing.
    """
    meta = meta if isinstance(meta, dict) else {}
    norm_scenes = []
    for s in scenes or []:
        if not isinstance(s, dict):
            continue
        start = float(s.get("start") or 0.0)
        norm_scenes.append({"start": start,
                            "end": float(s.get("end") or start),
                            "text": str(s.get("text") or "")})
    title = str(meta.get("title") or "Untitled")
    hook = norm_scenes[0]["text"][:120] if norm_scenes else ""
    total_scene_sec = sum(max(0.0, s["end"] - s["start"]) for s in norm_scenes)
    avg_scene_sec = total_scene_sec / len(norm_scenes) if norm_scenes else 0.0
    raw_duration = meta.get("duration_s", meta.get("duration"))
    try:
        duration_s = float(raw_duration) if raw_duration else 0.0
    except (TypeError, ValueError):
        duration_s = 0.0
    if duration_s <= 0:
        duration_s = max((s["end"] for s in norm_scenes), default=0.0)
    words = sum(len(s["text"].split()) for s in norm_scenes)
    words_per_sec = words / duration_s if duration_s > 0 else 0.0

    colors, descriptions = _frame_parts(frames)
    if not descriptions:
        meta_descs = meta.get("sample_descriptions")
        if isinstance(meta_descs, list):
            descriptions = [str(d) for d in meta_descs if str(d).strip()]
    avg_color = None
    if colors:
        avg_color = [max(0, min(255, int(round(sum(c[i] for c in colors) / len(colors)))))
                     for i in range(3)]
    fs = frame_style if isinstance(frame_style, dict) else {}
    if avg_color is None and fs.get("avg_color"):
        avg_color = fs["avg_color"]
    if not descriptions and fs.get("descriptions"):
        descriptions = [str(d) for d in fs["descriptions"] if str(d).strip()]

    haystack = " ".join([title, hook] + descriptions).lower()
    animation_style, best = "cinematic", 0
    for style, keywords in _STYLE_KEYWORDS:
        score = sum(haystack.count(kw) for kw in keywords)
        if score > best:
            animation_style, best = style, score
    if fs.get("animation_style") in ANIMATION_STYLES:
        animation_style = fs["animation_style"]  # VLM frame votes win over keywords
    votes = fs.get("votes") if isinstance(fs.get("votes"), dict) else {}
    import colorsys as _colorsys
    if fs.get("brightness") is not None and fs.get("saturation") is not None:
        brightness, saturation = fs["brightness"], fs["saturation"]
    elif avg_color is not None:
        _h, _s, _v = _colorsys.rgb_to_hsv(avg_color[0] / 255, avg_color[1] / 255,
                                          avg_color[2] / 255)
        brightness, saturation = round(_v * 100, 1), round(_s * 100, 1)
    else:
        brightness = saturation = None
    if avg_color is None:
        caption_outline = 5
    else:
        luminance = 0.2126 * avg_color[0] + 0.7152 * avg_color[1] + 0.0722 * avg_color[2]
        caption_outline = 8 if luminance < 64 else 6 if luminance < 128 else 4 if luminance < 192 else 2

    def _dim(key):
        try:
            v = int(float(meta.get(key)))
            return v if v > 0 else None
        except (TypeError, ValueError):
            return None

    width, height = _dim("width"), _dim("height")
    try:
        fps = round(float(meta.get("fps"))) or None
    except (TypeError, ValueError):
        fps = None
    if width and height:
        orientation = "portrait" if height > width else "landscape" if width > height else "square"
        import math as _math
        _g = _math.gcd(width, height)
        _rw, _rh = width // _g, height // _g
        aspect_ratio = f"{_rw}:{_rh}" if _rw <= 32 and _rh <= 32 else f"{width / height:.2f}:1"
    else:
        aspect_ratio, orientation = None, "unknown"
    shot_scale = fs.get("shot_scale") if isinstance(fs.get("shot_scale"), dict) \
        else {"wide": 0, "medium": 0, "close-up": 0}
    margin_v = 320 if orientation == "portrait" else 0
    kinetic = bool(avg_scene_sec and avg_scene_sec < 3.5)

    duration_out = int(duration_s) if float(duration_s).is_integer() else round(duration_s, 3)
    name = slugify(title)[:40].rstrip("-") or "untitled"
    return {
        "name": name,
        "source": {
            "title": title,
            "url": str(meta.get("url") or meta.get("webpage_url") or ""),
            "author": str(meta.get("author") or meta.get("uploader")
                          or meta.get("channel") or ""),
            "duration_s": duration_out,
        },
        "pacing": {
            "scenes": len(norm_scenes),
            "avg_scene_sec": round(avg_scene_sec, 2),
            "words_per_sec": round(words_per_sec, 3),
            "hook": hook,
        },
        "style": {
            "animation_style": animation_style,
            "avg_color": avg_color,
            "brightness": brightness,
            "saturation": saturation,
            "sample_descriptions": descriptions,
            "votes": votes,
        },
        "video_style": {
            "aspect_ratio": aspect_ratio,
            "orientation": orientation,
            "width": width,
            "height": height,
            "fps": fps,
            "avg_color": avg_color,
            "brightness": brightness,
            "saturation": saturation,
            "shot_scale": shot_scale,
        },
        "caption_style": {
            "outline": caption_outline,
            "margin_v": margin_v,
            "kinetic": kinetic,
            "subtitles": True,
        },
        "settings": {
            "beat_min_sec": round(max(1.0, min(8.0, avg_scene_sec * 0.5)), 1),
            "animation_style": animation_style,
            "caption_outline": caption_outline,
            "caption_safe_margin_v": margin_v,
            "kinetic_captions": kinetic,
        },
    }


def _default_runner(cmd, **kwargs):
    kwargs.setdefault("capture_output", True)
    kwargs.setdefault("text", True)
    kwargs.setdefault("timeout", 120)
    return subprocess.run(cmd, **kwargs)


def _stderr_tail(result, limit=500):
    text = (getattr(result, "stderr", "") or "") or (getattr(result, "stdout", "") or "")
    return str(text).strip()[-limit:]


def _run_or_raise(runner, cmd, step):
    try:
        result = runner(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(
            f"yt-dlp timed out during {step} (>{e.timeout}s)") from e
    except FileNotFoundError as e:
        raise RuntimeError(f"yt-dlp failed during {step}: yt-dlp not found ({e})") from e
    except OSError as e:
        raise RuntimeError(f"yt-dlp failed during {step}: {e}") from e
    if getattr(result, "returncode", 1) != 0:
        _tail = _stderr_tail(result)
        _hint = ""
        if re.search(r"ip blocked|too many requests|rate.?limit|\b429\b", _tail, re.I):
            _hint = (" — the host appears to be rate-limiting or IP-blocking "
                     "this network; retry later or try a different link")
        raise RuntimeError(
            f"yt-dlp failed during {step} (exit {result.returncode}): "
            f"{_tail}{_hint}")
    return result


def _run_best_effort(runner, cmd, timeout=120):
    try:
        result = runner(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception:  # noqa: BLE001 - frames are optional by design
        return None
    return result if getattr(result, "returncode", 1) == 0 else None


def _desc_text(out):
    if out is None:
        return ""
    if isinstance(out, dict):
        parts = []
        if out.get("grade"):
            parts.append(f"grade {out['grade']}")
        issues = out.get("issues") or []
        if isinstance(issues, (list, tuple)) and issues:
            parts.append("; ".join(str(i) for i in issues))
        return "; ".join(parts)
    if isinstance(out, (list, tuple)):
        return " ".join(str(x) for x in out).strip()
    return str(out).strip()


def _describe_frames(paths, deadline=None):
    """Best-effort per-frame descriptions; [""]*len(paths) on any failure.

    Producer grep: episode_producer has no _vlm_describe_image; it has
    vlm_grade_image(img_path, context) -> dict|None, and
    pipeline.captioner.describe_image(image) -> str. Try the requested
    producer names first, then captioner, then vlm_grade_image.
    """
    results = [""] * len(paths)
    if not paths:
        return results
    ep = None
    try:
        import episode_producer as ep  # lazy: heavy producer import
    except Exception:  # noqa: BLE001 - description is optional
        ep = None
    fn = None
    if ep is not None:
        for attr in ("_vlm_describe_image", "describe_image", "_describe_image"):
            cand = getattr(ep, attr, None)
            if callable(cand):
                fn = cand
                break
    if fn is not None:
        for i, path in enumerate(paths):
            if deadline is not None and time.monotonic() > deadline:
                break  # captioner calls have no timeout of their own
            try:
                results[i] = _desc_text(fn(str(path)))
            except Exception:  # noqa: BLE001
                results[i] = ""
        return results
    try:
        from pipeline.captioner import describe_image as cap_fn
    except Exception:  # noqa: BLE001
        cap_fn = None
    if callable(cap_fn):
        for i, path in enumerate(paths):
            if deadline is not None and time.monotonic() > deadline:
                break
            try:
                results[i] = _desc_text(cap_fn(str(path)))
            except Exception:  # noqa: BLE001
                results[i] = ""
        return results
    grade_fn = getattr(ep, "vlm_grade_image", None) if ep is not None else None
    if callable(grade_fn):
        for i, path in enumerate(paths):
            if deadline is not None and time.monotonic() > deadline:
                break
            try:
                results[i] = _desc_text(
                    grade_fn(str(path), "scene frame: describe this image briefly"))
            except Exception:  # noqa: BLE001
                results[i] = ""
    return results


def _frame_avg_color(path):
    try:
        from PIL import Image  # lazy: optional dependency
    except ImportError:
        return None
    try:
        with Image.open(path) as img:
            px = img.convert("RGB").resize((1, 1)).getpixel((0, 0))
        return [int(round(float(c))) for c in px[:3]]
    except Exception:  # noqa: BLE001 - corrupt frame shouldn't fail analyze
        return None


# Hard budget for one analyze(): the UI aborts at 900s, so the server
# must stop starting new work well before that and still return the
# template from whatever it has (frames are best-effort throughout).
ANALYZE_BUDGET_S = 780

# Concurrent classify refcount (analyze endpoints run in a threadpool):
# the VLM-restore thread must not swap the profile out from under a
# second in-flight classify.
_CLASSIFY_LOCK = threading.Lock()
_CLASSIFY_COUNT = 0


def analyze(url, include_frames=False, runner=None, workdir=None):
    """Analyze a YouTube URL into a template dict (see build_template)."""
    _deadline = time.monotonic() + ANALYZE_BUDGET_S
    normalized = validate_video_url(url)
    _is_tiktok = "tiktok.com" in (urlparse(normalized).hostname or "")
    # TikTok serves an anti-bot challenge page to plain yt-dlp requests
    # ("Unexpected response from webpage request", reproduced live);
    # Chrome impersonation via curl_cffi passes it. YouTube unaffected.
    _tt_args = ["--impersonate", "chrome"] if _is_tiktok else []
    # Spawn yt-dlp as a module, not the Scripts launcher: the desktop
    # sidecar build deletes python/Scripts/* (launchers included), which
    # silently killed clone in the shipped build. The yt_dlp package
    # itself always ships via requirements.
    _yt = [sys.executable, "-m", "yt_dlp"]
    runner = runner or _default_runner
    own_tmp = workdir is None
    tmp = Path(tempfile.mkdtemp(prefix="clone_")) if own_tmp else Path(workdir)
    if not own_tmp:
        tmp.mkdir(parents=True, exist_ok=True)
    try:
        meta_res = _run_or_raise(
            runner,
            [*_yt, *_tt_args, "--dump-json", "--no-playlist", "--no-warnings", normalized],
            "metadata")
        try:
            raw_meta = json.loads(getattr(meta_res, "stdout", "") or "")
        except (TypeError, ValueError) as e:
            raise RuntimeError(
                f"yt-dlp failed during metadata: invalid --dump-json output: {e}") from e
        if not isinstance(raw_meta, dict):
            raise RuntimeError("yt-dlp failed during metadata: expected a JSON object")

        _subs_cmd = [*_yt, *_tt_args, "--skip-download", "--write-auto-subs",
                     "--write-subs", "--sub-format", "vtt/best",
                     "--sub-langs", "en.*", "-o", str(tmp / "%(id)s.%(ext)s"),
                     normalized]
        if _is_tiktok:
            # Best-effort: a nonzero subs exit (rate-limit, 403) must not
            # defeat the no-captions degradation below — frames don't
            # need subs. YouTube keeps the hard error (pacing source).
            _run_best_effort(runner, _subs_cmd, timeout=120)
        else:
            _run_or_raise(runner, _subs_cmd, "captions")
        # Prefer an en-named track for this video id; yt-dlp was asked for
        # en.* only, so any other .vtt it produced is still an en track.
        video_id = "" if _is_tiktok else normalized.rsplit("v=", 1)[-1]
        all_vtts = sorted(tmp.glob("*.vtt"))
        en_vtts = [p for p in all_vtts
                   if ".en." in p.name.lower() or ".en-" in p.name.lower()
                   or p.name.lower().startswith("en.")]
        candidates = en_vtts or all_vtts
        preferred = [p for p in candidates
                     if video_id and p.name.startswith(video_id)]
        # TikTok videos usually carry no caption track: degrade to a
        # frames/metadata-only template instead of failing outright.
        # YouTube keeps the hard "no captions" error (pacing source).
        if not candidates:
            if not _is_tiktok:
                raise ValueError(f"no captions found for {normalized}")
            cues = []
        else:
            cues = parse_vtt((preferred or candidates)[0].read_text(
                encoding="utf-8-sig", errors="replace"))
            if not cues and not _is_tiktok:
                raise ValueError(
                    f"no captions found for {normalized} (empty subtitle track)")
        scenes = segment_scenes(cues)

        meta = {
            "title": str(raw_meta.get("title") or "Untitled"),
            "url": normalized,
            "author": str(raw_meta.get("author") or raw_meta.get("uploader")
                          or raw_meta.get("channel") or ""),
            "duration_s": raw_meta.get("duration") or 0,
            "width": raw_meta.get("width"),
            "height": raw_meta.get("height"),
            "fps": raw_meta.get("fps"),
        }

        frame_infos = None
        frame_style = None
        if include_frames:
            frame_infos = []  # best effort: any failure still returns a template
            vid = tmp / "vid.mp4"
            _remain = _deadline - time.monotonic()
            dl = None
            if _remain > 240:  # else no budget left to classify anything
                # TikTok formats are single-file portrait (576x1024+):
                # the YouTube <=480p filter would match nothing there.
                _fmt = "best[height<=1280]/best" if _is_tiktok else \
                    "bv*[height<=480]+ba/b[height<=480]"
                dl = _run_best_effort(
                    runner,
                    [*_yt, *_tt_args, "-f", _fmt, "--max-filesize", "800M",
                     "--merge-output-format", "mp4", "-o", str(vid), normalized],
                    timeout=max(60, min(600, int(_remain) - 180)))
            if dl is not None and vid.is_file():
                if scenes:
                    if len(scenes) <= 12:
                        picked = list(range(len(scenes)))
                    else:
                        picked = sorted({round(i * (len(scenes) - 1) / 11)
                                         for i in range(12)})
                    mids = [(scenes[i]["start"] + scenes[i]["end"]) / 2
                            for i in picked]
                else:
                    # No captions (TikTok): sample evenly across duration.
                    try:
                        _dur = float(meta.get("duration_s") or 0)
                    except (TypeError, ValueError):
                        _dur = 0.0
                    mids = [_dur * (i + 0.5) / 12 for i in range(12)] if _dur > 0 else []
                frame_paths = []
                for idx, mid in enumerate(mids):
                    if time.monotonic() > _deadline - 120:
                        break  # keep time to classify what we have
                    fp = tmp / f"frame_{idx:03d}.jpg"
                    res = _run_best_effort(
                        runner,
                        ["ffmpeg", "-y", "-ss", f"{mid:.3f}", "-i", str(vid),
                         "-frames:v", "1", str(fp)])
                    if res is not None and fp.is_file():
                        frame_paths.append(fp)
                # Ensure the vision profile is resident BEFORE classifying:
                # _vlm_classify_frame only checks vlm_available(), and in
                # steady state :8080 serves the TEXT model, so without this
                # every vote silently fell back to BLIP captions (caught in
                # the closing quality pass). ensure_vlm refuses when a
                # sibling render owns the machine; failure is non-fatal.
                _ep = None
                _swapped_vlm = False
                if frame_paths and time.monotonic() < _deadline - 200:
                    try:
                        import episode_producer as _ep
                        _was_vlm = _ep.vlm_available()
                        _swapped_vlm = bool(_ep.ensure_vlm()) and not _was_vlm
                    except Exception:  # noqa: BLE001 - classify degrades gracefully
                        _ep = None
                        _swapped_vlm = False
                # Style classification (animation/video/caption look) from
                # the actual frames; descriptions ride along aligned.
                global _CLASSIFY_COUNT
                with _CLASSIFY_LOCK:
                    _CLASSIFY_COUNT += 1
                try:
                    frame_style = _classify_frames(frame_paths, deadline=_deadline)
                finally:
                    with _CLASSIFY_LOCK:
                        _CLASSIFY_COUNT -= 1
                if _swapped_vlm and _ep is not None:
                    # Return the text profile on a daemon thread so the
                    # 180s restore poll never eats the caller's budget;
                    # without this the VLM squats :8080 until next render.
                    # Guarded by the classify refcount: a second concurrent
                    # clone may be classifying right now (its own restore
                    # won't fire — it found the VLM already resident), so
                    # this thread WAITS for the count to drain, then
                    # re-checks sibling-render/liveness before swapping.
                    def _restore_text(_ep=_ep):
                        try:
                            for _ in range(36):
                                with _CLASSIFY_LOCK:
                                    if _CLASSIFY_COUNT <= 0:
                                        break
                                time.sleep(5)
                            # A classify that outlived the wait (or a new
                            # one that started after it) must not lose its
                            # model mid-flight: leave the VLM resident for
                            # the next render's ensure_llm to swap back.
                            with _CLASSIFY_LOCK:
                                if _CLASSIFY_COUNT > 0:
                                    return
                            if _ep._sibling_render_live() or not _ep.vlm_available():
                                return
                            _ep.ensure_llm()
                        except Exception:  # noqa: BLE001 - best-effort restore
                            pass
                    threading.Thread(target=_restore_text, daemon=True,
                                       name="clone-restore-llm").start()
                for fp, desc in zip(frame_paths,
                                    frame_style.get("descriptions") or []):
                    info = {}
                    color = _frame_avg_color(fp)
                    if color is not None:
                        info["avg_color"] = color
                    if desc:
                        info["description"] = desc
                    frame_infos.append(info)
        return build_template(meta, scenes, frames=frame_infos,
                              frame_style=frame_style)
    finally:
        if own_tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def _safe_template_name(name, enforce_length=True):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("template name is required")
    cleaned = name.strip()
    # Length cap gates NEW saves only: templates saved before the cap
    # must remain loadable.
    if enforce_length and len(cleaned) > 100:
        raise ValueError(f"template name is too long (max 100 characters): {name!r}")
    if (cleaned in (".", "..") or ".." in cleaned or "/" in cleaned
            or "\\" in cleaned or "\x00" in cleaned
            or Path(cleaned).name != cleaned):
        raise ValueError(f"invalid template name: {name!r}")
    if cleaned.split(".")[0].upper() in (
            {"CON", "PRN", "AUX", "NUL"}
            | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}):
        raise ValueError(f"invalid template name (Windows reserved): {name!r}")
    return cleaned


def _root(root):
    """Layout root for templates/. None (the uvicorn default launch passes
    create_app(root=None)) means this install's root: anime_app's parent.
    Caught live: Path(None) crashed save/list/load with a 500."""
    return Path(root) if root else Path(__file__).resolve().parent.parent


def save_template(root, template):
    """Write <root>/templates/<name>.json atomically; return {name,path}."""
    if not isinstance(template, dict) or not template.get("name") \
            or not isinstance(template.get("settings"), dict):
        raise ValueError("template must be a dict with name and dict settings")
    name = _safe_template_name(template["name"])
    dest_dir = _root(root) / "templates"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{name}.json"
    # Unique tmp per write: concurrent saves of the same name must not
    # share one scratch file (fixed name + Windows replace = clobber).
    tmp_file = dest_dir / f".{name}.json.{uuid.uuid4().hex}.tmp"
    try:
        tmp_file.write_text(json.dumps(template, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        # Windows denies replace while a peer save is mid-replace on
        # the same dest: brief retries let every writer land its tmp.
        for attempt in range(20):
            try:
                tmp_file.replace(dest)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except OSError:
        try:
            tmp_file.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return {"name": name, "path": f"templates/{name}.json"}


def load_template(root, name):
    cleaned = _safe_template_name(name, enforce_length=False)
    path = _root(root) / "templates" / f"{cleaned}.json"
    if not path.is_file():
        raise FileNotFoundError(f"template not found: {cleaned}")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as e:
        raise ValueError(f"invalid template json for {cleaned!r}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"invalid template for {cleaned!r}: expected a JSON object")
    return data


def list_templates(root):
    dest_dir = _root(root) / "templates"
    if not dest_dir.is_dir():
        return []
    out = []
    for path in sorted(dest_dir.glob("*.json"), key=lambda p: p.name):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        name = path.stem  # canonical: load-by-name uses the filename, not body name
        source = data.get("source") if isinstance(data.get("source"), dict) else {}
        title = str(source.get("title") or data.get("title") or name)
        out.append({"name": name, "title": title, "path": f"templates/{path.name}"})
    return out
