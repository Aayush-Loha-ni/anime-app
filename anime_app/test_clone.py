"""Tests for clone.py. Run: cd anime_app && python -m unittest test_clone -v

A fake runner stands in for yt-dlp/ffmpeg: it returns canned metadata and
writes a canned VTT file, so no real process, download, or GPU is involved.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # anime_app/ on path

import clone

VID = "dQw4w9WgXcQ"
WATCH = f"https://www.youtube.com/watch?v={VID}"

VTT_FIXTURE = """WEBVTT

00:00:00.000 --> 00:00:01.000
<v Speaker>Hello <b>world</b></v>

00:00:01.100 --> 00:00:02.000
Hello world

00:00:02.100 --> 00:00:03.000
Hello world again

00:00:03.100 --> 00:00:04.000
<c></c>

00:00:05.000 --> 00:00:06.000
line <00:00:05.500>four

00:00:06.100 --> 00:00:07.000
line four five
"""

ROLLING_VTT = """WEBVTT

00:00:00.000 --> 00:00:01.000
first line
second line

00:00:01.100 --> 00:00:02.000
second line
third line
"""


class FakeResult:
    """Runner result stand-in (no real process machinery imported here)."""

    def __init__(self, cmd, returncode, stdout="", stderr=""):
        self.args = cmd
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def make_analyze_runner(mode="ok"):
    """mode: ok | no_captions | dump_fail | subs_fail | missing | frames_fail"""
    calls = []

    def runner(cmd, capture_output=True, text=True, **kw):
        calls.append(list(cmd))
        if mode == "missing":
            raise FileNotFoundError("yt-dlp not found")
        if "--dump-json" in cmd:
            if mode == "dump_fail":
                return FakeResult(cmd, 1, stderr="unable to download video: boom")
            meta = {"id": VID, "title": "Dark Night Journey",
                    "uploader": "Maker", "duration": 16}
            return FakeResult(cmd, 0, stdout=json.dumps(meta))
        if "--sub-format" in cmd:
            if mode == "subs_fail":
                return FakeResult(cmd, 1, stderr="no subtitles available")
            if mode == "no_captions":
                return FakeResult(cmd, 0)
            pattern = cmd[cmd.index("-o") + 1]
            out = Path(pattern.replace("%(id)s", VID).replace("%(ext)s", "en.vtt"))
            out.parent.mkdir(parents=True, exist_ok=True)
            vtt = ("WEBVTT\n\n"
                   "00:00:00.000 --> 00:00:02.000\nHello world\n\n"
                   "00:00:02.200 --> 00:00:04.000\nsecond line here\n\n"
                   "00:00:10.000 --> 00:00:12.000\nLater scene text\n")
            out.write_text(vtt, encoding="utf-8")
            return FakeResult(cmd, 0)
        if "--merge-output-format" in cmd:
            if mode == "frames_fail":
                return FakeResult(cmd, 1, stderr="403 forbidden")
            out = Path(cmd[cmd.index("-o") + 1])
            out.write_bytes(b"fake-mp4-bytes")
            return FakeResult(cmd, 0)
        raise AssertionError(f"unexpected cmd: {cmd}")

    runner.calls = calls
    return runner


class UrlTests(unittest.TestCase):
    def test_valid_forms_normalize_to_watch_url(self):
        cases = [
            f"https://www.youtube.com/watch?v={VID}",
            f"https://youtube.com/watch?v={VID}&list=PLx&t=10s",
            f"http://m.youtube.com/watch?v={VID}",
            f"https://music.youtube.com/watch?v={VID}",
            f"https://youtu.be/{VID}?si=abc123",
            f"https://www.youtube.com/shorts/{VID}",
            f"https://www.youtube.com/live/{VID}?feature=shared",
            f"www.youtube.com/watch?v={VID}",
            f"youtu.be/{VID}",
        ]
        for url in cases:
            with self.subTest(url=url):
                self.assertEqual(clone.validate_youtube_url(url), WATCH)

    def test_tiktok_forms(self):
        cases = [
            ("https://www.tiktok.com/@maker/video/7312345678901234567",
             "https://www.tiktok.com/@maker/video/7312345678901234567"),
            ("https://tiktok.com/@maker/video/7312345678901234567?is_from_webapp=1",
             "https://www.tiktok.com/@maker/video/7312345678901234567"),
            ("https://vt.tiktok.com/ZSjAbCdEf/",
             "https://vt.tiktok.com/ZSjAbCdEf"),
            ("https://vm.tiktok.com/ZM9xK2pQ/",
             "https://vm.tiktok.com/ZM9xK2pQ"),
            ("https://www.tiktok.com/t/ZSjAbCdEf/?x=1",
             "https://www.tiktok.com/t/ZSjAbCdEf"),
            ("www.tiktok.com/@maker/video/7312345678901234567",
             "https://www.tiktok.com/@maker/video/7312345678901234567"),
            ("https://m.tiktok.com/@maker/VIDEO/7312345678901234567",
             "https://www.tiktok.com/@maker/video/7312345678901234567"),
            ("https://www.tiktok.com./@maker/video/7312345678901234567",
             "https://www.tiktok.com/@maker/video/7312345678901234567"),
        ]
        for url, expected in cases:
            with self.subTest(url=url):
                self.assertEqual(clone.validate_video_url(url), expected)

    def test_tiktok_rejects_bad_forms(self):
        bad = [
            "https://www.tiktok.com/@maker",
            "https://www.tiktok.com/@maker/video/",
            "https://www.tiktok.com/@maker/video/notanumber",
            "https://www.tiktok.com/@maker/photo/7312345678901234567",
            "https://vt.tiktok.com/",
            "https://tiktok.com.evil.com/@maker/video/7312345678901234567",
        ]
        for url in bad:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    clone.validate_video_url(url)

    def test_rejects_non_youtube_and_malformed(self):
        bad = [
            "", "   ", None, "not a url", "hello",
            "https://vimeo.com/123456",
            "https://www.youtube.com/watch",
            "https://www.youtube.com/watch?v=",
            "https://www.youtube.com/@somechannel",
            "https://youtube.com.evil.com/watch?v=" + VID,
            "https://youtu.be/",
            "ftp://www.youtube.com/watch?v=" + VID,
            f"/watch?v={VID}",
        ]
        for url in bad:
            with self.subTest(url=url):
                with self.assertRaises(ValueError) as cm:
                    clone.validate_youtube_url(url)
                self.assertIn("YouTube", str(cm.exception))


class SlugifyTests(unittest.TestCase):
    def test_slugify_basics_and_empty_fallback(self):
        self.assertEqual(clone.slugify("Hello, World! 2024"), "hello-world-2024")
        self.assertEqual(clone.slugify("!!!"), "untitled")
        self.assertEqual(clone.slugify(""), "untitled")


class ParseVttTests(unittest.TestCase):
    def test_tags_dups_rolling_empty_and_gap_merge(self):
        self.assertEqual(clone.parse_vtt(VTT_FIXTURE), [
            {"start": 0.0, "end": 1.0, "text": "Hello world"},
            {"start": 2.1, "end": 3.0, "text": "again"},
            {"start": 5.0, "end": 7.0, "text": "line four five"},
        ])

    def test_rolling_two_line_cues_drop_repeated_line(self):
        self.assertEqual(clone.parse_vtt(ROLLING_VTT), [
            {"start": 0.0, "end": 2.0,
             "text": "first line second line third line"},
        ])

    def test_short_timestamp_form_and_empty_input(self):
        text = "WEBVTT\n\n00:01.500 --> 00:02.500\nShort form\n"
        self.assertEqual(clone.parse_vtt(text),
                         [{"start": 1.5, "end": 2.5, "text": "Short form"}])
        self.assertEqual(clone.parse_vtt(""), [])
        self.assertEqual(clone.parse_vtt("WEBVTT\n"), [])


class SegmentScenesTests(unittest.TestCase):
    def test_small_gap_without_terminal_stays_together(self):
        cues = [{"start": 0.0, "end": 2.0, "text": "Hello there"},
                {"start": 2.3, "end": 4.0, "text": "still going"}]
        self.assertEqual(clone.segment_scenes(cues),
                         [{"start": 0.0, "end": 4.0,
                           "text": "Hello there still going"}])

    def test_gap_at_least_1_2_seconds_splits(self):
        cues = [{"start": 0.0, "end": 2.0, "text": "Hello there"},
                {"start": 3.2, "end": 5.0, "text": "next part"}]
        self.assertEqual(len(clone.segment_scenes(cues)), 2)

    def test_terminal_punctuation_with_gap_at_least_0_6_splits(self):
        cues = [{"start": 0.0, "end": 2.0, "text": "Hello there."},
                {"start": 2.6, "end": 4.0, "text": "next part"}]
        self.assertEqual(len(clone.segment_scenes(cues)), 2)
        # Same terminal cue but gap 0.5: no split.
        cues[1] = {"start": 2.5, "end": 4.0, "text": "next part"}
        self.assertEqual(len(clone.segment_scenes(cues)), 1)

    def test_scene_length_at_least_6_seconds_splits(self):
        cues = [{"start": 20.0, "end": 23.0, "text": "alpha"},
                {"start": 23.0, "end": 26.0, "text": "beta"},
                {"start": 26.0, "end": 29.0, "text": "gamma"},
                {"start": 29.0, "end": 31.0, "text": "delta"}]
        self.assertEqual(clone.segment_scenes(cues), [
            {"start": 20.0, "end": 26.0, "text": "alpha beta"},
            {"start": 26.0, "end": 31.0, "text": "gamma delta"},
        ])

    def test_empty_cues(self):
        self.assertEqual(clone.segment_scenes([]), [])


class ClassifyFramesTests(unittest.TestCase):
    def test_votes_shots_and_color_stats(self):
        outs = iter([
            {"style": "noir", "shot": "close-up", "note": "dark alley rain"},
            {"style": "noir", "shot": "wide", "note": "city night wide"},
            {"style": "cinematic", "shot": "medium", "note": "street scene"},
        ])
        summary = clone._classify_frames(
            ["a.jpg", "b.jpg", "c.jpg"],
            describer=lambda p: next(outs),
            color_fn=lambda p: [255, 0, 0])
        self.assertEqual(summary["animation_style"], "noir")
        self.assertEqual(summary["votes"], {"noir": 2, "cinematic": 1})
        self.assertEqual(summary["shot_scale"],
                         {"wide": 1, "medium": 1, "close-up": 1})
        self.assertEqual(summary["avg_color"], [255, 0, 0])
        self.assertEqual(summary["brightness"], 100.0)
        self.assertEqual(summary["saturation"], 100.0)
        self.assertEqual(summary["descriptions"],
                         ["dark alley rain", "city night wide", "street scene"])

    def test_note_text_votes_and_medium_close_up_is_medium(self):
        summary = clone._classify_frames(
            ["a.jpg"],
            describer=lambda p: {"style": "", "shot": "medium close-up",
                                 "note": "stick figure hero pose"},
            color_fn=lambda p: [10, 20, 30])
        self.assertEqual(summary["votes"], {"stickman": 1})
        self.assertEqual(summary["shot_scale"]["medium"], 1)

    def test_deadline_skips_describer_and_fallback(self):
        import time as _time
        calls = []
        summary = clone._classify_frames(
            ["a.jpg", "b.jpg"],
            describer=lambda p: calls.append(p),
            color_fn=lambda p: [10, 20, 30],
            deadline=_time.monotonic() - 1)
        self.assertEqual(calls, [])
        self.assertEqual(summary["votes"], {})
        self.assertEqual(summary["avg_color"], [10, 20, 30])

    def test_frame_style_wins_and_derives_video_caption_style(self):
        tpl = clone.build_template(
            {"title": "Plain Day", "duration_s": 100, "width": 720,
             "height": 1280, "fps": 30},
            [{"start": 0.0, "end": 2.0, "text": "quick beat one"},
             {"start": 2.0, "end": 4.0, "text": "quick beat two"}],
            frame_style={"animation_style": "chibi", "votes": {"chibi": 3},
                         "avg_color": [240, 220, 200], "brightness": 94.1,
                         "saturation": 16.7,
                         "shot_scale": {"wide": 0, "medium": 1, "close-up": 2},
                         "descriptions": ["cute character smiling"]})
        self.assertEqual(tpl["settings"]["animation_style"], "chibi")
        self.assertEqual(tpl["video_style"]["aspect_ratio"], "9:16")
        self.assertEqual(tpl["video_style"]["orientation"], "portrait")
        self.assertEqual(tpl["video_style"]["fps"], 30)
        self.assertEqual(tpl["caption_style"]["margin_v"], 320)
        self.assertEqual(tpl["settings"]["caption_safe_margin_v"], 320)
        self.assertTrue(tpl["settings"]["kinetic_captions"])  # avg 2s scenes
        self.assertEqual(tpl["style"]["brightness"], 94.1)


class BuildTemplateTests(unittest.TestCase):
    def test_pacing_math_and_exact_shape(self):
        meta = {"title": "Plain Journey", "url": WATCH,
                "author": "Maker", "duration_s": 48}
        scenes = [
            {"start": 0.0, "end": 6.0,
             "text": "one two three four five six seven eight nine ten "
                     "eleven twelve"},
            {"start": 6.0, "end": 16.0,
             "text": "thirteen fourteen fifteen sixteen seventeen eighteen "
                     "nineteen twenty twentyone twentytwo twentythree "
                     "twentyfour"},
        ]
        # Hand-computed: durations 6+10 -> avg 8.0; 24 words / 48s -> 0.5.
        tpl = clone.build_template(meta, scenes)
        self.assertEqual(set(tpl), {"name", "source", "pacing", "style",
                                    "video_style", "caption_style", "settings"})
        self.assertEqual(tpl["name"], "plain-journey")
        self.assertEqual(tpl["source"], {"title": "Plain Journey", "url": WATCH,
                                         "author": "Maker", "duration_s": 48})
        self.assertEqual(tpl["pacing"], {
            "scenes": 2, "avg_scene_sec": 8.0, "words_per_sec": 0.5,
            "hook": scenes[0]["text"]})
        self.assertEqual(tpl["style"], {
            "animation_style": "cinematic", "avg_color": None,
            "brightness": None, "saturation": None,
            "sample_descriptions": [], "votes": {}})
        self.assertEqual(tpl["video_style"], {
            "aspect_ratio": None, "orientation": "unknown", "width": None,
            "height": None, "fps": None, "avg_color": None,
            "brightness": None, "saturation": None,
            "shot_scale": {"wide": 0, "medium": 0, "close-up": 0}})
        self.assertEqual(tpl["caption_style"], {
            "outline": 5, "margin_v": 0, "kinetic": False, "subtitles": True})
        self.assertEqual(tpl["settings"], {"beat_min_sec": 4.0,
                                           "animation_style": "cinematic",
                                           "caption_outline": 5,
                                           "caption_safe_margin_v": 0,
                                           "kinetic_captions": False})

    def test_hook_truncated_and_duration_falls_back_to_scenes(self):
        text = " ".join(["word"] * 40)  # 199 chars, 40 words
        tpl = clone.build_template(
            {"title": "Hook Test"},
            [{"start": 0.0, "end": 20.0, "text": text}])
        self.assertEqual(len(tpl["pacing"]["hook"]), 120)
        self.assertEqual(tpl["pacing"]["hook"], text[:120])
        self.assertEqual(tpl["source"]["duration_s"], 20)
        self.assertEqual(tpl["pacing"]["words_per_sec"], 2.0)
        self.assertEqual(tpl["settings"]["beat_min_sec"], 8.0)  # clamped high

    def test_beat_clamped_low_and_cute_is_chibi(self):
        tpl = clone.build_template(
            {"title": "Cute Kawaii Picnic", "duration_s": 100},
            [{"start": 0.0, "end": 1.0, "text": "cute day"},
             {"start": 1.0, "end": 2.0, "text": "more fun"}])
        self.assertEqual(tpl["settings"]["animation_style"], "chibi")
        self.assertEqual(tpl["settings"]["beat_min_sec"], 1.0)  # 0.5 clamped

    def test_dark_night_keywords_are_noir_and_beat_clamped_high(self):
        tpl = clone.build_template(
            {"title": "Dark Night Noir", "duration_s": 1000},
            [{"start": 0.0, "end": 100.0, "text": "dark alley"}])
        self.assertEqual(tpl["settings"]["animation_style"], "noir")
        self.assertEqual(tpl["settings"]["beat_min_sec"], 8.0)

    def test_style_keyword_table(self):
        cases = [
            ("Retro 90s Adventure", "retro-cel"),
            ("Watercolor Soft Dreams", "soft"),
            ("Painterly Paint World", "painterly"),
            ("Gothic Dark Fantasy Tale", "gothic"),
            ("Pixar 3D Animation Tale", "pixar3d"),
            ("Stickman Stick Figure Battle", "stickman"),
            ("Minimalist Explainer Flat Vector", "flat-vector"),
            ("Claymation Stop Motion", "claymation"),
            ("16-bit Pixel Art Quest", "pixel"),
            ("A Plain Documentary", "cinematic"),
        ]
        for title, expected in cases:
            with self.subTest(title=title):
                tpl = clone.build_template(
                    {"title": title, "duration_s": 8},
                    [{"start": 0.0, "end": 4.0, "text": "some words here"}])
                self.assertEqual(tpl["settings"]["animation_style"], expected)

    def test_frames_give_avg_color_descriptions_and_outline(self):
        frames = [{"avg_color": [10, 20, 30], "description": "a sunny beach"},
                  {"avg_color": [30, 40, 50], "description": "bright sky"}]
        tpl = clone.build_template(
            {"title": "Plain Trip", "duration_s": 8},
            [{"start": 0.0, "end": 4.0, "text": "some words here"}],
            frames=frames)
        self.assertEqual(tpl["style"]["avg_color"], [20, 30, 40])
        self.assertEqual(tpl["style"]["sample_descriptions"],
                         ["a sunny beach", "bright sky"])
        # luminance ~28.6 -> darkest band -> outline 8; no style keywords.
        self.assertEqual(tpl["settings"]["caption_outline"], 8)
        self.assertEqual(tpl["settings"]["animation_style"], "cinematic")

    def test_plain_color_frames_average(self):
        tpl = clone.build_template(
            {"title": "Plain", "duration_s": 8},
            [{"start": 0.0, "end": 4.0, "text": "some words here"}],
            frames=[(0, 0, 0), (100, 150, 200)])
        self.assertEqual(tpl["style"]["avg_color"], [50, 75, 100])
        self.assertEqual(tpl["settings"]["caption_outline"], 6)  # lum ~125

    def test_long_title_name_truncated_to_40(self):
        tpl = clone.build_template(
            {"title": " ".join(["word"] * 20), "duration_s": 8},
            [{"start": 0.0, "end": 4.0, "text": "some words here"}])
        self.assertEqual(tpl["name"], "-".join(["word"] * 8))
        self.assertLessEqual(len(tpl["name"]), 40)


class AnalyzeTests(unittest.TestCase):
    def test_analyze_with_fake_runner(self):
        runner = make_analyze_runner()
        with tempfile.TemporaryDirectory() as td:
            tpl = clone.analyze(f"https://youtu.be/{VID}", runner=runner,
                                workdir=str(Path(td) / "work"))
        self.assertEqual(set(tpl), {"name", "source", "pacing", "style",
                                    "video_style", "caption_style", "settings"})
        self.assertEqual(tpl["name"], "dark-night-journey")
        self.assertEqual(tpl["source"], {"title": "Dark Night Journey",
                                         "url": WATCH, "author": "Maker",
                                         "duration_s": 16})
        self.assertEqual(tpl["pacing"]["scenes"], 2)
        self.assertEqual(tpl["pacing"]["hook"], "Hello world second line here")
        self.assertEqual(tpl["style"]["animation_style"], "noir")
        self.assertEqual(tpl["style"]["avg_color"], None)
        self.assertEqual(tpl["style"]["sample_descriptions"], [])
        self.assertEqual(tpl["settings"]["animation_style"], "noir")
        joined = [" ".join(c) for c in runner.calls]
        self.assertTrue(any("--dump-json" in c for c in joined), joined)
        self.assertTrue(any("--write-auto-subs" in c for c in joined), joined)
        self.assertTrue(all(c[-1] == WATCH for c in runner.calls), runner.calls)

    def test_analyze_frames_failure_is_best_effort(self):
        runner = make_analyze_runner(mode="frames_fail")
        with tempfile.TemporaryDirectory() as td:
            tpl = clone.analyze(WATCH, include_frames=True, runner=runner,
                                workdir=str(Path(td) / "work"))
        self.assertEqual(tpl["style"]["avg_color"], None)
        self.assertEqual(tpl["style"]["sample_descriptions"], [])
        self.assertEqual(tpl["pacing"]["scenes"], 2)

    def test_tiktok_without_captions_still_analyzes(self):
        # TikTok videos usually have no caption track: analyze must
        # degrade to a frames/metadata template (scenes=0), not raise.
        url = "https://www.tiktok.com/@maker/video/7312345678901234567"
        runner = make_analyze_runner("no_captions")
        with tempfile.TemporaryDirectory() as td:
            tpl = clone.analyze(url, runner=runner,
                                workdir=str(Path(td) / "work"))
        # TikTok needs Chrome impersonation or yt-dlp hits the anti-bot wall.
        self.assertTrue(all("--impersonate" in c for c in runner.calls), runner.calls)
        # Module spawn, not the Scripts launcher (sidecar deletes those).
        import sys as _sys
        for c in runner.calls:
            self.assertEqual(c[:3], [_sys.executable, "-m", "yt_dlp"], c)
        self.assertEqual(tpl["source"]["url"], url)
        self.assertEqual(tpl["pacing"]["scenes"], 0)
        self.assertEqual(tpl["pacing"]["avg_scene_sec"], 0.0)
        self.assertEqual(tpl["source"]["duration_s"], 16)

    def test_tiktok_subs_step_failure_degrades_not_raises(self):
        # A nonzero captions-step exit (rate-limit on re-fetch) must not
        # defeat the TikTok no-captions degradation.
        url = "https://www.tiktok.com/@maker/video/7312345678901234567"
        with tempfile.TemporaryDirectory() as td:
            tpl = clone.analyze(url, runner=make_analyze_runner("subs_fail"),
                                workdir=str(Path(td) / "work"))
        self.assertEqual(tpl["pacing"]["scenes"], 0)

    def test_tiktok_frames_download_impersonates_with_portrait_format(self):
        url = "https://www.tiktok.com/@maker/video/7312345678901234567"
        runner = make_analyze_runner("ok")
        with tempfile.TemporaryDirectory() as td:
            clone.analyze(url, include_frames=True, runner=runner,
                          workdir=str(Path(td) / "work"))
        dl = [c for c in runner.calls if "--merge-output-format" in c]
        self.assertTrue(dl, runner.calls)
        self.assertIn("--impersonate", dl[0])
        self.assertEqual(dl[0][dl[0].index("-f") + 1], "best[height<=1280]/best")
        self.assertEqual(dl[0][dl[0].index("--max-filesize") + 1], "800M")

    def test_frames_download_is_filesize_bounded(self):
        runner = make_analyze_runner("ok")
        with tempfile.TemporaryDirectory() as td:
            clone.analyze(WATCH, include_frames=True, runner=runner,
                          workdir=str(Path(td) / "work"))
        dl = [c for c in runner.calls if "--merge-output-format" in c]
        self.assertTrue(dl, runner.calls)
        self.assertEqual(dl[0][dl[0].index("--max-filesize") + 1], "800M")

    def test_no_captions_file_is_value_error(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError) as cm:
                clone.analyze(WATCH, runner=make_analyze_runner("no_captions"),
                              workdir=str(Path(td) / "work"))
        self.assertIn("no captions", str(cm.exception))

    def test_runner_failure_is_runtime_error_with_stderr_tail(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(RuntimeError) as cm:
                clone.analyze(WATCH, runner=make_analyze_runner("dump_fail"),
                              workdir=str(Path(td) / "work"))
        self.assertIn("yt-dlp failed", str(cm.exception))
        self.assertIn("boom", str(cm.exception))

    def test_missing_yt_dlp_is_runtime_error(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(RuntimeError) as cm:
                clone.analyze(WATCH, runner=make_analyze_runner("missing"),
                              workdir=str(Path(td) / "work"))
        self.assertIn("yt-dlp not found", str(cm.exception))

    def test_runner_timeout_is_runtime_error(self):
        import subprocess

        def slow_runner(cmd, **kw):
            raise subprocess.TimeoutExpired(cmd, timeout=kw.get("timeout", 120))

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(RuntimeError) as cm:
                clone.analyze(WATCH, runner=slow_runner,
                              workdir=str(Path(td) / "work"))
        self.assertIn("timed out", str(cm.exception))

    def test_bad_url_never_calls_runner(self):
        runner = make_analyze_runner()
        with self.assertRaises(ValueError):
            clone.analyze("https://example.com/watch?v=" + VID, runner=runner)
        self.assertEqual(runner.calls, [])


class SaveLoadListTests(unittest.TestCase):
    def _template(self, name="my-template", title="My Title"):
        return clone.build_template(
            {"title": title, "duration_s": 8},
            [{"start": 0.0, "end": 4.0, "text": "some words here"}]) | {"name": name}

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            tpl = self._template()
            out = clone.save_template(td, tpl)
            self.assertEqual(out, {"name": "my-template",
                                   "path": "templates/my-template.json"})
            self.assertTrue((Path(td) / "templates" / "my-template.json").is_file())
            self.assertEqual(clone.load_template(td, "my-template"), tpl)

    def test_list_templates_and_missing_dir(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(clone.list_templates(td), [])
            clone.save_template(td, self._template())
            clone.save_template(td, self._template("other-one", "Other Title"))
            listed = clone.list_templates(td)
            self.assertEqual(listed, [
                {"name": "my-template", "title": "My Title",
                 "path": "templates/my-template.json"},
                {"name": "other-one", "title": "Other Title",
                 "path": "templates/other-one.json"},
            ])

    def test_none_root_resolves_to_install_root(self):
        # Regression (live smoke, default uvicorn launch): create_app
        # root=None reached Path(None) -> TypeError -> 500 on save/list.
        expect = Path(clone.__file__).resolve().parent.parent
        self.assertEqual(clone._root(None), expect)
        self.assertEqual(clone._root(""), expect)
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(clone._root(td), Path(td))

    def test_load_missing_template(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                clone.load_template(td, "nope")

    def test_traversal_names_rejected_in_save_and_load(self):
        with tempfile.TemporaryDirectory() as td:
            for bad in ("../evil", "..", "a/b", "a\\b", "../templates/x"):
                with self.subTest(name=bad):
                    with self.assertRaises(ValueError):
                        clone.save_template(td, {"name": bad, "settings": {}})
                    with self.assertRaises(ValueError):
                        clone.load_template(td, bad)
            self.assertFalse((Path(td) / "evil.json").exists())

    def test_reserved_and_nondict_settings_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                clone.save_template(td, {"name": "CON", "settings": {}})
            with self.assertRaises(ValueError):
                clone.save_template(td, {"name": "ok-name", "settings": "nope"})

    def test_list_name_comes_from_filename_not_body(self):
        with tempfile.TemporaryDirectory() as td:
            clone.save_template(td, self._template("file-name", "T"))
            p = Path(td) / "templates" / "file-name.json"
            data = json.loads(p.read_text(encoding="utf-8"))
            data["name"] = "body-name"
            p.write_text(json.dumps(data), encoding="utf-8")
            listed = clone.list_templates(td)
            self.assertEqual(listed[0]["name"], "file-name")

    def test_long_template_name_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                clone.save_template(td, {"name": "x" * 101, "settings": {}})
            out = clone.save_template(td, {"name": "x" * 100, "settings": {}})
            self.assertEqual(out["name"], "x" * 100)  # boundary still saves

    def test_legacy_long_name_template_still_loads(self):
        # The 100-char cap gates new saves only; templates saved before
        # the cap must remain loadable.
        with tempfile.TemporaryDirectory() as td:
            long_name = "y" * 150
            dest_dir = Path(td) / "templates"
            dest_dir.mkdir(parents=True)
            tpl = self._template(long_name, "Legacy")
            (dest_dir / f"{long_name}.json").write_text(
                json.dumps(tpl), encoding="utf-8")
            self.assertEqual(clone.load_template(td, long_name), tpl)

    def test_concurrent_saves_same_name_all_succeed(self):
        from concurrent.futures import ThreadPoolExecutor
        with tempfile.TemporaryDirectory() as td:
            def save(i):
                return clone.save_template(td, {
                    "name": "race", "settings": {"i": i}})

            with ThreadPoolExecutor(max_workers=8) as ex:
                outs = list(ex.map(save, range(16)))
            self.assertEqual(len(outs), 16)
            self.assertTrue(all(o["name"] == "race" for o in outs))
            final = clone.load_template(td, "race")  # one whole winner
            self.assertIn(final["settings"]["i"], range(16))
            leftovers = [p.name for p in (Path(td) / "templates").iterdir()
                         if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

    def test_save_requires_name_and_settings(self):
        with tempfile.TemporaryDirectory() as td:
            for bad in (None, "x", {}, {"name": "x"}, {"settings": {}},
                        {"name": "", "settings": {}}):
                with self.subTest(template=bad):
                    with self.assertRaises(ValueError):
                        clone.save_template(td, bad)


if __name__ == "__main__":
    unittest.main()
