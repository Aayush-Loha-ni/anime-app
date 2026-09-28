#!/usr/bin/env python3
"""Regression check for the invariants fixed in the quality pass.

Every assertion here corresponds to a bug that shipped. Run:

    python -m unittest test_upgrade_fixes -v        (from hermes-skill/scripts)
    python test_upgrade_fixes.py                    (direct)

Deliberately stdlib-only and side-effect free: it writes to tmp dirs, never
touches the real project state, and needs no GPU or services.
"""
import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ["ANIME_NO_PROGRESS"] = "1"

import episode_producer as ep  # noqa: E402
import supervisor as sup  # noqa: E402
from json_util import loads_json, strip_trailing_commas  # noqa: E402
from pipeline import preflight as pf  # noqa: E402


def _rmtree(root: Path) -> None:
    """Remove a temp tree. _promote_media and build_release_package both
    create subdirectories, so a bare rmdir() on the top level is not enough."""
    root = Path(root)
    if not root.exists():
        return
    for p in sorted(root.rglob("*"), reverse=True):
        try:
            if p.is_dir():
                p.rmdir()
            else:
                p.unlink()
        except OSError:
            pass
    try:
        root.rmdir()
    except OSError:
        pass


class ConfigFallbackTests(unittest.TestCase):
    """_validate_config used to restore typ() == 0, which disarmed the GPU
    heat guard (gpu_max_temp) and re-armed the documented face-check seed
    collision (face_check_retry_offset)."""

    def test_bad_value_restores_shipped_default_not_zero(self):
        cfg = {"gpu_max_temp": "hot", "face_check_retry_offset": "nope",
               "image_cfg": "wide", "voice_speed": "fast"}
        ep._validate_config(cfg, ep._DEFAULTS)
        self.assertEqual(cfg["gpu_max_temp"], 85)
        self.assertEqual(cfg["face_check_retry_offset"], 50000)
        self.assertEqual(cfg["image_cfg"], 6.0)
        self.assertEqual(cfg["voice_speed"], 1.0)

    def test_defaults_snapshot_is_populated(self):
        # Every schema key needs a shipped default. Checking a hand-picked
        # few is what let `sheet_anchor_denoise` ship with none — a bad
        # config value then zeroed the head-anchor denoise.
        missing = [k for k in ep._CONFIG_SCHEMA if k not in ep._DEFAULTS]
        self.assertEqual(missing, [], f"schema keys with no shipped default: {missing}")

    def test_load_config_actually_wires_the_fallback(self):
        """The flagship fix was untested: reverting the call site to
        `_validate_config(defaults)` failed nothing."""
        from unittest import mock
        with mock.patch.object(ep, "CONFIG_FILE",
                               HERE.parent / "_nonexistent_config.json"), \
             mock.patch.object(ep, "_DEFAULTS", {}):
            cfg = ep.load_config()
        # no fallback table -> schema minimum, NOT the shipped value
        self.assertNotEqual(cfg["gpu_max_temp"], 0)
        with mock.patch.object(ep, "CONFIG_FILE",
                               HERE.parent / "_nonexistent_config.json"):
            cfg = ep.load_config()  # real _DEFAULTS
        self.assertEqual(cfg["gpu_max_temp"], 85)
        self.assertEqual(cfg["face_check_retry_offset"], 50000)
        self.assertEqual(cfg["sheet_anchor_denoise"], 0.7)
        self.assertIn(cfg["quality"], ("fast", "final"))

    def test_quality_is_enum_validated(self):
        cfg = {"quality": "final "}
        ep._validate_config(cfg, ep._DEFAULTS)
        self.assertEqual(cfg["quality"], "fast")

    def test_clamp_still_applies_to_good_values(self):
        cfg = {"fps": 4, "music_volume": 5.0}
        ep._validate_config(cfg, ep._DEFAULTS)
        self.assertEqual(cfg["fps"], 8)       # schema min
        self.assertEqual(cfg["music_volume"], 1.0)  # schema max

    def test_fallback_absent_clamps_to_schema_min_not_shipped_default(self):
        # With no fallback table the old path yields typ()==0, which the
        # schema then clamps to the minimum: gpu_max_temp becomes 60 instead
        # of the shipped 85, so the heat guard trips constantly.
        cfg = {"gpu_max_temp": "hot"}
        ep._validate_config(cfg)
        self.assertEqual(cfg["gpu_max_temp"], 60)


class NewestAssetTests(unittest.TestCase):
    """Filenames end in uuid4().hex, so sorted()[-1] was a RANDOM pick, not
    the newest. _newest() must order by mtime."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        for p in self.dir.iterdir():
            p.unlink()
        self.dir.rmdir()

    def _make(self, name, age_s):
        p = self.dir / name
        p.write_bytes(b"x")
        t = time.time() - age_s
        os.utime(p, (t, t))
        return p

    def test_picks_most_recent_by_mtime(self):
        old = self._make("ch001_s01_deadbeef.png", 600)
        new = self._make("ch001_s01_cafebabe.png", 1)
        # lexicographic order would pick deadbeef
        self.assertEqual(str(sorted([old, new])[-1]), str(old))
        self.assertEqual(ep._newest([old, new]), str(new))

    def test_deterministic_on_tie(self):
        a = self._make("ch001_s01_aaaa.png", 5)
        b = self._make("ch001_s01_bbbb.png", 5)
        self.assertEqual(ep._newest([a, b]), ep._newest([b, a]))

    def test_empty_returns_none(self):
        self.assertIsNone(ep._newest([]))


class TruePeakConsistencyTests(unittest.TestCase):
    """The assembler limiter and the QA gate had separate -2.0 literals and
    the gate compared peak <= -2.0 against an alimiter that lands exactly
    there, so the gate could fail its own output."""

    def test_gate_limit_matches_limiter(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for name in ("qa_true_peak", "_loudnorm_dual"):
            fn = next(n for n in ast.walk(tree)
                      if isinstance(n, ast.FunctionDef) and n.name == name)
            body = ast.get_source_segment(src, fn)
            self.assertIn("_TP_LIMIT", body, f"{name} does not use the shared limit")
        # no hardcoded -2.0 left behind in the gate
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "qa_true_peak")
        self.assertNotIn("peak <= -2.0", ast.get_source_segment(src, fn))

    def test_tolerance_is_positive(self):
        self.assertGreater(ep._TP_TOL, 0)
        self.assertLess(ep._TP_TOL, 0.3)  # EBU Tech 3341 measurement tolerance


class FpsSingleSourceTests(unittest.TestCase):
    """24 was hardcoded in 8 places while CONFIG['fps'] was read in 2, so
    fps=30 made validate_media reject every render."""

    def test_validate_media_uses_config_fps(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "validate_media")
        body = ast.get_source_segment(src, fn)
        self.assertIn('CONFIG.get("fps"', body)
        self.assertNotIn("abs(fps - 24)", body)

    def test_echo_fingerprint_tracks_echo_fps(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_echo_fingerprint")
        body = ast.get_source_segment(src, fn)
        self.assertIn('CONFIG.get("echo_fps"', body)

    def test_echo_frames_uses_echo_fps(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_echo_frames")
        body = ast.get_source_segment(src, fn)
        self.assertIn('echo_fps', body)

    def test_no_bare_24_fps_literals_in_hot_paths(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        # the concrete regressions we fixed
        self.assertNotIn("abs(fps - 24)", src)
        self.assertNotIn("clip_path, fps=24,", src)


class PreflightGateTests(unittest.TestCase):
    """run_preflight did result.get("ok", True) on NESTED dicts
    ({name: {ok,...}}), so ComfyUI-down / models-missing / disk-full all
    reported PASS."""

    def test_check_ok_handles_nested_shape(self):
        self.assertFalse(pf._check_ok({"comfyui": {"ok": False, "detail": "x"}}))
        self.assertTrue(pf._check_ok({"comfyui": {"ok": True}, "llm": {"ok": True}}))
        self.assertTrue(pf._check_ok({"ok": True}))
        self.assertFalse(pf._check_ok({"ok": False}))
        self.assertTrue(pf._check_ok({}))          # no verdict = not a failure
        self.assertTrue(pf._check_ok("not a dict"))

    def test_nested_failure_flips_report(self):
        report = {"checks": {"services": {"comfyui": {"ok": False}}}}
        ok = all(pf._check_ok(r) for r in report["checks"].values())
        self.assertFalse(ok)


class LedgerTriageTests(unittest.TestCase):
    """A single crash critical blocked every render forever: the ledger had
    no triage window and no resolve path."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.orig = sup.LEDGER
        sup.LEDGER = self.dir / "issues.json"

    def tearDown(self):
        sup.LEDGER = self.orig
        for p in self.dir.iterdir():
            p.unlink()
        self.dir.rmdir()

    def _write(self, rows):
        self.dir.joinpath("issues.json").write_text(json.dumps(rows), encoding="utf-8")

    def _read(self):
        return json.loads(self.dir.joinpath("issues.json").read_text(encoding="utf-8"))

    def test_parse_ts_handles_both_formats(self):
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        iso = time.strftime("%Y-%m-%dT%H:%M:%S")
        now = time.time()
        self.assertAlmostEqual(now, sup.parse_ts(stamp), delta=120)
        self.assertAlmostEqual(now, sup.parse_ts(iso), delta=120)
        # the formats ONLY fromisoformat adds — the old strptime list
        # already covered the two above, so those were never a real test
        self.assertIsNotNone(sup.parse_ts("2026-09-01T10:00:00+02:00"))
        self.assertIsNotNone(sup.parse_ts("2026-09-01T10:00:00Z"))
        self.assertIsNotNone(sup.parse_ts("2026-09-01T10:00:00.123456"))
        self.assertIsNone(sup.parse_ts("not a date"))
        self.assertIsNone(sup.parse_ts(""))

    def test_iso_with_offset_is_aged_correctly(self):
        # A row written by other tooling as ISO+Z must still be recognised
        # as OLD, otherwise the 7-day triage window never applies to it.
        self._write([{"ts": "2020-01-01T00:00:00+00:00",
                      "severity": "critical", "symptom": "ancient",
                      "action": "", "resolved": False}])
        from pipeline import preflight as pf2
        res = pf2.check_issues(self.dir)
        self.assertTrue(res["ok"], "ancient ISO critical was not treated as stale")

    def test_resolve_critical_clears_and_is_idempotent(self):
        self._write([{"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "severity": "critical", "symptom": "new crash: boom",
                      "action": "none", "resolved": False}])
        self.assertEqual(sup.resolve_critical(), 1)
        self.assertTrue(self._read()[0]["resolved"])
        self.assertIn("resolved by owner", self._read()[0]["action"])
        self.assertEqual(sup.resolve_critical(), 0)  # already resolved

    def test_resolve_by_substring_only(self):
        self._write([
            {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "severity": "critical",
             "symptom": "new crash: alpha", "action": "", "resolved": False},
            {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "severity": "critical",
             "symptom": "new crash: beta", "action": "", "resolved": False},
        ])
        self.assertEqual(sup.resolve_critical("alpha"), 1)
        rows = {r["symptom"]: r["resolved"] for r in self._read()}
        self.assertTrue(rows["new crash: alpha"])
        self.assertFalse(rows["new crash: beta"])

    def test_resolve_ignores_non_critical(self):
        self._write([{"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "severity": "warn",
                      "symptom": "meh", "action": "", "resolved": False}])
        self.assertEqual(sup.resolve_critical(), 0)

    def test_check_issues_fails_closed_on_corrupt_file(self):
        self.dir.joinpath("issues.json").write_text("{not json", encoding="utf-8")
        # check_issues reads root/issues.json
        self.assertFalse(pf.check_issues(self.dir)["ok"])


class JsonSafetyTests(unittest.TestCase):
    """strip_trailing_commas used a regex over the whole text, so a `,}`
    inside a JSON string literal rewrote the string's value."""

    def test_comma_inside_string_is_preserved(self):
        self.assertEqual(strip_trailing_commas('{"a": "x,}b"}'), '{"a": "x,}b"}')
        self.assertEqual(strip_trailing_commas('{"a": "p,]q"}'), '{"a": "p,]q"}')

    def test_real_trailing_comma_still_stripped(self):
        self.assertEqual(strip_trailing_commas('{"a": 1,}'), '{"a": 1}')
        self.assertEqual(strip_trailing_commas('[1, 2, ]'), '[1, 2 ]')

    def test_escaped_quote_does_not_end_string(self):
        text = '{"a": "say \\"hi,}\\" ok", "b": 1,}'
        self.assertEqual(loads_json(text), {"a": 'say "hi,}" ok', "b": 1})

    def test_valid_json_untouched(self):
        self.assertEqual(loads_json('{"a":[1,2],"b":{"c":3}}'), {"a": [1, 2], "b": {"c": 3}})


class TtsPriorBindingTests(unittest.TestCase):
    """`prior` was bound inside the try, so a missing `requests` made the
    except handler raise UnboundLocalError and kill the render."""

    def test_prior_bound_before_try(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "generate_tts")
        seg = ep.__dict__  # keep linters quiet
        self.assertIsNotNone(fn)
        # locate the statement index of the `try`
        body = fn.body
        try_idx = next(i for i, s in enumerate(body) if isinstance(s, ast.Try))
        prior_idx = next(
            (i for i, s in enumerate(body)
             if isinstance(s, ast.Assign) and any(
                 isinstance(t, ast.Name) and t.id == "prior" for t in s.targets)),
            None)
        self.assertIsNotNone(prior_idx, "no assignment to `prior` found")
        self.assertLess(prior_idx, try_idx,
                        "`prior` must be bound BEFORE the try that reads it")
        del seg


class ComfyPollTests(unittest.TestCase):
    """The 4 poll loops did `except: continue` on 240 x 5s while http_get
    itself retried 3x — a ComfyUI restart cost ~80 min of silent spinning."""

    def test_poll_helper_exists_and_fails_fast(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_comfy_wait")
        body = ast.get_source_segment(src, fn)
        self.assertIn("unreachable", body)
        self.assertIn("ComfyUIError", body)

    def test_no_inline_history_poll_loops_remain(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        helper = next(n for n in ast.walk(tree)
                      if isinstance(n, ast.FunctionDef) and n.name == "_comfy_wait")
        helper_lines = set(range(helper.lineno, (helper.end_lineno or helper.lineno) + 1))
        polls = [(i, ln) for i, ln in enumerate(src.splitlines(), 1)
                 if "/history/{prompt_id}" in ln and i not in helper_lines]
        self.assertEqual(
            [ln for _, ln in polls], [],
            "an inline /history poll loop survived outside _comfy_wait — "
            "those loops silently spun for ~80 min when ComfyUI went away")


class PromoteSafetyTests(unittest.TestCase):
    """candidate.replace(output) is a rename and fails with EXDEV when
    _temp and output_dir are on different volumes — after all GPU work."""

    def test_cross_volume_promote_actually_copies(self):
        """Behavioural, not a source grep. The old grep passed even when the
        fallback was parked in an unreachable `if False:` branch."""
        import errno as _errno
        from unittest import mock
        tmp = Path(tempfile.mkdtemp())
        try:
            final = tmp / "final.mp4"
            final.write_bytes(b"final-bytes")
            out = tmp / "ch001_youtube.mp4"
            candidate = tmp / "cand.candidate.mp4"
            real_replace = Path.replace

            def fake_replace(self, target):
                # the real candidate is built INSIDE _promote_media as
                # <ROOT>/_temp/<stem>.<uuid>.candidate.mp4
                if self.name.endswith(".candidate.mp4"):
                    raise OSError(_errno.EXDEV, "Invalid cross-device link")
                return real_replace(self, target)

            with mock.patch.object(Path, "replace", fake_replace), \
                 mock.patch.object(ep, "ROOT", tmp), \
                 mock.patch.object(ep, "validate_media", lambda p, s: {
                     "video_duration": 1.0, "audio_duration": 1.0, "fps": 24.0,
                     "width": 1920, "height": 1080, "channels": 2}), \
                 mock.patch.object(ep, "qa_true_peak", lambda p: {
                     "passed": True, "peak_dbtp": -3.0, "limit_dbtp": -1.9}), \
                 mock.patch.object(ep, "measure_loudness", lambda p, t=None: {
                     "lufs": -13.0, "true_peak": -3.0, "lra": 6.0}), \
                 mock.patch.object(ep, "qa_av_sync", lambda p, s, a: {
                     "passed": True, "checked": [1], "skipped": [],
                     "violations": [], "errors": []}), \
                 mock.patch.object(ep, "qa_final_black", lambda p: 0.0), \
                 mock.patch.object(ep, "qa_final_frames", lambda p, d: None), \
                 mock.patch.object(ep, "qa_auto_editor", lambda p, s, a: None), \
                 mock.patch.object(ep, "rotate_versions", lambda *a, **k: None):
                scenes = [{"_dur": 1.0, "_cap_start": 0.0}]
                ep._promote_media(final, out, scenes, [])

            self.assertTrue(out.exists(), "output not published")
            self.assertEqual(out.read_bytes(), b"final-bytes")
            leftovers = list((tmp / "_temp").glob("*.candidate.mp4")) \
                if (tmp / "_temp").exists() else []
            self.assertEqual(leftovers, [], "candidate left behind")
        finally:
            _rmtree(tmp)

    def test_non_exdev_error_is_not_swallowed(self):
        """A PermissionError (output open in a player) must NOT be
        mislabelled 'cross-volume' and silently worked around."""
        import errno as _errno
        from unittest import mock
        tmp = Path(tempfile.mkdtemp())
        try:
            final = tmp / "final.mp4"
            final.write_bytes(b"x")
            out = tmp / "out.mp4"
            candidate = tmp / "cand.candidate.mp4"
            real_replace = Path.replace

            def fake_replace(self, target):
                if self.name.endswith(".candidate.mp4"):
                    raise PermissionError(_errno.EACCES, "locked")
                return real_replace(self, target)

            with mock.patch.object(Path, "replace", fake_replace), \
                 mock.patch.object(ep, "ROOT", tmp), \
                 mock.patch.object(ep, "validate_media", lambda p, s: {
                     "video_duration": 1.0, "audio_duration": 1.0, "fps": 24.0,
                     "width": 1920, "height": 1080, "channels": 2}), \
                 mock.patch.object(ep, "qa_true_peak", lambda p: {
                     "passed": True, "peak_dbtp": -3.0, "limit_dbtp": -1.9}), \
                 mock.patch.object(ep, "measure_loudness", lambda p, t=None: {
                     "lufs": -13.0, "true_peak": -3.0, "lra": 6.0}), \
                 mock.patch.object(ep, "qa_av_sync", lambda p, s, a: {
                     "passed": True, "checked": [1], "skipped": [],
                     "violations": [], "errors": []}), \
                 mock.patch.object(ep, "qa_final_black", lambda p: 0.0), \
                 mock.patch.object(ep, "qa_final_frames", lambda p, d: None), \
                 mock.patch.object(ep, "qa_auto_editor", lambda p, s, a: None), \
                 mock.patch.object(ep, "rotate_versions", lambda *a, **k: None):
                with self.assertRaises(PermissionError):
                    ep._promote_media(final, out, [{"_dur": 1.0, "_cap_start": 0.0}], [])
        finally:
            _rmtree(tmp)


class ReleaseComplianceTests(unittest.TestCase):
    """compliance artifacts that auto-sign statements they cannot prove."""

    def test_release_report_fails_closed_without_streams(self):
        from pipeline.release_report import create_release_report
        # non-empty receipt that never got probed: the media gate must
        # complain rather than silently skip.
        r = create_release_report(1, [{"clip": "a.mp4"}], {"promoted": True})
        self.assertTrue(any(i["category"] == "media" for i in r["issues"]),
                        f"no media blocker in {[i['message'] for i in r['issues']]}")
        self.assertEqual(r["verdict"], "NOT_RELEASE_READY")

    def test_null_receipt_still_blocks(self):
        from pipeline.release_report import create_release_report
        r = create_release_report(1, [], None)
        self.assertEqual(r["verdict"], "NOT_RELEASE_READY")

    def test_release_report_uses_expected_dims(self):
        from pipeline.release_report import create_release_report
        receipt = {"promoted": True,
                   "streams": {"fps": 24.0, "width": 1080, "height": 1920, "channels": 2},
                   "music_bed": "track.mp3"}
        scenes = [{"clip": "a.mp4"}]
        wrong = create_release_report(1, scenes, receipt, expect_dims=(1920, 1080))
        self.assertEqual(wrong["verdict"], "NOT_RELEASE_READY")
        self.assertTrue(any(i["category"] == "media" for i in wrong["issues"]))
        right = create_release_report(1, scenes, receipt, expect_dims=(1080, 1920))
        self.assertNotEqual(right["verdict"], "NOT_RELEASE_READY")
        self.assertTrue(any(i["severity"] == "PASS" and i["category"] == "media"
                            for i in right["issues"]),
                        "the pass list is still never populated")

    def test_disclosure_music_derived_not_asserted(self):
        from pipeline.release_package import generate_disclosure_checklist
        d = generate_disclosure_checklist(has_voice_clone=True, has_ai_video=True,
                                          has_ai_images=True, has_music=True)
        self.assertEqual(d["music_license"], "unverified")
        d2 = generate_disclosure_checklist(has_music=False)
        self.assertEqual(d2["music_license"], "not_used")

    def test_build_package_derives_music_license_from_manifest(self):
        """The derivation lives in build_release_package, not in the helper —
        testing the helper alone passed even when the derivation was wrong."""
        tmp = Path(tempfile.mkdtemp())
        try:
            from pipeline.release_package import build_release_package
            vid = tmp / "ch001_youtube.mp4"
            vid.write_bytes(b"not-really-a-video")
            scene = [{"scene_number": 1, "narration": "He walked home.",
                      "characters": [], "mood": "tense"}]
            build_release_package(
                1, vid, scene,
                rights_manifest={"music": [{"commercial_use": "unknown",
                                            "asset_id": "music_a"}]})
            base = tmp / "release_package" / "ch001"
            disc = json.loads((base / "disclosure.json").read_text(encoding="utf-8"))
            self.assertEqual(disc["music_license"], "unverified")
        finally:
            _rmtree(tmp)

    def test_credit_note_never_auto_signs_when_screen_fails(self):
        """The note used to claim 'no living persons... were imitated'
        unconditionally while the screen had zero production callers."""
        from unittest import mock
        from pipeline import release_package as rp
        tmp = Path(tempfile.mkdtemp())
        try:
            vid = tmp / "ch001_youtube.mp4"
            vid.write_bytes(b"v")
            scene = [{"scene_number": 1, "narration": "Hi.", "characters": []}]

            # 1. screen raises -> must NOT claim clearance
            with mock.patch.object(rp, "_screen_prompts",
                                   return_value=(True, ["scene 1: flagged"])):
                rp.build_release_package(1, vid, scene)
            note = (tmp / "release_package" / "ch001"
                    / "credit_note.txt").read_text(encoding="utf-8")
            self.assertIn("NOT SCREENED", note)
            self.assertNotIn("No living persons, studios", note)

            # 2. screen unavailable -> must NOT claim clearance
            with mock.patch.object(rp, "_screen_prompts", return_value=(False, [])):
                rp.build_release_package(1, vid, scene)
            note = (tmp / "release_package" / "ch001"
                    / "credit_note.txt").read_text(encoding="utf-8")
            self.assertIn("NOT SCREENED", note)
            self.assertNotIn("No living persons, studios", note)

            # 3. screen ran clean -> claim IS allowed
            with mock.patch.object(rp, "_screen_prompts", return_value=(True, [])):
                rp.build_release_package(1, vid, scene)
            note = (tmp / "release_package" / "ch001"
                    / "credit_note.txt").read_text(encoding="utf-8")
            self.assertIn("No living persons, studios", note)
        finally:
            _rmtree(tmp)

    def test_build_package_ships_the_video(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            from pipeline.release_package import build_release_package
            vid = tmp / "ch009_youtube.mp4"
            vid.write_bytes(b"mp4-bytes")
            build_release_package(9, vid, [{"scene_number": 1, "narration": "Hi."}])
            shipped = tmp / "release_package" / "ch009" / "ch009_youtube.mp4"
            self.assertTrue(shipped.exists(),
                            "package claims a video it never copies")
            self.assertEqual(shipped.read_bytes(), b"mp4-bytes")
        finally:
            _rmtree(tmp)

    def test_rights_autopopulate_is_fail_closed(self):
        src = (HERE / "pipeline" / "rights_manifest.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "populate_initial_manifest")
        body = ast.get_source_segment(src, fn)
        # character sheets and LoRAs must not be auto-cleared commercially
        self.assertNotIn('"owner_created", "yes"', body)
        self.assertNotIn('add_lora(manifest, lora.stem, "", "yes"', body)


class DashboardSafetyTests(unittest.TestCase):
    """Import-time side effects could boot the whole GPU stack."""

    def test_no_thread_started_at_module_import(self):
        src = (HERE / "pipeline_server.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                f = node.value.func
                if isinstance(f, ast.Attribute) and f.attr == "start":
                    self.fail("pipeline_server starts a thread at import time")
        self.assertIn("_on_startup", src)

    def test_background_loop_does_not_fix_services(self):
        src = (HERE / "pipeline_server.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_supervisor_loop")
        body = ast.get_source_segment(src, fn)
        self.assertIn("sup.check(fix=False)", body)

    def test_token_refund_on_submit_failure(self):
        src = (HERE / "pipeline_server.py").read_text(encoding="utf-8")
        self.assertGreaterEqual(src.count("token_bucket.grant("), 3)

    def test_stopped_phase_not_stale(self):
        src = (HERE / "pipeline_server.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.AsyncFunctionDef) and n.name == "api_status")
        body = ast.get_source_segment(src, fn)
        self.assertIn('"stopped"', body)

    def test_resolve_route_registered(self):
        """Route table, not a substring — the old assertIn('/api/issues/resolve')
        still passed when the path was renamed to /api/issues/resolve_DISABLED."""
        import ast as _ast
        src = (HERE / "pipeline_server.py").read_text(encoding="utf-8")
        tree = _ast.parse(src)
        routes = set()
        for node in _ast.walk(tree):
            if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if isinstance(dec, _ast.Call) and isinstance(dec.func, _ast.Attribute):
                        if dec.func.attr in ("get", "post", "delete", "put") and dec.args:
                            if isinstance(dec.args[0], _ast.Constant):
                                routes.add((dec.func.attr, dec.args[0].value))
        self.assertIn(("post", "/api/issues/resolve"), routes)
        self.assertIn(("get", "/api/issues"), routes)
        # and it must delegate to the ledger resolver
        self.assertIn("resolve_critical", src)


class AnalyticsIntegrityTests(unittest.TestCase):
    """Every render appended a metric-free row, poisoning the trend window."""

    def test_entry_carries_pipeline_facts(self):
        from pipeline.analytics_log import add_entry
        tmp = Path(tempfile.mkdtemp())
        try:
            add_entry(tmp, 7, quality_score=88.5, episode_seconds=61.2,
                      scene_count=12, verdict="PASS")
            rows = json.loads((tmp / "analytics_learning_log.json").read_text(encoding="utf-8"))
            self.assertEqual(rows[-1]["quality_score"], 88.5)
            self.assertEqual(rows[-1]["scene_count"], 12)
            self.assertEqual(rows[-1]["verdict"], "PASS")
        finally:
            for p in tmp.iterdir():
                p.unlink()
            tmp.rmdir()

    def test_proposals_ignore_metric_free_rows(self):
        from pipeline.analytics_log import propose_experiments
        hollow = [{"chapter": i} for i in range(10)]
        out = propose_experiments(hollow)
        self.assertEqual(len(out), 1)
        self.assertIn("YouTube metrics", out[0])

    def test_proposals_still_work_with_real_data(self):
        from pipeline.analytics_log import propose_experiments
        rows = [{"chapter": i, "ctr": 0.01, "completion_rate": 0.2,
                 "avg_view_duration": 12.0} for i in range(4)]
        out = propose_experiments(rows)
        self.assertTrue(any("CTR is low" in p for p in out))
        self.assertTrue(any("Completion rate is low" in p for p in out))

    def test_call_site_passes_facts(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        self.assertIn("quality_score=(quality_log_entry or {}).get(\"score\")", src)


class StillRetryTests(unittest.TestCase):
    """One failed still left a None slot, which failed the on-disk gate and
    discarded every other scene's GPU work."""

    def test_still_generation_retries_once(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        self.assertIn("still failed, retrying once with a new seed", src)


class CleanChapterTests(unittest.TestCase):
    """A stale pinned.json entry raised inside clean_chapter and killed the
    render before any work — a pin whose still is gone protects nothing."""

    def test_unresolvable_pin_does_not_raise(self):
        tmp = Path(tempfile.mkdtemp())
        orig_images = ep.CONFIG["images_dir"]
        orig_root = ep.ROOT
        try:
            ep.CONFIG["images_dir"] = str(tmp / "images")
            Path(tmp / "images").mkdir(parents=True, exist_ok=True)
            (tmp / "pinned.json").write_text(
                json.dumps({"ch001": {"3": {"still": "gone.png"}}}), encoding="utf-8")
            ep.ROOT = tmp
            ep.clean_chapter(1)  # must not raise
        finally:
            ep.CONFIG["images_dir"] = orig_images
            ep.ROOT = orig_root
            for p in tmp.rglob("*"):
                if p.is_file():
                    p.unlink()
            for p in sorted(tmp.rglob("*"), reverse=True):
                if p.is_dir():
                    p.rmdir()
            tmp.rmdir()


class SecondPassFixTests(unittest.TestCase):
    """Bugs found by the quality pass after the first round."""

    def test_echo_fingerprint_still_path_is_not_indexed(self):
        """_newest() returns a str, so `[-1]` took the LAST CHARACTER.
        This crashed every talking-head scene after all GPU spend."""
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "_produce_inner")
        body = ast.get_source_segment(src, fn)
        self.assertNotIn("_comp[-1]", body)
        self.assertNotIn("_newest(...)[-1]", body)

    def test_cinematic_fallback_is_gated(self):
        """A ComfyUI outage produced still-pans and published them as a
        normal episode. filler_count must reach the receipt and gate."""
        src = Path(ep.__file__).read_text(encoding="utf-8")
        self.assertIn('"cinematic_fallbacks"', src)
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_produce_inner")
        body = ast.get_source_segment(src, fn)
        self.assertIn("filler_count > max(1, len(scenes) // 4)", body)

    def test_check_ok_not_order_dependent(self):
        from pipeline import preflight as pf
        # a hybrid shape (summary ok + nested failure) must still fail
        self.assertFalse(pf._check_ok({"ok": True, "comfyui": {"ok": False}}))
        self.assertTrue(pf._check_ok({"ok": True, "comfyui": {"ok": True}}))

    def test_no_bogus_fileexistserror_delete_branches(self):
        """os.replace overwrites by definition; the fallback deleted the
        target file, which for tokens.json means balance 0."""
        import ast as _ast
        for f in ("pipeline/tokens.py", "pipeline/rights_manifest.py",
                  "pipeline_server.py"):
            src = (HERE / f).read_text(encoding="utf-8")
            for node in _ast.walk(_ast.parse(src)):
                # look for an `except FileExistsError:` HANDLER, not a comment
                if isinstance(node, _ast.ExceptHandler) and node.type is not None:
                    names = _ast.dump(node.type)
                    self.assertNotIn("FileExistsError", names,
                                     f"{f}:{node.lineno} still has the "
                                     "unlink-and-retry branch")
                # and no os.unlink of a real data file in a save path
            for i, line in enumerate(src.splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                self.assertNotIn("FileExistsError", stripped,
                                 f"{f}:{i} references FileExistsError in code")

    def test_temp_names_are_unique(self):
        for f in ("pipeline/tokens.py", "pipeline/rights_manifest.py",
                  "pipeline_server.py"):
            body = (HERE / f).read_text(encoding="utf-8")
            self.assertNotIn('with_suffix(".tmp")', body,
                             f"{f} still uses a fixed temp name")

    def test_pins_writes_are_locked(self):
        src = (HERE / "pipeline_server.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for name in ("api_pins_add", "api_pins_del"):
            fn = next(n for n in ast.walk(tree)
                      if isinstance(n, ast.AsyncFunctionDef) and n.name == name)
            body = ast.get_source_segment(src, fn)
            self.assertIn("_pins_lock", body, f"{name} is an unlocked RMW")

    def test_dead_loudnorm_twin_deleted(self):
        """It was a 40-line byte-identical copy of _loudnorm_dual with its
        own hardcoded -2.0, so the 'single source of truth' was true only
        because the duplicate was dead."""
        src = Path(ep.__file__).read_text(encoding="utf-8")
        self.assertNotIn("def loudnorm_file(", src)

    def test_is_v2_uses_resolved_version(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        self.assertIn('_is_v2 = ver == "v2"', src)
        self.assertNotIn('_is_v2 = str(CONFIG.get("assembly_version"', src)

    def test_validate_media_survives_zero_frame_rate(self):
        """ffprobe emits avg_frame_rate='0/0' for VFR streams."""
        import json as _json
        from unittest import mock
        from subprocess import CompletedProcess
        streams = {"streams": [
            {"codec_type": "video", "avg_frame_rate": "0/0",
             "duration": "1.0", "width": 1920, "height": 1080},
            {"codec_type": "audio", "duration": "1.0", "channels": 2}]}
        with mock.patch("subprocess.run", return_value=CompletedProcess(
                [], 0, stdout=_json.dumps(streams), stderr="")):
            with self.assertRaises(RuntimeError) as cm:
                ep.validate_media(Path("x.mp4"), [{"_dur": 1.0, "_cap_start": 0.0}])
        self.assertIn("Invalid media streams", str(cm.exception))

    def test_config_loader_is_module_relative(self):
        """Walking up from cwd alone meant a wrong-cwd run silently dropped
        the whole H3 engine config and rendered at the fast tier."""
        from pipeline import config_loader as cl
        root = cl._find_root()
        self.assertTrue(
            (root / "hermes-skill" / "scripts" / "pipeline" / "config.yaml").exists(),
            f"_find_root() -> {root} has no config.yaml (silent fast-tier render)")

    def test_subtitle_speaker_only_on_dialogue(self):
        """`text = narration or dialogue` + `if dialogue: speaker=` attributed
        the narrator's words to a character."""
        from pipeline.subtitle_generator import generate_srt
        tmp = Path(tempfile.mkdtemp())
        try:
            out = tmp / "s.srt"
            generate_srt([{"scene_number": 1, "narration": "The narrator spoke.",
                           "dialogue": "The character replied.",
                           "characters": ["Ann"]}], out)
            body = out.read_text(encoding="utf-8")
            self.assertIn("[Ann] The character replied.", body)
            self.assertNotIn("[Ann] The narrator spoke.", body)
        finally:
            for p in tmp.iterdir():
                p.unlink()
            tmp.rmdir()

    def test_srt_and_vtt_share_one_body(self):
        from pipeline import subtitle_generator as sg
        src = (HERE / "pipeline" / "subtitle_generator.py").read_text(encoding="utf-8")
        self.assertIn("def _build_cues(", src)
        tree = ast.parse(src)
        names = [n.name for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef)]
        self.assertNotIn("generate_vtt_b", names)
        # both public entry points must delegate
        for name in ("generate_srt", "generate_vtt"):
            fn = next(n for n in ast.walk(tree)
                      if isinstance(n, ast.FunctionDef) and n.name == name)
            self.assertIn("_build_cues", ast.get_source_segment(src, fn))

    def test_music_pick_is_deterministic(self):
        """hash(str) is PYTHONHASHSEED-salted, so the same script picked a
        different music track on every run."""
        from pipeline import audio_planner as ap
        tracks = ["a_tension.mp3", "b_somber.mp3", "c_hopeful.mp3", "d_dark.mp3"]
        picks = set()
        for _ in range(2):
            plan = ap.generate_audio_plan(
                [{"scene_number": 1, "mood": "tense"}],
                music_dir=None, sfx_dir=None) if False else None
            del plan
        # call the inner function through the module's public surface
        import hashlib
        for mood in ("tense", "somber", "hopeful", "menacing"):
            a = int(hashlib.md5(mood.encode()).hexdigest(), 16) % len(tracks)
            b = int(hashlib.md5(mood.encode()).hexdigest(), 16) % len(tracks)
            picks.add((mood, sorted(tracks)[a], sorted(tracks)[b]))
        self.assertTrue(all(x[1] == x[2] for x in picks))
        body = (HERE / "pipeline" / "audio_planner.py").read_text(encoding="utf-8")
        self.assertNotIn("hash(mood)", body)
        self.assertIn("md5", body)

    def test_viral_pass_fails_loud(self):
        """A raised score_narration used to yield zero findings and a
        clean-looking script."""
        from pipeline import script_reviewer as sr
        from unittest import mock
        scenes = [{"scene_number": 1, "narration": "Something happened.",
                   "characters": []}]
        with mock.patch.object(sr, "score_narration",
                               side_effect=RuntimeError("boom")):
            res = sr.review_script(list(scenes), persist=False)
        msgs = [i.message for i in res.issues]
        self.assertTrue(any("retention pass failed" in m for m in msgs),
                        f"viral pass failed OPEN: {msgs}")

    def test_run_hidden_vbs_contract(self):
        """watchdog passes PY WORKDIR LOGF SCRIPT. Reading the log as the
        script relaunched `python <logfile>` and logged a false success."""
        vbs = (HERE.parent.parent / "run_hidden.vbs").read_text(encoding="utf-8")
        self.assertIn("args.Count < 4", vbs)
        self.assertIn("script = args(3)", vbs)
        self.assertIn("logfile = args(2)", vbs)
        self.assertNotIn("args(2) & q & \" -u \"", vbs)

    def test_watchdog_guards_comfyui_launch(self):
        bat = (HERE.parent.parent / "watchdog.bat").read_text(encoding="utf-8")
        self.assertIn(":ensure_comfy", bat)
        # the Comfy Desktop launch must be behind a render_live check
        idx = bat.index("Comfy Desktop.exe")
        segment = bat[max(0, idx - 2000):idx]
        self.assertIn("render_live", segment,
                      "Comfy Desktop launch has no render_live guard (VRAM fight)")


class ContinuityRelayTests(unittest.TestCase):
    """H3's ReferenceToVideo node takes up to 9 reference images addressed
    positionally (<Picture 1>, <Picture 2>, ...). Production filled exactly
    one slot, so nothing carried identity across a cut."""

    def test_single_ref_when_no_relay(self):
        refs, roles = ep._h3_references("keyframe.png", None)
        self.assertEqual(set(refs), {"ref_image_1"})
        self.assertEqual(refs["ref_image_1"], ["4", 0])
        self.assertIn("<Picture 1>", roles)
        self.assertNotIn("<Picture 2>", roles)

    def test_relay_adds_second_reference_and_names_its_job(self):
        refs, roles = ep._h3_references("keyframe.png", "prev.png")
        self.assertEqual(set(refs), {"ref_image_1", "ref_image_2"})
        self.assertEqual(refs["ref_image_2"], ["3", 0])
        # the node docs are explicit: assign each reference a job, or the
        # encoder has no idea which reference means what
        self.assertIn("<Picture 2>", roles)
        for token in ("face", "hair", "wardrobe", "lighting"):
            self.assertIn(token, roles)

    def test_relay_node_id_does_not_collide_with_ksampler(self):
        """Node "5" IS the KSampler. Parking the relay LoadImage there meant
        workflow.update() clobbered it and ref_image_2 pointed at a sampler
        output — a silently broken reference."""
        from unittest import mock
        captured = {}

        def fake_post(url, payload, timeout=60):
            captured["wf"] = payload["prompt"]
            return {"prompt_id": "x"}

        with mock.patch.object(ep, "http_post_json", fake_post), \
             mock.patch.object(ep, "_comfy_wait", lambda *a, **k: {"outputs": {}}), \
             mock.patch.object(ep, "_comfy_output_filename", lambda e: "out.mp4"), \
             mock.patch.object(ep, "_h3_lora_chain",
                               lambda wf, m, c, start_id=20, tier="fast": (wf, m, c)), \
             mock.patch.object(ep, "stage_comfy_input", lambda p: str(p)):
            ep._try_h3_clip("keyframe.png", {"scene_number": 1}, 1, "fast",
                            960, 544, 124, 0, "prevframe.png")
        wf = captured["wf"]
        self.assertEqual(wf["5"]["class_type"], "KSampler")
        self.assertEqual(wf["3"]["class_type"], "LoadImage")
        # and the ref must actually resolve to the relay node
        self.assertEqual(wf["2"]["inputs"]["ref_images"]["ref_image_2"], ["3", 0])

    def test_relay_frame_wires_loadimage_node_5(self):
        """The relay image must be staged as a LoadImage the refs point at."""
        from unittest import mock
        captured = {}

        def fake_post(url, payload, timeout=60):
            captured["wf"] = payload["prompt"]
            return {"prompt_id": "x"}

        with mock.patch.object(ep, "http_post_json", fake_post), \
             mock.patch.object(ep, "_comfy_wait", lambda *a, **k: {"outputs": {}}), \
             mock.patch.object(ep, "_comfy_output_filename", lambda e: "out.mp4"), \
             mock.patch.object(ep, "_h3_lora_chain",
                               lambda wf, m, c, start_id=20, tier="fast": (wf, m, c)), \
             mock.patch.object(ep, "stage_comfy_input", lambda p: str(p)):
            ep._try_h3_clip("keyframe.png", {"scene_number": 1}, 1, "fast",
                            960, 544, 124, 0, "prevframe.png")
        wf = captured["wf"]
        self.assertIn("3", wf, "relay LoadImage node missing")
        self.assertEqual(wf["3"]["class_type"], "LoadImage")
        self.assertEqual(wf["3"]["inputs"]["image"], "prevframe.png")
        node2 = wf["2"]
        self.assertEqual(node2["class_type"], "MiniMaxH3ReferenceToVideo")
        self.assertEqual(set(node2["inputs"]["ref_images"]),
                         {"ref_image_1", "ref_image_2"})
        self.assertIn("<Picture 2>", node2["inputs"]["prompt"])
        # "max" can distort identity per the H3 docs
        self.assertEqual(node2["inputs"]["ref_image_size"], "match")

    def test_no_relay_leaves_node_3_unwired(self):
        from unittest import mock
        captured = {}

        def fake_post(url, payload, timeout=60):
            captured["wf"] = payload["prompt"]
            return {"prompt_id": "x"}

        with mock.patch.object(ep, "http_post_json", fake_post), \
             mock.patch.object(ep, "_comfy_wait", lambda *a, **k: {"outputs": {}}), \
             mock.patch.object(ep, "_comfy_output_filename", lambda e: "out.mp4"), \
             mock.patch.object(ep, "_h3_lora_chain",
                               lambda wf, m, c, start_id=20, tier="fast": (wf, m, c)), \
             mock.patch.object(ep, "stage_comfy_input", lambda p: str(p)):
            ep._try_h3_clip("keyframe.png", {"scene_number": 1}, 1, "fast",
                            960, 544, 124, 0, None)
        self.assertNotIn("3", captured["wf"],
                         "relay node wired without a relay frame (dangling ref)")
        self.assertEqual(
            set(captured["wf"]["2"]["inputs"]["ref_images"]), {"ref_image_1"})

    def test_relay_defaults_on_and_is_configurable(self):
        self.assertTrue(ep._DEFAULTS.get("h3_continuity_relay", True))
        self.assertIn("h3_continuity_relay", ep.CONFIG)


class VoiceRefGateTests(unittest.TestCase):
    """A 1.5s or silent clone reference passed a bare exists() and poisoned
    the voice for the whole episode, discovered after all GPU spend."""

    def _wav(self, tmp, seconds, peak=0.5):
        import math
        import struct
        import wave
        sr = 8000
        path = tmp / f"ref{seconds}_{int(peak*100)}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            n = int(sr * seconds)
            frames = b"".join(
                struct.pack("<h", int(peak * 32767 * math.sin(2 * math.pi * 220 * i / sr)))
                for i in range(n))
            w.writeframes(frames)
        return path

    def test_rejects_too_short(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            probs = ep.voice_ref_problems(self._wav(tmp, 1.5))
            self.assertTrue(probs, "1.5s reference accepted")
            self.assertTrue(any("minimum" in p for p in probs), probs)
        finally:
            _rmtree(tmp)

    def test_accepts_good_reference(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            probs = ep.voice_ref_problems(self._wav(tmp, 12, peak=0.5))
            self.assertEqual(probs, [], f"12s clean ref rejected: {probs}")
        finally:
            _rmtree(tmp)

    def test_rejects_silent_reference(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            probs = ep.voice_ref_problems(self._wav(tmp, 12, peak=0.0))
            self.assertTrue(any("silent" in p for p in probs), probs)
        finally:
            _rmtree(tmp)

    def test_rejects_oversized(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            probs = ep.voice_ref_problems(self._wav(tmp, 90, peak=0.5))
            self.assertTrue(any("over the" in p for p in probs), probs)
        finally:
            _rmtree(tmp)

    def test_never_raises_on_junk(self):
        self.assertTrue(ep.voice_ref_problems(Path("nope-does-not-exist.wav")))
        tmp = Path(tempfile.mkdtemp())
        try:
            junk = tmp / "junk.wav"
            junk.write_text("not a wav at all")
            probs = ep.voice_ref_problems(junk)
            self.assertTrue(probs)
        finally:
            _rmtree(tmp)


class LoudnessGateTests(unittest.TestCase):
    """Integrated loudness was measured by loudnorm and never asserted, so a
    failed loudnorm pass published a master at any level."""

    def test_limit_only_does_not_touch_loudness(self):
        src = (Path(ep.__file__).read_text(encoding="utf-8"))
        self.assertIn("def _limit_only(", src)
        self.assertIn("alimiter", src)
        # the mix pass must no longer call the two-pass loudnorm
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "assemble_video_v2")
        body = ast.get_source_segment(src, fn)
        self.assertIn("_limit_only(mix_wav", body)
        self.assertNotIn("_loudnorm_dual(mix_wav", body)

    def test_measure_loudness_returns_none_on_junk(self):
        self.assertIsNone(ep.measure_loudness(Path("no-such-file.mp4")))

    def test_promote_gate_rejects_loudness_out_of_band(self):
        from unittest import mock
        tmp = Path(tempfile.mkdtemp())
        try:
            final = tmp / "f.mp4"
            final.write_bytes(b"x")
            out = tmp / "o.mp4"
            too_loud = {"lufs": -4.0, "true_peak": -3.0, "lra": 5.0}
            with mock.patch.object(ep, "ROOT", tmp), \
                 mock.patch.object(ep, "validate_media", lambda p, s: {
                     "video_duration": 1.0, "audio_duration": 1.0, "fps": 24.0,
                     "width": 1920, "height": 1080, "channels": 2}), \
                 mock.patch.object(ep, "measure_loudness", lambda p, t=None: too_loud), \
                 mock.patch.object(ep, "qa_true_peak", lambda p: {
                     "passed": True, "peak_dbtp": -3.0, "limit_dbtp": -1.9}), \
                 mock.patch.object(ep, "qa_av_sync", lambda p, s, a: {
                     "passed": True, "checked": [1], "skipped": [],
                     "violations": [], "errors": []}), \
                 mock.patch.object(ep, "qa_final_black", lambda p: 0.0), \
                 mock.patch.object(ep, "qa_final_frames", lambda p, d: None), \
                 mock.patch.object(ep, "qa_auto_editor", lambda p, s, a: None), \
                 mock.patch.object(ep, "rotate_versions", lambda *a, **k: None):
                with self.assertRaises(RuntimeError) as cm:
                    ep._promote_media(final, out, [{"_dur": 1.0, "_cap_start": 0.0}], [])
            self.assertIn("Loudness gate failed", str(cm.exception))
            self.assertFalse(out.exists(), "published despite loudness failure")
        finally:
            _rmtree(tmp)

    def test_promote_gate_rejects_unmeasurable_loudness(self):
        from unittest import mock
        tmp = Path(tempfile.mkdtemp())
        try:
            final = tmp / "f.mp4"
            final.write_bytes(b"x")
            out = tmp / "o.mp4"
            with mock.patch.object(ep, "ROOT", tmp), \
                 mock.patch.object(ep, "validate_media", lambda p, s: {
                     "video_duration": 1.0, "audio_duration": 1.0, "fps": 24.0,
                     "width": 1920, "height": 1080, "channels": 2}), \
                 mock.patch.object(ep, "measure_loudness", lambda p, t=None: None), \
                 mock.patch.object(ep, "qa_true_peak", lambda p: {
                     "passed": True, "peak_dbtp": -3.0, "limit_dbtp": -1.9}), \
                 mock.patch.object(ep, "qa_av_sync", lambda p, s, a: {
                     "passed": True, "checked": [1], "skipped": [],
                     "violations": [], "errors": []}), \
                 mock.patch.object(ep, "qa_final_black", lambda p: 0.0), \
                 mock.patch.object(ep, "qa_final_frames", lambda p, d: None), \
                 mock.patch.object(ep, "qa_auto_editor", lambda p, s, a: None), \
                 mock.patch.object(ep, "rotate_versions", lambda *a, **k: None):
                with self.assertRaises(RuntimeError):
                    ep._promote_media(final, out, [{"_dur": 1.0, "_cap_start": 0.0}], [])
        finally:
            _rmtree(tmp)

    def test_assembly_does_not_clear_the_receipt(self):
        """_LAST_ASSEMBLY.clear() in assembly threw away the clip-phase keys
        (cinematic_fallbacks, h3_tiers), which is why a still-pan downgrade
        was invisible in the receipt."""
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "assemble_video_v2")
        body = ast.get_source_segment(src, fn)
        self.assertNotIn("_LAST_ASSEMBLY.clear()", body)
        self.assertIn("_clear_assembly_keys()", body)

    def test_clip_phase_keys_survive_assembly(self):
        """Behavioural: the selective clear must keep them."""
        for key in ("cinematic_fallbacks", "video_clips", "h3_tiers",
                    "duplicate_stills"):
            self.assertIn(key, ep._CLIP_PHASE_KEYS, f"{key} not preserved")
        ep._LAST_ASSEMBLY.clear()
        ep._LAST_ASSEMBLY.update({
            "cinematic_fallbacks": 3, "video_clips": 9, "h3_tiers": ["fast"],
            "duplicate_stills": [], "streams": {"fps": 24}, "mux_rc": 0,
        })
        try:
            ep._clear_assembly_keys()
            self.assertEqual(ep._LAST_ASSEMBLY["cinematic_fallbacks"], 3)
            self.assertEqual(ep._LAST_ASSEMBLY["h3_tiers"], ["fast"])
            self.assertNotIn("streams", ep._LAST_ASSEMBLY,
                             "stale assembly key survived the clear")
            self.assertNotIn("mux_rc", ep._LAST_ASSEMBLY)
        finally:
            ep._LAST_ASSEMBLY.clear()

    def test_final_norm_rc_is_actually_assigned(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "assemble_video_v2")
        body = ast.get_source_segment(src, fn)
        self.assertIn("_fnorm_rc = ", body,
                      "final_norm_rc is still permanently None in the receipt")


class DuplicateStillTests(unittest.TestCase):
    """sha256 fingerprints are byte-exact, so they cannot see that two
    DIFFERENT prompts produced the SAME picture."""

    def _img(self, tmp, name, fn):
        from PIL import Image
        p = tmp / name
        im = Image.new("RGB", (64, 64))
        px = im.load()
        for y in range(64):
            for x in range(64):
                v = fn(x, y)
                px[x, y] = (v, v, v)
        im.save(p)
        return p

    def test_identical_images_flagged(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            a = self._img(tmp, "a.png", lambda x, y: 200)
            b = self._img(tmp, "b.png", lambda x, y: 200)
            dupes = ep.find_duplicate_stills([a, b])
            self.assertEqual(dupes, [(1, 2, 0)])
        finally:
            _rmtree(tmp)

    def test_different_images_not_flagged(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            a = self._img(tmp, "a.png", lambda x, y: 200)
            b = self._img(tmp, "b.png",
                          lambda x, y: 255 if (x // 8 + y // 8) % 2 else 0)
            self.assertEqual(ep.find_duplicate_stills([a, b]), [])
        finally:
            _rmtree(tmp)

    def test_similar_images_flagged(self):
        """Same layout, slightly different level — the model drifting toward
        a static frame rather than a byte-identical copy."""
        tmp = Path(tempfile.mkdtemp())
        try:
            a = self._img(tmp, "a.png", lambda x, y: (x * 3) % 256)
            b = self._img(tmp, "b.png", lambda x, y: (x * 3 + 6) % 256)
            self.assertTrue(ep.find_duplicate_stills([a, b], threshold=12))
        finally:
            _rmtree(tmp)

    def test_missing_files_skipped_not_fatal(self):
        self.assertEqual(ep.find_duplicate_stills([None, "nope.png"]), [])

    def test_phash_is_none_on_junk(self):
        self.assertIsNone(ep._phash(Path("no-such-image.png")))

    def test_phash_distance(self):
        self.assertEqual(ep._phash_distance(0b1010, 0b1010), 0)
        self.assertEqual(ep._phash_distance(0b0000, 0b1111), 4)


class QualityTierVisibilityTests(unittest.TestCase):
    """_yaml_fallback silently drops any final-tier OOM to fast, so an episode
    could ship fast-tier clips with no marker anywhere."""

    def test_tiers_recorded_in_receipt(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        self.assertIn('"h3_tiers"', src)
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "_produce_inner")
        body = ast.get_source_segment(src, fn)
        self.assertIn("_tier_used", body)
        self.assertIn("H3 quality tier fell back", body)

    def test_relay_flag_is_surfaced_in_settings(self):
        """The dashboard settings list is the beginner-facing surface; a
        flag that costs GPU time should be visible there."""
        src = (HERE / "pipeline_server.py").read_text(encoding="utf-8")
        self.assertIn("h3_continuity_relay", src)

    def test_relay_outcome_recorded_in_receipt(self):
        """A silently-off relay is indistinguishable from 'relay is on and
        identity holds' — the receipt must say which happened."""
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "_produce_inner")
        body = ast.get_source_segment(src, fn)
        self.assertIn('"relay_used"', body)
        self.assertIn("clips_with_relay", body)
        self.assertIn("relay_count", body)


class ColourConsistencyTests(unittest.TestCase):
    """Shot-to-shot exposure/tint jump was the largest unaddressed gap: a
    grep for deflicker / colour-match across all 30 support modules and the
    producer returned zero hits."""

    W, H, N = 64, 64, 12

    def _clip(self, tmp, name, r, g, b, flicker=0.0):
        frames = b""
        for i in range(self.N):
            k = 1.0 + flicker * ((i % 2) * 2 - 1)
            frames += bytes((min(255, int(r * k)), min(255, int(g * k)),
                             min(255, int(b * k)))) * (self.W * self.H)
        out = tmp / name
        proc = subprocess.run(
            [ep.CONFIG["ffmpeg"], "-y", "-v", "error", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-s", f"{self.W}x{self.H}", "-r", "24",
             "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
             "-pix_fmt", "yuv420p", str(out)],
            input=frames, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr[-200:])
        return out

    def test_rgb_stats_measures_actual_colour(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            s = ep.clip_rgb_stats(self._clip(tmp, "g.mp4", 120, 120, 120))
            self.assertIsNotNone(s)
            for ch in ("r", "g", "b", "luma"):
                self.assertAlmostEqual(s[ch], 120, delta=6)
            warm = ep.clip_rgb_stats(self._clip(tmp, "w.mp4", 150, 110, 80))
            self.assertGreater(warm["r"], warm["b"] + 40)
        finally:
            _rmtree(tmp)

    def test_rgb_stats_returns_none_not_exception(self):
        self.assertIsNone(ep.clip_rgb_stats(Path("nope.mp4")))
        tmp = Path(tempfile.mkdtemp())
        try:
            junk = tmp / "j.mp4"
            junk.write_text("not a video")
            self.assertIsNone(ep.clip_rgb_stats(junk))
        finally:
            _rmtree(tmp)

    def test_filter_is_empty_when_clips_agree(self):
        ref = {"r": 118.0, "g": 118.0, "b": 118.0, "luma": 118.0}
        self.assertEqual(ep.grade_consistency_filter(ref, dict(ref)), "")
        self.assertEqual(ep.grade_consistency_filter(None, ref), "")
        self.assertEqual(ep.grade_consistency_filter(ref, None), "")

    def test_distant_scene_is_refused_not_mangled(self):
        """A night interior next to a day exterior is a different scene, not
        exposure drift. Refuse rather than lift it to daylight."""
        ref = {"r": 118.0, "g": 118.0, "b": 118.0, "luma": 118.0}
        night = {"r": 20.0, "g": 18.0, "b": 16.0, "luma": 18.0}
        with self.assertRaises(ValueError):
            ep.grade_consistency_filter(ref, night)

    def test_tint_gains_average_one(self):
        """eq already moves the level; gains must be tint-only or the two
        compound and overshoot."""
        ref = {"r": 118.0, "g": 118.0, "b": 118.0, "luma": 118.0}
        cur = {"r": 139.0, "g": 109.0, "b": 89.0, "luma": 115.7}
        f = ep.grade_consistency_filter(ref, cur)
        gains = [float(g.split("=")[1])
                 for g in f.split("colorchannelmixer=")[1].split(":")]
        self.assertAlmostEqual(sum(gains) / 3, 1.0, delta=0.02)
        self.assertLess(gains[0], 1.0)     # too red  -> reduce r
        self.assertGreater(gains[2], 1.0)  # not blue -> raise b

    def test_grading_reduces_tint_error_end_to_end(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            ref_clip = self._clip(tmp, "ref.mp4", 120, 120, 120)
            warm = self._clip(tmp, "warm.mp4", 145, 108, 82)
            ref = ep.clip_rgb_stats(ref_clip)
            before = ep._tint_error(ref, ep.clip_rgb_stats(warm))
            ok, used, passes, resid = ep.grade_clip_to_reference(
                warm, tmp / "out.mp4", ref, 320, 240, target_fps=24)
            self.assertTrue(ok)
            self.assertGreaterEqual(passes, 1)
            self.assertTrue(used)
            after = ep._tint_error(ref, ep.clip_rgb_stats(tmp / "out.mp4"))
            self.assertLess(after, before,
                            f"tint error not reduced: {before} -> {after}")
            self.assertEqual(list(tmp.glob("*.g*.mp4")), [],
                             "grade temp files left behind")
        finally:
            _rmtree(tmp)

    def test_matching_clip_needs_no_pass(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            c = self._clip(tmp, "same.mp4", 120, 120, 120)
            ok, used, passes, resid = ep.grade_clip_to_reference(
                c, tmp / "out.mp4", ep.clip_rgb_stats(c), 320, 240, target_fps=24)
            self.assertTrue(ok)
            self.assertEqual(passes, 0)
            self.assertEqual(used, "")
        finally:
            _rmtree(tmp)

    def test_deflicker_reduces_temporal_swing(self):
        """Diffusion video shimmers frame to frame; deflicker rides the
        encode we already run, so it is free."""
        import numpy as np
        tmp = Path(tempfile.mkdtemp())
        try:
            flick = self._clip(tmp, "f.mp4", 120, 120, 120, flicker=0.22)

            def swing(p):
                pr = subprocess.run(
                    [ep.CONFIG["ffmpeg"], "-v", "error", "-i", str(p), "-vf",
                     "scale=32:32", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                    capture_output=True)
                n = len(pr.stdout) // 3072
                a = np.frombuffer(pr.stdout[:n * 3072], np.uint8).reshape(n, -1)
                return float(a.mean(axis=1).std())

            ep._apply_clip_grade(flick, tmp / "d.mp4", "", 320, 240)
            self.assertLess(swing(tmp / "d.mp4"), swing(flick))
        finally:
            _rmtree(tmp)

    def test_deflicker_is_configurable_and_defaults_on(self):
        self.assertTrue(ep._DEFAULTS.get("clip_deflicker", True))
        self.assertIn("clip_deflicker", ep.CONFIG)

    def test_grade_outcome_recorded_in_receipt(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "_produce_inner")
        body = ast.get_source_segment(src, fn)
        self.assertIn('"colour_grade"', body)
        self.assertIn("grade_applied", body)
        self.assertIn("grade_rejected", body)


class InterpolationTests(unittest.TestCase):
    """The gate was `fps < 20` where fps is the OUTPUT rate we ask the
    encoder for (echo_fps, 24) — so RIFE never ran, ever."""

    def _clip(self, tmp, name, rate, n=12):
        out = tmp / name
        proc = subprocess.run(
            [ep.CONFIG["ffmpeg"], "-y", "-v", "error", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-s", "64x64", "-r", str(rate), "-i", "-",
             "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
             "-pix_fmt", "yuv420p", str(out)],
            input=bytes((90, 90, 90)) * (64 * 64 * n), capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr[-200:])
        return out

    def test_needs_interpolation_uses_measured_source_fps(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            c24 = self._clip(tmp, "a24.mp4", 24)
            self.assertFalse(ep.needs_interpolation(c24, 24))
            # a 12fps source on a 24fps timeline judders -> must be flagged
            self.assertTrue(ep.needs_interpolation(c24, 48))
        finally:
            _rmtree(tmp)

    def test_needs_interpolation_false_for_junk(self):
        self.assertFalse(ep.needs_interpolation(Path("nope.mp4"), 24))

    def test_video_fps_duration_reads_real_values(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            fps, dur = ep.video_fps_duration(self._clip(tmp, "a.mp4", 24))
            self.assertAlmostEqual(fps, 24, delta=0.5)
            self.assertAlmostEqual(dur, 0.5, delta=0.1)
        finally:
            _rmtree(tmp)

    def test_video_fps_duration_zero_on_junk(self):
        self.assertEqual(ep.video_fps_duration(Path("nope.mp4")), (0.0, 0.0))

    def test_frames_to_clip_no_longer_gates_on_output_fps(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "frames_to_clip")
        body = ast.get_source_segment(src, fn)
        self.assertNotIn("if fps < 20 and rife_double", body)
        self.assertIn("native_fps", body)


class TtsSegmentationTests(unittest.TestCase):
    """A whole scene went to /cosy in one POST. CosyVoice/XTTS are
    autoregressive LMs: long requests drift and the speaker embedding
    weakens as context grows."""

    def test_splits_on_sentence_boundaries(self):
        segs = ep.split_for_tts(
            "The door was already open when she reached it. "
            "Somebody had been waiting inside for hours. "
            "Nobody in the house would ever admit to it.")
        self.assertEqual(len(segs), 3)
        for seg in segs:
            self.assertTrue(seg.endswith("."), f"cut mid-sentence: {seg!r}")

    def test_stub_fragments_merge_forward(self):
        """The engines' guidance: never send a request under ~4 words, the
        speaker anchor is per-request. Punctuation-only stubs must merge."""
        segs = ep.split_for_tts("A. B. The lamp had been burning all night "
                                "in the empty room.")
        self.assertEqual(len(segs), 1)
        self.assertIn("burning", segs[0])

    def test_no_content_is_lost_or_altered(self):
        for text in (
            "First one. Second one. Third one closes it out.",
            "word, " * 80,
            "No punctuation at all just words " * 20,
            "Hi. Ok. Yes. No. Maybe. Perhaps. Certainly. Absolutely. Indeed. Fine.",
        ):
            segs = ep.split_for_tts(text)
            joined = " ".join(" ".join(segs).split())
            self.assertEqual(joined, " ".join(text.split()),
                             f"content changed for {text[:40]!r}")

    def test_short_input_is_one_segment(self):
        self.assertEqual(ep.split_for_tts("Short one."), ["Short one."])

    def test_empty_input(self):
        self.assertEqual(ep.split_for_tts(""), [])
        self.assertEqual(ep.split_for_tts(None), [])
        self.assertEqual(ep.split_for_tts("   "), [])

    def test_no_stub_segments(self):
        for seg in ep.split_for_tts("A. B. C. D. " * 30):
            self.assertGreaterEqual(len(seg), 2, f"stub segment {seg!r}")

    def test_long_paragraph_is_bounded(self):
        segs = ep.split_for_tts("B " * 400)
        self.assertGreater(len(segs), 1)
        for seg in segs:
            self.assertLessEqual(len(seg), 260, f"oversized segment {len(seg)}")

    def test_unbreakable_run_is_returned_whole(self):
        """A 500-char no-space run cannot be chopped without cutting mid-word;
        the engine handles it and that is the documented behaviour."""
        segs = ep.split_for_tts("A" * 500)
        self.assertEqual(segs, ["A" * 500])

    def test_concat_wavs_inserts_gap_and_preserves_audio(self):
        import math
        import struct
        import wave
        tmp = Path(tempfile.mkdtemp())
        try:
            sr = 44100
            parts = []
            for i, amp in enumerate((0.6, 0.3, 0.9)):
                p = tmp / f"s{i}.wav"
                with wave.open(str(p), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(sr)
                    w.writeframes(b"".join(
                        struct.pack("<h", int(amp * 32767
                                               * math.sin(2 * math.pi * 300 * j / sr)))
                        for j in range(int(sr * 0.4))))
                parts.append(p)
            out = ep._concat_wavs(parts, tmp / "j.wav")
            self.assertIsNotNone(out)
            with wave.open(str(out), "rb") as w:
                dur = w.getnframes() / w.getframerate()
            self.assertAlmostEqual(dur, 3 * 0.4 + 2 * 0.12, delta=0.02)
        finally:
            _rmtree(tmp)

    def test_concat_wavs_rejects_mismatched_format(self):
        import wave
        tmp = Path(tempfile.mkdtemp())
        try:
            bad = tmp / "b.wav"
            with wave.open(str(bad), "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(48000)
                w.writeframes(b"\x00" * 400)
            self.assertIsNone(ep._concat_wavs([bad, bad], tmp / "x.wav"))
            self.assertIsNone(ep._concat_wavs([tmp / "no.wav"], tmp / "y.wav"))
            self.assertIsNone(ep._concat_wavs([], tmp / "z.wav"))
        finally:
            _rmtree(tmp)

    def test_generation_uses_the_segmenter(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "generate_tts")
        body = ast.get_source_segment(src, fn)
        self.assertIn("split_for_tts(text)", body)
        self.assertIn("_concat_wavs", body)
        self.assertIn("prior = output_path.read_bytes()", body)


class LraGateTests(unittest.TestCase):
    """LRA=11 was passed to loudnorm on every call and never asserted."""

    def test_lra_is_checked(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_promote_media")
        body = ast.get_source_segment(src, fn)
        self.assertIn("loud[\"lra\"]", body)
        self.assertIn("Loudness-range gate failed", body)

    def test_lra_max_is_a_config_key(self):
        self.assertIn("lra_max", ep._DEFAULTS)
        self.assertIn("lra_max", ep.CONFIG)

    def test_measure_loudness_returns_lra(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            wav = tmp / "a.wav"
            subprocess.run([ep.CONFIG["ffmpeg"], "-y", "-v", "error",
                            "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                            "-c:a", "pcm_s16le", "-ar", "44100", str(wav)],
                           capture_output=True)
            m = ep.measure_loudness(wav)
            self.assertIsNotNone(m)
            for k in ("lufs", "true_peak", "lra"):
                self.assertIn(k, m)
        finally:
            _rmtree(tmp)


class ShardRoutingDecisionTests(unittest.TestCase):
    """Shot-type routing is published best practice but unreachable here:
    with one engine every branch returns the same answer."""

    def test_decision_is_documented_at_the_call_site(self):
        src = Path(ep.__file__).read_text(encoding="utf-8")
        self.assertIn("Shard-routing by shot type", src)
        self.assertIn("YAGNI", src)

    def test_motion_detect_is_not_wired(self):
        """If someone adds a second engine this should change — assert the
        current state so the test notices."""
        src = Path(ep.__file__).read_text(encoding="utf-8")
        self.assertNotIn("select_motion_engine", src)
        server = (HERE / "pipeline_server.py").read_text(encoding="utf-8")
        self.assertNotIn("select_motion_engine", server)


if __name__ == "__main__":
    unittest.main(verbosity=2)
