#!/usr/bin/env python3
"""Behavioural tests for the dashboard's MUTATING endpoints.

ponytail: these routes had NO tests, and two bugs shipped in them that a
one-line unit test would have caught:

  * `api_settings_set` and `api_set_engine` logged via a bare `logger` that the
    module never defines, so the exception paths raised NameError inside an
    `except` block, masking the real error with a 500.
  * `api_set_engine` called `ep.load_json_file`, which does not exist — that
    name lives in json_util and was never imported into episode_producer. The
    endpoint raised AttributeError on its first line of work.

The old code returned 200 for a change that could not happen, so nothing ever
called these in a test. "It returns 200" was never the property worth pinning;
"the tier actually flips and the caller is told the truth" is.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import episode_producer as ep
import pipeline_server as srv


class MutatingEndpointTests(unittest.TestCase):
    """Every test restores config.json, so run order does not matter."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(srv.app)

    def setUp(self):
        # Live config.json is machine-local/untracked: on a fresh clone
        # seed from the tracked example (and don't leave one behind).
        self._had_cfg = ep.CONFIG_FILE.exists()
        _src = ep.CONFIG_FILE if self._had_cfg \
            else ep.CONFIG_FILE.with_name("config.example.json")
        self._cfg_text = _src.read_text(encoding="utf-8")
        if not self._had_cfg:
            # Seed the live file so later direct CONFIG_FILE reads work.
            ep.CONFIG_FILE.write_text(self._cfg_text, encoding="utf-8")
        self._cfg = json.loads(self._cfg_text)
        self._live = dict(ep.CONFIG)

    def tearDown(self):
        if self._had_cfg:
            ep.CONFIG_FILE.write_text(self._cfg_text, encoding="utf-8")
        else:
            ep.CONFIG_FILE.unlink(missing_ok=True)
        ep.CONFIG.clear()
        ep.CONFIG.update(self._live)

    def test_a_ledger_write_failure_names_the_cause(self):
        """tokens._save deliberately raises so a lost charge cannot be reported
        as a successful one. That turns /api/tokens/grant into a bare 500 with
        no `detail`, while the two mutating config routes name the cause — a
        grant that silently vanishes is the token equivalent of the
        "returned 200 for a change that could not happen" bug."""
        with patch.object(srv.token_bucket, "grant",
                          side_effect=OSError("ledger is locked by pid 4")):
            r = self.client.post("/api/tokens/grant",
                                 json={"n": 5, "reason": "new image"})
        self.assertEqual(r.status_code, 500, r.text)
        self.assertIn("ledger is locked by pid 4", r.text,
                      "the 500 must name why the ledger could not be written")

    def test_mutating_requests_require_local_host_and_origin(self):
        # Mirror of the :8010 guard: a web page visited during a render
        # must not be able to simple-request POST this server.
        r = self.client.post("/api/tokens/grant",
                             json={"n": 5, "reason": "x"},
                             headers={"Origin": "https://evil.example.com"})
        self.assertEqual(r.status_code, 403, r.text)
        r = self.client.post("/api/tokens/grant",
                             json={"n": 5, "reason": "x"},
                             headers={"Host": "evil.example.com"})
        self.assertEqual(r.status_code, 403, r.text)
        # GETs untouched.
        r = self.client.get("/api/chapters",
                            headers={"Origin": "https://evil.example.com"})
        self.assertIn(r.status_code, (200, 404), r.text)

    def test_a_successful_grant_reports_the_new_balance(self):
        # against a scratch ledger: a real grant writes the real one
        with tempfile.TemporaryDirectory() as td:
            led = Path(td) / "tokens.json"
            with patch.object(srv.token_bucket, "_file", lambda: led):
                r = self.client.post("/api/tokens/grant",
                                     json={"n": 3, "reason": "new image"})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json(), {"balance": 3, "granted": 3})
                self.assertEqual(json.loads(led.read_text(encoding="utf-8")),
                                 {"balance": 3, "last_grant_reason": "new image"})

    # -- /api/config/engine ------------------------------------------------
    def test_switching_quality_actually_flips_the_render(self):
        """The headline bug: this wrote config.yaml, which config.json beats,
        so the tier never changed and the route still reported 200."""
        target = "final" if ep.CONFIG.get("quality") == "fast" else "fast"
        r = self.client.post("/api/config/engine",
                             json={"engine": "h3", "quality": target})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertTrue(body["applied"],
                        f"reported applied={body.get('applied')} for {target}")
        self.assertEqual(body["quality"], target)
        # 1. the authoritative file on disk
        on_disk = json.loads(ep.CONFIG_FILE.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["quality"], target,
                         "config.json is what the render reads")
        # 2. the live in-process config, for the next render in this process
        self.assertEqual(ep.CONFIG["quality"], target)

    def test_engine_rejects_an_unknown_value(self):
        for engine in ("wan", "", "H3"):
            r = self.client.post("/api/config/engine",
                                 json={"engine": engine, "quality": "fast"})
            self.assertEqual(r.status_code, 400, f"engine={engine!r} accepted")

    def test_quality_rejects_an_unknown_tier(self):
        for q in ("Final", "best", ""):
            r = self.client.post("/api/config/engine",
                                 json={"engine": "h3", "quality": q})
            self.assertEqual(r.status_code, 400, f"quality={q!r} accepted")

    def test_a_failed_disk_write_is_reported_not_swallowed(self):
        """Returning 200 for a change that never reached disk is the exact
        failure mode this endpoint had."""
        with patch.object(ep, "_atomic_write_json",
                          side_effect=OSError("disk locked")):
            r = self.client.post("/api/config/engine",
                                 json={"engine": "h3", "quality": "final"})
        self.assertEqual(r.status_code, 500)
        self.assertIn("not written", r.json()["detail"])

    def test_the_engine_switch_never_rewrites_config_yaml(self):
        """config.yaml carries 46 lines of comments explaining the precedence
        rules. Mirroring into it accomplished nothing (config.json wins) except
        destroying those comments via yaml.dump and leaving a value that
        disagrees with the real one."""
        yaml_path = Path(srv.__file__).parent / "pipeline" / "config.yaml"
        if not yaml_path.exists():
            self.skipTest("no config.yaml in this checkout")
        before = yaml_path.read_text(encoding="utf-8")
        self.client.post("/api/config/engine",
                         json={"engine": "h3", "quality": "final"})
        after = yaml_path.read_text(encoding="utf-8")
        self.assertEqual(before, after,
                         "config.yaml must not be rewritten by an API call")

    # -- /api/settings -----------------------------------------------------
    def test_out_of_range_value_is_clamped_and_reported(self):
        """The dashboard advertised image_cfg 4-8 while the producer caps it at
        4 and ships 1.0 — it could write a value the producer calls broken."""
        r = self.client.post("/api/settings",
                             json={"key": "image_cfg", "value": 99.0})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertTrue(body["clamped"], "a clamped write must say so")
        self.assertEqual(body["effective"], ep._CONFIG_SCHEMA["image_cfg"][2])
        self.assertNotEqual(body["effective"], 99.0)
        self.assertLessEqual(body["effective"],
                             ep._CONFIG_SCHEMA["image_cfg"][2],
                             "the producer schema is the contract")

    def test_the_producer_schema_is_what_actually_clamps(self):
        """Whose clamp runs first — the endpoint's, or the producer's?

        This pins the layering so a future reader does not mistake the
        `ep._validate_config` call in api_settings_set for the thing enforcing
        the bound. Today the ENDPOINT clamps (SETTINGS_SCHEMA is a subset of
        _CONFIG_SCHEMA), and that subset relationship is enforced by
        test_settings_bounds_never_exceed_the_producer_schema. If someone
        widens a dashboard bound past the producer's, this test flips and says
        so instead of the two silently disagreeing.
        """
        spec = next(s for s in srv.SETTINGS_SCHEMA if s["key"] == "image_cfg")
        _typ, plo, phi = ep._CONFIG_SCHEMA["image_cfg"]
        self.assertTrue(spec["max"] <= phi,
                        "dashboard max exceeds the producer's; the producer's "
                        "clamp is now the one doing the work")
        # and with a valid value nothing clamps at all
        r = self.client.post("/api/settings",
                             json={"key": "image_cfg", "value": 2.0})
        self.assertEqual(r.json()["effective"], 2.0)
        self.assertFalse(r.json()["clamped"])

    def test_in_range_value_takes_effect(self):
        r = self.client.post("/api/settings",
                             json={"key": "image_cfg", "value": 2.0})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["effective"], 2.0)
        self.assertEqual(ep.CONFIG["image_cfg"], 2.0)
        self.assertEqual(
            json.loads(ep.CONFIG_FILE.read_text(encoding="utf-8"))["image_cfg"],
            2.0)

    def test_unknown_key_is_rejected(self):
        r = self.client.post("/api/settings",
                             json={"key": "not_a_setting", "value": 1})
        self.assertEqual(r.status_code, 400)

    def test_settings_bounds_never_exceed_the_producer_schema(self):
        """Structural guard: the dashboard's UI bounds are a convenience, the
        producer's schema is the contract. They must not diverge again."""
        for spec in srv.SETTINGS_SCHEMA:
            key = spec["key"]
            if key not in ep._CONFIG_SCHEMA:
                continue
            _typ, plo, phi = ep._CONFIG_SCHEMA[key]
            with self.subTest(key=key):
                dlo, dhi = spec.get("min"), spec.get("max")
                self.assertTrue(dlo is None or plo is None or dlo >= plo,
                                f"{key}: dashboard min {dlo} below producer {plo}")
                self.assertTrue(dhi is None or phi is None or dhi <= phi,
                                f"{key}: dashboard max {dhi} above producer {phi}")

    def test_settings_suggestions_do_not_recommend_a_broken_value(self):
        """The hint used to read 'h3_steps: 8 = PDD distilled (recommended)'
        while the producer's own defaults record that 8 steps produced clips
        which ignored the reference still entirely."""
        for spec in srv.SETTINGS_SCHEMA:
            hint = (spec.get("hint") or "")
            with self.subTest(key=spec["key"]):
                if spec["key"] == "h3_steps":
                    # Shipped steps are 4 (turbo-LoRA native since
                    # 2026-12-09); the hint used to recommend 8, which the
                    # producer's own defaults record as producing clips
                    # that ignore the reference still. Check the
                    # rule, not a magic digit: a hint that calls any value
                    # "recommended" while the shipped value differs is wrong.
                    recommended = hint.lower()
                    if "recommended" in recommended:
                        shipped = ep.CONFIG.get("h3_steps")
                        self.assertIn(str(shipped), hint,
                                      f"h3_steps hint recommends a value other "
                                      f"than the shipped {shipped}: {hint!r}")
                    self.assertNotIn("8 = ", hint,
                                     "the stale '8 steps is recommended' advice "
                                     "is back")

    # -- misc honesty ------------------------------------------------------
    def test_phase_ladder_puts_a_stopped_run_at_a_terminal_step(self):
        """'stopped' was handled in the staleness check but not the ladder, so
        cur was -1 and every step rendered as todo after a Stop."""
        import re
        src = Path(srv.__file__).read_text(encoding="utf-8")
        block = re.search(r"PHASES = \[.*?\]\s*\n\s*order = .*?\n\s*phases = ",
                          src, re.S)
        self.assertIsNotNone(block)
        body = block.group(0)
        self.assertIn('("stopped", "idle")', body,
                      "the terminal-phase branch is gone")
        self.assertIn("len(PHASES) - 1", body,
                      "a terminal phase must land past the LAST real step")

    def test_caption_endpoint_refuses_paths_outside_images(self):
        """/api/caption joined an unvalidated name onto images/, so `../../..`
        escaped the directory and the 404-vs-200 split was an existence oracle
        for any path on disk."""
        for bad in ("../../../Windows/win.ini",
                    "..\\..\\..\\Windows\\win.ini",
                    "C:/Windows/win.ini"):
            with self.subTest(path=bad):
                r = self.client.post("/api/caption", json={"image": bad})
                self.assertIn(r.status_code, (400, 404),
                              f"{bad} -> {r.status_code} (200 means it read it)")
                self.assertNotEqual(r.status_code, 200)

    def test_cancel_all_is_honest_when_there_is_nothing_to_stop(self):
        r = self.client.post("/api/tasks/cancel-all")
        self.assertEqual(r.status_code, 200)
        self.assertIn("cancelled", r.json())
        if not r.json()["cancelled"]:
            self.assertTrue(r.json().get("reason"),
                            "a False answer needs a reason")


    # -- voice_speeds / per-render overrides / new keys ----------------------
    def test_voice_speeds_merges_and_clamps(self):
        cfg = json.loads(ep.CONFIG_FILE.read_text(encoding="utf-8"))
        cfg["voice_speeds"] = {"Existing": 1.2}
        ep.CONFIG_FILE.write_text(json.dumps(cfg), encoding="utf-8")
        ep.CONFIG["voice_speeds"] = {"Existing": 1.2}
        r = self.client.post("/api/settings",
                             json={"key": "voice_speeds", "value": {"Hero": 3.0, "Villain": 0.1}})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertTrue(body["clamped"])
        self.assertTrue(body["live_applied"])
        merged = {"Existing": 1.2, "Hero": 2.0, "Villain": 0.5}
        self.assertEqual(body["effective"], merged)
        self.assertEqual(ep.CONFIG["voice_speeds"], merged)
        self.assertEqual(json.loads(ep.CONFIG_FILE.read_text(encoding="utf-8"))["voice_speeds"],
                         merged)

    def test_voice_speeds_non_dict_rejected(self):
        r = self.client.post("/api/settings",
                             json={"key": "voice_speeds", "value": "fast"})
        self.assertEqual(r.status_code, 400)

    def test_tts_replacements_merges_and_get_includes(self):
        cfg = json.loads(ep.CONFIG_FILE.read_text(encoding="utf-8"))
        cfg["tts_replacements"] = {"Existing": "ex-IST-ing"}
        ep.CONFIG_FILE.write_text(json.dumps(cfg), encoding="utf-8")
        ep.CONFIG["tts_replacements"] = {"Existing": "ex-IST-ing"}
        r = self.client.post("/api/settings",
                             json={"key": "tts_replacements",
                                   "value": {"Talia": "TAH-lee-ah"}})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertFalse(r.json()["clamped"])
        merged = {"Existing": "ex-IST-ing", "Talia": "TAH-lee-ah"}
        self.assertEqual(r.json()["effective"], merged)
        self.assertEqual(ep.CONFIG["tts_replacements"], merged)
        self.assertEqual(
            json.loads(ep.CONFIG_FILE.read_text(encoding="utf-8"))["tts_replacements"],
            merged)
        got = self.client.get("/api/settings")
        self.assertEqual(got.json()["values"]["tts_replacements"], merged)

    def test_tts_replacements_non_dict_and_oversize_rejected(self):
        # Helper-level, not HTTP: /api/settings is rate-limited to 10/min and
        # this suite already spends most of that budget on HTTP posts.
        from fastapi import HTTPException
        for bad in ("Talia", {"Talia": "x" * 201}, {"": "x"}, ["Talia"]):
            with self.subTest(bad=str(bad)[:30]):
                with self.assertRaises(HTTPException) as ctx:
                    srv._clean_tts_replacements(bad)
                self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(srv._clean_tts_replacements({"Talia": 3}),
                         {"Talia": "3"})

    def test_scene_num_degrades_bad_values(self):
        self.assertEqual(srv._scene_num({"scene_number": 3}, 9), 3)
        self.assertEqual(srv._scene_num({"scene_number": "4"}, 9), 4)
        self.assertEqual(srv._scene_num({"scene_number": None}, 9), 10)
        self.assertEqual(srv._scene_num({}, 9), 10)

    def test_unknown_override_key_is_skipped(self):
        # Stale tabs from before a settings change may still send removed
        # keys; they are dropped, not fatal to the whole request.
        self.assertEqual(srv._validate_overrides({"not_a_key": 1}), {})
        self.assertEqual(
            srv._validate_overrides({"not_a_key": 1, "voice_speed": 1.5}),
            {"voice_speed": 1.5})

    def test_override_validation_select_and_clamp(self):
        from fastapi import HTTPException
        with self.assertRaises(HTTPException) as ctx:
            srv._validate_overrides({"platform": "bogus"})
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(srv._validate_overrides({"voice_speed": 99.0}), {"voice_speed": 2.0})
        self.assertEqual(srv._validate_overrides({"voice_speeds": {"Hero": 3.0}}),
                         {"voice_speeds": {**dict(ep.CONFIG.get("voice_speeds") or {}), "Hero": 2.0}})
        with self.assertRaises(HTTPException):
            srv._validate_overrides({"voice_speeds": "fast"})

    def test_non_finite_float_is_rejected_not_clamped(self):
        # max(min, min(max, nan)) silently yields max; nan/inf must 400.
        from fastapi import HTTPException
        for bad in (float("nan"), float("inf"), float("-inf"), "NaN", "Infinity"):
            with self.subTest(bad=bad):
                with self.assertRaises(HTTPException) as ctx:
                    srv._validate_overrides({"voice_speed": bad})
                self.assertEqual(ctx.exception.status_code, 400)
                with self.assertRaises(HTTPException):
                    srv._validate_overrides({"voice_speeds": {"Hero": bad}})
        for bad in ("NaN", "Infinity"):
            r = self.client.post("/api/settings",
                                 content=f'{{"key": "voice_speed", "value": {bad}}}',
                                 headers={"content-type": "application/json"})
            self.assertEqual(r.status_code, 400, r.text)

    def test_override_voice_speeds_tolerates_non_dict_base(self):
        # Hand-edited config voice_speeds="fast" used to ValueError here.
        ep.CONFIG["voice_speeds"] = "fast"
        self.assertEqual(srv._validate_overrides({"voice_speeds": {"Hero": 1.2}}),
                         {"voice_speeds": {"Hero": 1.2}})

    def test_settings_get_covers_new_keys(self):
        r = self.client.get("/api/settings")
        self.assertEqual(r.status_code, 200, r.text)
        values = r.json()["values"]
        for key in ("quality", "fps", "lufs_target", "audio_ducking", "max_scene_clip_sec",
                    "beat_min_sec", "encode_crf", "burn_crf", "still_width", "still_height",
                    "narration_gap", "music_track", "caption_outline", "voice_speeds"):
            self.assertIn(key, values, key)
        spec = next(s for s in srv.SETTINGS_SCHEMA if s["key"] == "platform")
        self.assertEqual(sorted(spec["options"]),
                         ["landscape", "reels", "shorts", "tiktok", "vertical", "youtube"])

    # -- /api/settings/batch + /api/music/tracks ----------------------------
    def test_batch_applies_multi_key_and_reports_clamp(self):
        r = self.client.post("/api/settings/batch",
                             json={"values": {"quality": "final", "encode_crf": 99,
                                              "voice_speed": 1.1}})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertTrue(body["clamped"], "encode_crf 99 must report clamped")
        self.assertTrue(body["live_applied"])
        self.assertEqual(body["applied"]["quality"], "final")
        self.assertEqual(body["applied"]["encode_crf"], 28)
        self.assertEqual(body["applied"]["voice_speed"], 1.1)
        self.assertEqual(body["saved"], body["applied"])
        self.assertEqual(body["requested"]["encode_crf"], 99)
        disk = json.loads(ep.CONFIG_FILE.read_text(encoding="utf-8"))
        self.assertEqual(disk["quality"], "final")
        self.assertEqual(disk["encode_crf"], 28)
        self.assertEqual(ep.CONFIG["encode_crf"], 28)

    def test_batch_unknown_key_400_and_config_byte_identical(self):
        before = ep.CONFIG_FILE.read_bytes()
        r = self.client.post("/api/settings/batch",
                             json={"values": {"quality": "final", "not_a_key": 1}})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(ep.CONFIG_FILE.read_bytes(), before,
                         "one bad key must write NOTHING")

    def test_batch_invalid_select_400_and_unchanged(self):
        before = ep.CONFIG_FILE.read_bytes()
        r = self.client.post("/api/settings/batch",
                             json={"values": {"quality": "bogus", "voice_speed": 1.1}})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(ep.CONFIG_FILE.read_bytes(), before)

    def test_batch_non_finite_400_and_unchanged(self):
        before = ep.CONFIG_FILE.read_bytes()
        for payload in ('{"values": {"voice_speed": NaN}}',
                        '{"values": {"voice_speed": Infinity}}',
                        '{"values": {"voice_speed": 1' + "0" * 400 + "}}",
                        '{"values": {"voice_speeds": {"Hero": NaN}}}'):
            with self.subTest(payload=payload[:40]):
                r = self.client.post("/api/settings/batch", content=payload,
                                     headers={"content-type": "application/json"})
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(ep.CONFIG_FILE.read_bytes(), before)

    def test_batch_string_must_be_str(self):
        before = ep.CONFIG_FILE.read_bytes()
        r = self.client.post("/api/settings/batch",
                             json={"values": {"music_track": {"x": 1}}})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(ep.CONFIG_FILE.read_bytes(), before)

    def test_batch_bool_is_not_a_number_and_single_agrees(self):
        # True is an int in Python; without an explicit guard it clamped to a
        # real setting (encode_crf=True -> 12) and voice_speed=True slipped
        # through unclamped (1.0 == True). Both endpoints must reject it.
        try:
            srv.limiter.reset()
        except Exception:
            pass
        before = ep.CONFIG_FILE.read_bytes()
        for payload in ({"values": {"encode_crf": True}},
                        {"values": {"voice_speed": True}}):
            r = self.client.post("/api/settings/batch", json=payload)
            self.assertEqual(r.status_code, 400, r.text)
            self.assertEqual(ep.CONFIG_FILE.read_bytes(), before)
        r = self.client.post("/api/settings",
                             json={"key": "encode_crf", "value": True})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(ep.CONFIG_FILE.read_bytes(), before)

    def test_batch_voice_speeds_merges_and_clamps(self):
        cfg = json.loads(ep.CONFIG_FILE.read_text(encoding="utf-8"))
        cfg["voice_speeds"] = {"Existing": 1.2}
        ep.CONFIG_FILE.write_text(json.dumps(cfg), encoding="utf-8")
        ep.CONFIG["voice_speeds"] = {"Existing": 1.2}
        r = self.client.post("/api/settings/batch",
                             json={"values": {"voice_speeds": {"Hero": 3.0},
                                              "voice_speed": 1.1}})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertTrue(body["clamped"])
        merged = {"Existing": 1.2, "Hero": 2.0}
        self.assertEqual(body["applied"]["voice_speeds"], merged)
        self.assertEqual(body["applied"]["voice_speed"], 1.1)
        self.assertEqual(ep.CONFIG["voice_speeds"], merged)
        self.assertEqual(json.loads(ep.CONFIG_FILE.read_text(encoding="utf-8"))["voice_speeds"],
                         merged)

    def test_music_tracks_endpoint_lists_mp3_and_wav_sorted(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "b.mp3").write_bytes(b"x")
            Path(td, "a.wav").write_bytes(b"x")
            Path(td, "notes.txt").write_bytes(b"x")
            with patch.dict(ep.CONFIG, {"music_dir": td}):
                r = self.client.get("/api/music/tracks")
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json(), {"tracks": ["a.wav", "b.mp3"]})

    def test_music_tracks_endpoint_empty_and_missing_dir(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(ep.CONFIG, {"music_dir": td}):
                r = self.client.get("/api/music/tracks")
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json(), {"tracks": []})
            with patch.dict(ep.CONFIG, {"music_dir": str(Path(td) / "nope")}):
                r = self.client.get("/api/music/tracks")
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json(), {"tracks": []})


class ProducerSettingsTests(unittest.TestCase):
    def test_last_render_picks_newest_finished_video(self):
        import os
        with tempfile.TemporaryDirectory() as td:
            vids = Path(td) / "videos"
            vids.mkdir()
            for name, mt in (("ch003_youtube.mp4", 1000), ("ch008_youtube.mp4", 2000),
                             ("ch009_youtube.candidate.mp4", 3000), ("ch010_youtube.v2.mp4", 4000)):
                p = vids / name
                p.write_bytes(b"x")
                os.utime(p, (mt, mt))

            class N:
                def videos_dir(self):
                    return vids

            class Empty:
                def videos_dir(self):
                    return Path(td) / "nope"

            self.assertEqual(srv._last_render(N()), (2000.0, 8))
            self.assertEqual(srv._last_render(Empty()), (None, None))

    def test_override_applies_only_for_that_render_and_restores(self):
        import contextlib
        orig_speed = ep.CONFIG.get("voice_speed")
        orig_disk = ep.CONFIG_FILE.read_text(encoding="utf-8")
        seen = {}

        def fake_inner(chapter_num, preserve=False, redo_scene_num=None):
            seen["voice_speed"] = ep.CONFIG.get("voice_speed")
            seen["animation_style"] = ep.CONFIG.get("animation_style")
            return {"ok": True}

        with patch.object(ep, "_produce_inner", fake_inner), \
                patch.object(ep, "_render_ownership", lambda: contextlib.nullcontext()), \
                patch.object(ep, "ensure_services", lambda **k: (True, "")), \
                patch.object(ep, "require_phase", lambda *a, **k: None), \
                patch.object(ep, "should_stop", lambda: False), \
                patch.object(ep, "set_progress", lambda *a, **k: None), \
                patch.object(ep, "_write_pid", lambda: None), \
                patch.object(ep, "_clear_pid", lambda: None), \
                patch.object(ep, "_keep_awake_on", lambda: None), \
                patch.object(ep, "_keep_awake_off", lambda: None):
            out = ep.produce_episode(1, overrides={"voice_speed": 1.5,
                                                    "animation_style": "gothic"})
        self.assertEqual(out, {"ok": True})
        self.assertEqual(seen["voice_speed"], 1.5)
        self.assertEqual(seen["animation_style"], "gothic")
        self.assertEqual(ep.CONFIG.get("voice_speed"), orig_speed,
                         "override must be restored after the render")
        self.assertEqual(ep.CONFIG_FILE.read_text(encoding="utf-8"), orig_disk,
                         "overrides must never persist to config.json")

    def test_music_track_pin_wins(self):
        with patch.dict(ep.CONFIG, {"music_track": "b.mp3"}):
            got = ep.pick_music_track([Path("a.mp3"), Path("b.mp3")], [{"mood": "tense"}])
        self.assertEqual(Path(got).name, "b.mp3")

    def test_music_track_pin_case_and_separator_insensitive(self):
        tracks = [Path("a.mp3"), Path("b.mp3")]
        for pin in ("B.MP3", "music/b.mp3", "music\\b.mp3", "Music/B.MP3"):
            with patch.dict(ep.CONFIG, {"music_track": pin}):
                self.assertEqual(Path(ep.pick_music_track(tracks)).name, "b.mp3", pin)

    def test_music_track_unmatched_pin_warns_and_falls_back(self):
        import contextlib, io
        out = io.StringIO()
        with patch.dict(ep.CONFIG, {"music_track": "nope.mp3"}), \
                contextlib.redirect_stdout(out):
            got = ep.pick_music_track([Path("a.mp3"), Path("b.mp3")])
        self.assertEqual(Path(got).name, "a.mp3")
        self.assertIn("nope.mp3", out.getvalue())
        self.assertIn("not found", out.getvalue())

    def test_select_options_match_producer_constants(self):
        # Dashboard/workbench selects are built from ep constants; the
        # settings schema hardcodes the same lists for override validation.
        # Drift turns a picker choice into a 400 at Start.
        plat = next(s for s in srv.SETTINGS_SCHEMA if s["key"] == "platform")
        self.assertEqual(sorted(plat["options"]), sorted(ep.PLATFORMS))
        style = next(s for s in srv.SETTINGS_SCHEMA if s["key"] == "animation_style")
        self.assertEqual(sorted(style["options"]), sorted(ep.ANIMATION_STYLES))

    def test_voice_speed_for_tolerates_non_dict_and_matches_case(self):
        with patch.dict(ep.CONFIG, {"voice_speeds": {"Hero Chan": 0.8},
                                    "voice_speed": 1.25}):
            self.assertEqual(ep._voice_speed_for("hero_chan"), 0.8)
        with patch.dict(ep.CONFIG, {"voice_speeds": "fast", "voice_speed": 1.25}):
            self.assertEqual(ep._voice_speed_for("hero_chan"), 1.25)

    def test_tts_replacements_applied(self):
        with patch.dict(ep.CONFIG, {"tts_replacements": {"Edvyn": "Edvin"}}):
            self.assertEqual(ep.clean_tts_text("Edvyn ran."), "Edvin ran.")

    def test_narration_gap_from_config(self):
        with tempfile.NamedTemporaryFile(suffix=".wav") as tf:
            with patch.dict(ep.CONFIG, {"narration_gap": 0.5, "fps": 24}), \
                    patch.object(ep, "audio_duration", lambda p: 1.0):
                scenes = [{}]
                ep.compute_scene_durations(scenes, [tf.name])
        self.assertEqual(scenes[0]["_dur"], 1.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
