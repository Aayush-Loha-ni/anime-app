import httpx
import unittest


class NiceGUIDashboardTests(unittest.TestCase):
    def test_module_imports_without_side_effects(self):
        import nicegui_dashboard as v3
        self.assertEqual(v3.BASE, "http://127.0.0.1:8000")
        self.assertTrue(callable(v3.mount_v3))
        self.assertFalse(hasattr(v3, "mount_v2"))

    def test_mount_v3_registers_on_plain_fastapi_app(self):
        from fastapi import FastAPI
        import nicegui_dashboard as v3
        app = FastAPI()
        v3.mount_v3(app)  # must not raise
        paths = [getattr(r, "path", "") for r in app.routes]
        self.assertIn("/v3", paths)

    def test_double_mount_does_not_raise(self):
        from fastapi import FastAPI
        import nicegui_dashboard as v3
        v3.mount_v3(FastAPI())
        v3.mount_v3(FastAPI())

    def test_api_helpers_coerce_bad_payloads(self):
        import asyncio
        import nicegui_dashboard as v3

        def located(payload, status=200):
            def handler(request):
                return httpx.Response(status, json=payload)
            return httpx.MockTransport(handler)

        async def run():
            async with httpx.AsyncClient(transport=located([1, 2])) as c:
                r = await v3._api_get(c, "http://x", "/api/status")
                self.assertIn("_error", r)
            async with httpx.AsyncClient(transport=located({"ok": True})) as c:
                r = await v3._api_post(c, "http://x", "/api/stop")
                self.assertEqual(r, {"ok": True})
            async with httpx.AsyncClient(transport=located({"detail": "nope"}, 404)) as c:
                r = await v3._api_get(c, "http://x", "/api/scenes/status")
                self.assertIn("_error", r)
                self.assertIn("404", r["_error"])

            def boom(request):
                raise httpx.ConnectError("down")
            async with httpx.AsyncClient(transport=httpx.MockTransport(boom)) as c:
                r = await v3._api_get(c, "http://x", "/api/status")
                self.assertIn("down", r["_error"])
        asyncio.run(run())

    def test_settings_load_save_round_trip(self):
        import asyncio, json
        import nicegui_dashboard as v3
        seen = {}

        def handler(request):
            if request.method == "GET":
                return httpx.Response(200, json={
                    "schema": [{"key": "voice_speed", "group": "Voice", "label": "Voice speed",
                                "type": "float", "min": 0.5, "max": 2.0}],
                    "values": {"voice_speed": 1.0, "voice_speeds": {"Hero": 1.2}}})
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json={
                "saved": seen["body"], "live_applied": True,
                "effective": 2.0, "requested": 99.0, "clamped": True})

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
                got = await v3._load_settings(c, "http://x")
                self.assertEqual(got["values"]["voice_speeds"], {"Hero": 1.2})
                res = await v3._save_setting(c, "http://x", "voice_speed", 99.0)
            return res
        res = asyncio.run(run())
        self.assertEqual(seen["body"], {"key": "voice_speed", "value": 99.0})
        text = v3._settings_status_text("voice_speed", res)
        self.assertIn("Saved. Adjusted to the nearest safe value: 2.0", text)
        plain = v3._settings_status_text(
            "voice_speed", {"effective": 1.5, "live_applied": False, "clamped": False})
        self.assertIn("Saved. New value: 1.5", plain)
        self.assertIn("next episode you start", plain)
        self.assertIn("failed", v3._settings_status_text("voice_speed", {"_error": "400: bad"}))
        self.assertIn("wait a minute", v3._settings_status_text(
            "voice_speed", {"_error": "429: Rate limit exceeded"}))
        # voice_speeds effective is a dict: show sentences, never a dict repr
        vs_text = v3._settings_status_text(
            "voice_speeds", {"effective": {"Hero": 1.2}, "live_applied": True, "clamped": False})
        self.assertIn("Hero 1.2×", vs_text)
        self.assertNotIn("{'", vs_text)
        self.assertNotIn("{'", v3._settings_status_text("voice_speed", "oops"))

    def test_pronunciation_text_is_sentences_not_dict(self):
        import nicegui_dashboard as v3
        text = v3._pronunciation_text({"Talia": "TAH-lee-ah"})
        self.assertIn("Talia → TAH-lee-ah", text)
        self.assertNotIn("{'", text)
        self.assertIn("none set", v3._pronunciation_text({}))
        self.assertIn("none set", v3._pronunciation_text(None))
        saved = v3._settings_status_text(
            "tts_replacements",
            {"effective": {"Talia": "TAH-lee-ah"}, "live_applied": True, "clamped": False})
        self.assertIn("Talia → TAH-lee-ah", saved)
        self.assertNotIn("{'", saved)

    def test_parse_chapter_list_and_queue_helpers(self):
        import nicegui_dashboard as v3
        self.assertEqual(v3._parse_chapter_list("9,10,11"), [9, 10, 11])
        self.assertEqual(v3._parse_chapter_list("9, 9, eleven, 10;11\n12"), [9, 10, 11, 12])
        self.assertEqual(v3._parse_chapter_list(""), [])
        self.assertEqual(v3._parse_chapter_list(None), [])
        self.assertEqual(v3._parse_chapter_list("0,-3"), [])
        self.assertEqual(v3._parse_chapter_list("9-11, 12"), [9, 10, 11, 12])
        self.assertEqual(v3._parse_chapter_list("11-9"), [])
        self.assertEqual(len(v3._parse_chapter_list("1-500")), 200)
        self.assertEqual(v3._queue_text([]), "Render queue: empty")
        self.assertEqual(v3._queue_text([9, 10]), "Render queue: 9, 10")
        self.assertEqual(v3._queue_take([9, 10], [9, 10]), (9, None, [10]))
        self.assertEqual(v3._queue_take([8, 9], [9]), (None, 8, [9]))
        self.assertEqual(v3._queue_take([], [1]), (None, None, []))
        # novel-tagged entries: chapter number is what renders/displays
        self.assertEqual(v3._queue_text([("lom_and_coi", 9), ("lom_and_coi", 10)]),
                         "Render queue: 9, 10")
        self.assertEqual(v3._queue_take([("lom_and_coi", 9), ("lom_and_coi", 10)], [9, 10]),
                         (9, None, [("lom_and_coi", 10)]))

    def test_queue_input_has_no_placeholder_over_label(self):
        # Live-observed: the unfloated outlined label sits inside the field
        # over the placeholder line, garbling both. The label already carries
        # the example, so the input must not also set a placeholder (or a
        # preset value that parses as real queue input). Source-level because
        # the input is created inside the mount_v3 closure.
        from pathlib import Path
        src = Path(__file__).with_name("nicegui_dashboard.py").read_text(encoding="utf-8")
        line = next(l for l in src.splitlines() if "Chapters to render in order" in l)
        self.assertIn('ui.input("Chapters to render in order (e.g. 9,10,11)")', line)
        self.assertNotIn("placeholder", line)
        self.assertNotIn("value=", line)

    def test_chapter_import_payload(self):
        import nicegui_dashboard as v3
        self.assertEqual(v3._chapter_import_payload("abc", "Chapter_9.txt"),
                         {"text": "abc", "filename": "Chapter_9.txt"})
        self.assertEqual(v3._chapter_import_payload("abc"), {"text": "abc"})
        self.assertEqual(v3._chapter_import_payload("abc", ""), {"text": "abc"})
        self.assertEqual(v3._chapter_import_payload(None), {"text": ""})

    def test_start_payload_only_sends_overrides_when_set(self):
        import nicegui_dashboard as v3
        self.assertEqual(v3._overrides_from_controls(0, ""), {})
        self.assertEqual(v3._overrides_from_controls(None, None), {})
        self.assertEqual(v3._overrides_from_controls(1.25, "gothic"),
                         {"voice_speed": 1.25, "animation_style": "gothic"})
        self.assertEqual(v3._start_payload(3, "n", {}), {"chapter": 3, "novel": "n"})
        self.assertEqual(v3._start_payload(3, "n", {"voice_speed": 1.5}),
                         {"chapter": 3, "novel": "n", "overrides": {"voice_speed": 1.5}})

    def test_preset_bundles_and_status_text(self):
        import nicegui_dashboard as v3
        # Preset bundles are single-sourced in pipeline_server (served via
        # GET /api/settings); the dashboard only renders/post them.
        import pipeline_server as ps
        self.assertEqual(ps.SETTINGS_PRESETS, {
            "Fast draft": {"quality": "fast", "encode_crf": 23, "burn_crf": 21, "voice_speed": 1.1},
            "Balanced": {"quality": "fast", "encode_crf": 20, "burn_crf": 18, "voice_speed": 1.0},
            "Best quality": {"quality": "final", "encode_crf": 18, "burn_crf": 16, "voice_speed": 1.0},
        })
        self.assertEqual(
            v3._preset_status_text("Balanced", {"live_applied": True, "clamped": False}),
            "Preset applied: Balanced — settings saved.")
        fail = v3._preset_status_text("Fast draft", {"_error": "400: bad value"})
        self.assertIn("Preset not applied", fail)
        self.assertIn("400: bad value", fail)
        self.assertNotIn("{'", fail, "failure text must never be a dict repr")

    def test_chapter_label_shows_finished_state(self):
        import nicegui_dashboard as v3
        self.assertEqual(v3._chapter_label({"chapter": 3, "done": True, "video": "ch003_x.mp4"}),
                         "Chapter 3 — finished video")
        self.assertEqual(v3._chapter_label({"chapter": 4, "done": False, "video": None}),
                         "Chapter 4")
        self.assertEqual(v3._chapter_label(7), "Chapter 7")

    def test_last_render_novel_picks_newest(self):
        import nicegui_dashboard as v3
        novels = [
            {"id": "a", "last_render_at": 100.0, "last_chapter": 3},
            {"id": "b", "last_render_at": 300.0, "last_chapter": 8},
            {"id": "c", "last_render_at": None, "last_chapter": None},
            {"id": "d", "last_render_at": 200.0, "last_chapter": 1},
        ]
        self.assertEqual(v3._last_render_novel(novels), ("b", 8))
        self.assertEqual(v3._last_render_novel([]), (None, None))
        self.assertEqual(v3._last_render_novel([{"id": "x"}]), (None, None))
        self.assertEqual(v3._last_render_novel(None), (None, None))
        # bool is not a timestamp; a non-int chapter drops to None but the
        # novel still wins; equal mtimes keep the first-listed novel.
        self.assertEqual(v3._last_render_novel(
            [{"id": "z", "last_render_at": True, "last_chapter": 1}]), (None, None))
        self.assertEqual(v3._last_render_novel(
            [{"id": "z", "last_render_at": 5.0, "last_chapter": 8.0}]), ("z", None))
        self.assertEqual(v3._last_render_novel([
            {"id": "a", "last_render_at": 7.0, "last_chapter": 1},
            {"id": "b", "last_render_at": 7.0, "last_chapter": 2}]), ("a", 1))

    def test_refresh_skips_stale_chapter_list_after_auto_novel_switch(self):
        # refresh() fetches chapters for the pre-switch novel (nid captured
        # at its top). On the tick that auto-switches the novel it must not
        # force a chapter from that stale list: when the switch happens
        # inside a user novel pick, the follow-up _on_novel_change is lost
        # to the `reloading` guard and a stale-list chapter (e.g. names[0])
        # would then stick — auto_chapter no longer matches it, so later
        # polls never re-derive the candidate chapter. Regression guard is
        # source-level because refresh() is a mount_v3 closure.
        from pathlib import Path
        src = Path(__file__).with_name("nicegui_dashboard.py").read_text(encoding="utf-8")
        self.assertIn("_switched_novel = True", src)
        self.assertIn('state["auto_chapter"] = None', src)
        self.assertIn("if _switched_novel:", src)

    def test_problem_count_distinct_real_problems_only(self):
        import nicegui_dashboard as v3
        errs = [
            "21:17:04   [WARN] voice speed 1.1 applied once by synthesis; assembly uses natural WAV timing",
            "21:17:06   [WARN] voice speed 1.1 applied once by synthesis; assembly uses natural WAV timing",
            "21:18:31   [WARN] lip-sync disabled: EchoMimic pack not installed",
            "22:48:27   [QA] audio sync: PASS; checked=37, skipped=[], violations=[], errors=[]",
            "22:48:54   [RULES] phase qa: gate OK: av-sync receipt present",
            "22:49:38   Release report: PASS_WITH_WARNINGS",
        ]
        crash = ["Traceback (most recent call last):", "RuntimeError: clip phase cannot fit H3"]
        # done phase: stale crash from a recovered run counts as nothing;
        # repeated identical warnings dedupe; PASS/gate-OK lines never count
        self.assertEqual(v3._problem_count(errs, crash, "done"), 2)
        # crashed phase: the crash itself is one more problem
        self.assertEqual(v3._problem_count(errs, crash, "error"), 3)
        self.assertEqual(v3._problem_count([], [], "idle"), 0)
        self.assertEqual(v3._problem_count(None, None, "idle"), 0)
        self.assertEqual(v3._problem_count(["x ERROR y"], "boom", "clips"), 2)
        # Real [FAIL] / ": FAIL" producer shapes count (bare FAILED missed them)
        self.assertEqual(v3._problem_count(
            ["09:00:00 [FAIL] llm_down, auto-starting..."], [], "starting"), 1)
        self.assertEqual(v3._problem_count(
            ["09:00:01 [QA] audio sync: FAIL; checked=3, errors=[]"], [], "assembly"), 1)
        # PASS as a substring of bypass/passed must not hide a real warning
        self.assertEqual(v3._problem_count(
            ["09:00:02 [WARN] face check bypassed; still touched"], [], "clips"), 1)
        self.assertEqual(v3._problem_count(
            ["09:00:03 [WARN] retry passed the probe but audio still drifts"], [], "clips"), 1)
        self.assertEqual(v3._problem_count(
            ["22:49:38 Release report: PASS_WITH_WARNINGS"], [], "done"), 0)
        # Meta line swept in by the server FAIL filter must not count
        self.assertEqual(v3._problem_count(
            ["22:48:54 [RULES] phase qa: voice assert, sync gate (deletes on fail), VLM issues cap"],
            [], "done"), 0)
        # No-timestamp lines dedupe on the whole line, not the first-word remainder
        self.assertEqual(v3._problem_count(
            ["[WARN] same thing", "[ERROR] same thing"], [], "clips"), 2)
        self.assertEqual(v3._problem_count(
            ["[WARN] same thing", "[WARN] same thing"], [], "clips"), 1)
        # Stale crash counts as nothing in every terminal phase; blank crash never counts
        self.assertEqual(v3._problem_count([], crash, "stopped"), 0)
        self.assertEqual(v3._problem_count([], crash, "idle"), 0)
        self.assertEqual(v3._problem_count([], crash, None), 0)
        self.assertEqual(v3._problem_count([], ["", "  "], "error"), 0)
        self.assertEqual(v3._problem_count([], "  ", "error"), 0)

    def test_log_key_strips_only_leading_timestamp(self):
        import nicegui_dashboard as v3
        self.assertEqual(v3._log_key("21:17:04   [WARN] x"), "[WARN] x")
        self.assertEqual(v3._log_key("21:17:04   [WARN] x"), v3._log_key("22:00:00 [WARN] x"))
        self.assertEqual(v3._log_key("[WARN] x"), "[WARN] x")
        self.assertNotEqual(v3._log_key("[WARN] x"), v3._log_key("[ERROR] x"))
        self.assertFalse(v3._is_problem_line("22:48:27 [QA] audio sync: PASS; errors=[]"))
        self.assertTrue(v3._is_problem_line("21:18:31 [WARN] lip-sync disabled"))

    def test_light_theme_css_present(self):
        import nicegui_dashboard as v3
        css = v3._DASH_CSS
        self.assertIn("body.body--light", css)
        self.assertIn("body.body--light .tx3{color:#71717A}", css)
        self.assertIn(".ok-tx{color:#6EE7B7}", css)
        self.assertIn("body.body--light .ok-tx{color:#047857}", css)
        # light counterparts for dark-only assumptions found in review:
        # settings-nav active highlight, field placeholder
        self.assertIn("body.body--light .bg-white\\/10{background-color:rgba(0,0,0,.07)}", css)
        self.assertIn(".q-field__native::placeholder{color:#8E95A1;opacity:1}", css)
        self.assertIn("body.body--light .q-field__native::placeholder{color:#71717A;opacity:1}", css)
        # pinned dark highlighted-field substring must survive the light additions
        self.assertIn(".q-field--outlined.q-field--highlighted .q-field__control:after{border-color:#A78BFA}", css)

    def test_preset_best_hover_keeps_amber(self):
        # .btn-ghost:hover (class+pseudo-class) outranks .preset-best alone,
        # so without explicit hover rules the amber bg is lost on hover.
        import nicegui_dashboard as v3
        css = v3._DASH_CSS
        self.assertIn(".q-btn.btn-ghost.preset-best:hover{background:rgba(245,158,11,.18)}", css)
        self.assertIn("body.body--light .q-btn.btn-ghost.preset-best:hover{background:rgba(245,158,11,.20)}", css)

    def test_stepper_and_disabled_danger_css(self):
        import nicegui_dashboard as v3
        css = v3._DASH_CSS
        # Quasar horizontal stepper DOM uses __tab/__title classes; the
        # .q-step* spellings shipped first matched nothing live.
        self.assertIn(".q-stepper .q-stepper__title{font-size:12px;color:#A3A8B3}", css)
        self.assertIn(".q-stepper .q-stepper__tab--active .q-stepper__title{color:#F2F4F8}", css)
        self.assertIn("body.body--light .q-stepper .q-stepper__title{color:#52525B}", css)
        self.assertIn("body.body--light .q-stepper .q-stepper__tab--active .q-stepper__title{color:#17181C}", css)
        self.assertNotIn(".q-step__title", css)
        self.assertNotIn(".q-step--active", css)
        # Disabled danger buttons grey by colour, exempt from the .38 dim
        # (effective contrast at .38 was ~1.7-1.9:1, unreadable).
        self.assertIn("@layer quasar{.q-btn.disabled{opacity:.38!important}.q-btn.btn-danger.disabled{opacity:1!important}}", css)

    def test_batch_and_music_helpers_round_trip(self):
        import asyncio, json
        import nicegui_dashboard as v3
        seen = {}

        def handler(request):
            seen["url"] = request.url.path
            if request.url.path == "/api/music/tracks":
                return httpx.Response(200, json={"tracks": ["a.mp3", "b.wav"]})
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json={
                "saved": seen["body"]["values"], "live_applied": True,
                "applied": seen["body"]["values"], "requested": seen["body"]["values"],
                "clamped": False})

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
                res = await v3._save_settings_batch(c, "http://x", {"quality": "final"})
                tracks = await v3._load_music_tracks(c, "http://x")
            return res, tracks
        res, tracks = asyncio.run(run())
        self.assertEqual(seen["body"], {"values": {"quality": "final"}})
        self.assertEqual(res["applied"], {"quality": "final"})
        self.assertEqual(tracks, {"tracks": ["a.mp3", "b.wav"]})

    def test_outlined_accent_border_scoped_to_highlighted(self):
        # Unconditional :after accent puts a 2px accent ring on every field,
        # hiding the muted border and the focused state.
        import nicegui_dashboard as v3
        self.assertIn(".q-field--outlined.q-field--highlighted .q-field__control:after{border-color:#A78BFA}", v3._DASH_CSS)
        self.assertNotIn(".q-field--outlined .q-field__control:after{", v3._DASH_CSS)

    def test_ready_mini_scene_and_platform_helpers(self):
        import nicegui_dashboard as v3
        self.assertIn("Chapter 3", v3._ready_mini_text(True, 3))
        self.assertIn("Ready ✔", v3._ready_mini_text(True, 3))
        self.assertIn("Not ready yet", v3._ready_mini_text(False, 4, "My Novel"))
        self.assertIn('of "My Novel"', v3._ready_mini_text(False, 4, "My Novel"))
        self.assertEqual(v3._scene_num_from(None), 1)
        self.assertEqual(v3._scene_num_from("3"), 3)
        self.assertEqual(v3._scene_num_from("x"), 1)
        self.assertEqual(v3._scene_num_from(0), 1)
        self.assertEqual(v3._scene_num_from(-2), 1)
        self.assertEqual(v3._scene_num_from(float("inf")), 1)
        self.assertEqual(v3._platform_shape("reels"), "tiktok")
        self.assertEqual(v3._platform_shape("vertical"), "tiktok")
        self.assertEqual(v3._platform_shape("landscape"), "youtube")
        self.assertEqual(v3._platform_shape(None), "youtube")
        self.assertEqual(v3._platform_shape("bogus"), "youtube")


if __name__ == "__main__":
    unittest.main()
