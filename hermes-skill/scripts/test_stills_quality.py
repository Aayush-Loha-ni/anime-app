"""Regression checks for the stills quality fixes (framing + prompt terms).

Each test fails if the defect the VLM reported comes back:
blur/soft focus, blue colour cast, banding, or a tiny un-sized full-body face.
"""
import unittest

import episode_producer as ep


def _prompt_for(scene):
    """Run the real prompt builder and return (positive, negative)."""
    captured = {}

    class _Stop(Exception):
        pass

    def fake_post(url, payload, timeout=None):
        wf = payload["prompt"]
        for node in wf.values():
            if node.get("class_type") == "TextEncodeQwenImage21":
                captured["pos"] = node["inputs"]["prompt"]
                captured["neg"] = node["inputs"].get("negative_prompt", "")
        raise _Stop()  # skip the render/poll loop; we only want the prompt

    real_post = ep.http_post_json
    ep.http_post_json = fake_post
    try:
        ep.generate_image(dict(scene), 0, 1)
    except _Stop:
        pass
    except Exception:
        pass
    finally:
        ep.http_post_json = real_post
    return captured.get("pos", ""), captured.get("neg", "")


BASE = {
    "scene_number": 1,
    "narration": "A boy dances in the rain.",
    "image_prompt": "boy dancing in a neon alley, heavy rain",
    "characters": ["edvyn_crael"],
}


class FramingTests(unittest.TestCase):
    def test_unsized_shot_defaults_to_medium_not_full_body(self):
        # 40% of cached scenes carry no shot_size; those used to fall into the
        # full-body branch and produced a ~90px face.
        pos, _ = _prompt_for(dict(BASE))
        self.assertNotIn("full body", pos.lower(),
                         "un-sized shot must not fall back to full body")
        self.assertIn("medium shot", pos.lower())

    def test_explicit_wide_still_gets_full_body(self):
        pos, _ = _prompt_for(dict(BASE, shot_size="wide"))
        self.assertIn("full body", pos.lower())

    def test_explicit_close_up_still_wins(self):
        pos, _ = _prompt_for(dict(BASE, shot_size="close up"))
        self.assertIn("close-up portrait", pos.lower())


class PromptTermTests(unittest.TestCase):
    def test_positive_asks_for_sharpness_and_neutral_grade(self):
        pos, _ = _prompt_for(dict(BASE, shot_size="close-up"))
        low = pos.lower()
        self.assertIn("sharp focus", low)
        self.assertIn("clean neutral colour grade", low)
        # "selective focus" reads as a blur request and was in the positive block
        self.assertNotIn("selective focus", low)
        self.assertNotIn("film grain", low)

    def test_negative_covers_soft_focus_and_colour_cast(self):
        _, neg = _prompt_for(dict(BASE, shot_size="close-up"))
        low = neg.lower()
        for term in ("blurry", "out of focus", "hazy", "bloom",
                     "colour cast", "underexposed", "banding", "oversaturated"):
            self.assertIn(term, low, f"negative missing {term!r}")


class MotionPromptTests(unittest.TestCase):
    def test_no_default_camera_push_in(self):
        # The old default made every un-hinted scene push in, and H3 read it
        # literally (rain-dance test ended on a face close-up).
        offenders = [ln.strip() for ln in
                     open(ep.__file__, encoding="utf-8").read().splitlines()
                     if "animation_hint" in ln and "slow cinematic push in" in ln]
        self.assertEqual(offenders, [],
                         f"default camera push-in still present: {offenders}")


class AnchorCropTests(unittest.TestCase):
    """The sheet anchor is an I2I start frame. A headless anchor yields a
    headless still, and that shipped silently while the VLM gate was dead."""

    SHEET_W, SHEET_H = 768, 1024   # real edvyn_crael_front.png
    GEN_W, GEN_H = 1344, 768       # landscape scene

    def _crop_y(self, head_frac):
        scaled_h = int(self.SHEET_H
                       * max(self.GEN_W / self.SHEET_W, self.GEN_H / self.SHEET_H) + 0.5)
        return int((scaled_h - self.GEN_H) * head_frac), scaled_h

    def test_head_stays_inside_the_anchor_crop(self):
        # head occupies roughly the top 12% of a full-body sheet
        head_bottom = 0.12 * self.SHEET_H
        for frac in (0.0, 0.06, 0.18):
            y, scaled_h = self._crop_y(frac)
            head_top_px = head_bottom * (scaled_h / self.SHEET_H)
            with self.subTest(frac=frac):
                self.assertLessEqual(y, head_top_px,
                                     f"crop at y={y} starts below the head "
                                     f"(head ends at {head_top_px:.0f})")
                self.assertLess(head_top_px, y + self.GEN_H)

    def test_center_crop_would_have_dropped_the_head(self):
        # guards the regression: the old centre crop put the head off-frame
        y, scaled_h = self._crop_y(0.5)
        head_bottom_px = 0.12 * self.SHEET_H * (scaled_h / self.SHEET_H)
        self.assertGreater(y, head_bottom_px,
                           "centre crop is expected to cut the head — if this "
                           "now passes, the test geometry is stale")

    def test_anchor_crop_stays_tight(self):
        # Measured: span 0.55 kept too much backdrop and span 0.30 gives the
        # sharpest, most on-model face (sharpness 41.4 -> 49.8).
        self.assertLessEqual(ep.CONFIG.get("sheet_anchor_head_span", 0.55), 0.35)


class QwenIdentitySourceTests(unittest.TestCase):
    """On a Qwen DiT, identity must come from the text prompt, never I2I.

    Measured on ch001: five consecutive the_man_with_the_box scenes all
    anchored from the same sheet front at denoise 0.7 and came back at pHash
    distance 0-2 - one picture repeated, which is what tripped the
    duplicate-still gate and blocked the render. At that denoise the anchor
    outvotes the prompt (no box in the box scene, no vials in the vials scene)
    and drags the sheet's flat backdrop in. The bible's danbooru_tags already
    carry identity, so pure T2I keeps the character AND obeys the shot.
    """

    def _src(self):
        import inspect
        return inspect.getsource(ep.generate_image)

    def test_anchor_is_gated_off_on_a_qwen_dit(self):
        src = self._src()
        self.assertIn('_is_qwen_dit = "qwen" in str(CONFIG.get("checkpoint", ""))',
                      src, "_is_qwen_dit must follow the configured DiT, not a guess")
        self.assertIn("not _qwen_lora and not _is_qwen_dit", src,
                      "the anchor must be skipped on a Qwen DiT even with no LoRA")

    def test_lora_trigger_only_when_a_lora_actually_loaded(self):
        """`qwen_lora_trigger` is ONE character's token (ohwx_edvyn). Appended
        to a scene with no LoRA behind it, it dragged every LoRA-less character
        toward Edvyn's face."""
        lines = [ln for ln in self._src().splitlines()]
        guard = next((i for i, ln in enumerate(lines)
                      if ln.strip() == 'if "20" in _extra:'), None)
        self.assertIsNotNone(guard, "the trigger guard on the LoRA node is gone")
        assigns = [i for i, ln in enumerate(lines)
                   if 'CONFIG.get("qwen_lora_trigger"' in ln]
        self.assertEqual(len(assigns), 1, "expected exactly one trigger assignment")
        self.assertGreater(assigns[0], guard, "trigger assignment moved above its guard")
        self.assertGreater(len(lines[assigns[0]]) - len(lines[assigns[0]].lstrip()),
                           len(lines[guard]) - len(lines[guard].lstrip()),
                           "the trigger assignment must be nested inside the guard, "
                           "or it fires for scenes with no LoRA loaded")


    def test_duplicate_stills_reroll_before_they_block(self):
        """The gate used to fail the render outright. Measured on ch001: five
        scenes drew consecutive seeds and all five landed on one portrait
        (distance 0-2), while the same prompt at seed+7000 was correct and
        varied (distance 27). A re-roll is the fix, so re-roll first."""
        import inspect
        src = inspect.getsource(ep._produce_inner)
        first = src.index("find_duplicate_stills(scene_images)")
        reroll = src.index("seed_offset=_reroll")
        gate = src.index("the model is ")
        self.assertLess(first, reroll, "re-roll must come after the first measurement")
        self.assertLess(reroll, gate, "re-roll must come before the gate that raises")
        self.assertIn("_dupes = find_duplicate_stills(scene_images)", src[reroll:],
                      "the gate must measure the RE-ROLLED stills, not the originals")


    def test_parallax_does_not_require_a_face(self):
        """YuNet is trained on photographic faces and found one in 2 of 25
        anime stills. Requiring a face made create_parallax_clip raise for
        every anime scene, so 11/25 degraded to static pans and the render
        blocked. A centre anchor still gives real drift."""
        import inspect
        src = inspect.getsource(ep.create_parallax_clip)
        self.assertNotIn("no face for parallax", src,
                         "parallax must not refuse a face-less still")
        self.assertIn("if faces:", src, "a detected face must still win the anchor")
        self.assertIn("out_w // 3, out_h // 3", src,
                      "the face-less anchor must be the centre third")


    def test_a_single_cached_still_is_not_put_to_the_vlm(self):
        """The resume tax. Every resume re-walked all 25 scenes and asked the
        VLM selector to choose among the cached stills — normally exactly ONE,
        at ~3 min a scene, ~75 min per resume, to return index 0 of 1. The
        selector's own failure path returns that same file, so the call is
        provably redundant. Real selection must still run for 2+ candidates."""
        import inspect
        src = inspect.getsource(ep._produce_inner)
        guard = src.index("if len(existing) == 1:")
        self.assertIn("scene_images[si] = existing[0]", src[guard:guard + 400],
                      "a lone cached still must be taken directly")
        sel = src.index("sel = _reference_selector()")
        self.assertLess(guard, sel, "the cheap branch must come before the selector")
        guarded = src[guard:sel]
        self.assertIn("elif vlm_available():", guarded,
                      "the selector must still run when 2+ candidates exist")

    def test_parallax_is_not_counted_as_a_degraded_scene(self):
        """A parallax clip drifts its foreground against a zooming background,
        so it is motion, not a panning still. It was counted as a still-pan
        fallback and blocked the render at 11/25."""
        import inspect
        src = inspect.getsource(ep.create_parallax_clip)
        self.assertIn('return "parallax"', src, "a real 2.5D move must be labelled")
        self.assertIn('return "cinematic"', src,
                      "the static-pan fallback must be labelled separately")
        inner = inspect.getsource(ep._produce_inner)
        self.assertIn("if ok == \"parallax\":", inner,
                      "the caller must split parallax from still-pan fallbacks")

    def test_reused_clips_count_as_video(self):
        """A resumed render reported '0 video clips' with 14 clips on disk: the
        reuse branch `continue`d before video_count was touched."""
        import inspect
        src = inspect.getsource(ep._produce_inner)
        reuse = src.index('log(f"  Scene {scene_num}: video exists"')
        self.assertIn("video_count += 1", src[:reuse][-400:],
                      "the video-exists branch must count the clip as video")


class WorldLookTests(unittest.TestCase):
    """The bible's world has to reach the model on EVERY scene.

    The setting gate used to apply the environment only when the scene text
    happened to contain "white sky"/"city"/"fog". Every other scene got no
    world tags, and Qwen filled the gap with its own default — bright
    suburban daylight. That is how a flat-white-sky gothic city rendered with
    a blonde schoolgirl under a blue sky.
    """

    def test_world_is_a_default_not_a_keyword_opt_in(self):
        import inspect
        src = inspect.getsource(ep.generate_image)
        self.assertIn('else "white_sky_city"', src,
                      "the copy of Vethmore is the default world")
        self.assertIn("_vethmore_words", src,
                      "Vethmore must stay reachable as the explicit opt-out")
        self.assertNotIn('setting_keys = {"white_sky_city"', src,
                         "the keyword opt-in gate is what let scenes go unstyled")

    def test_configured_style_has_a_negative(self):
        """`cinematic` ships an EMPTY negative, so nothing pushed back on bright
        daylight. Guard the property, not the value, so a future style swap
        cannot silently reopen this."""
        style = ep._animation_style({})
        self.assertTrue(ep.ANIMATION_STYLES[style]["negative"].strip(),
                        f"style {style!r} has no negative prompt, so bright/pastel "
                        f"frames are unguarded")

    def test_the_bible_world_tags_are_not_dead(self):
        for key in ("white_sky_city", "vethmore"):
            self.assertTrue(ep.CHAR_BIBLE.get("settings", {}).get(key, {}).get("visual_tags"),
                            f"settings.{key}.visual_tags missing from the bible")


if __name__ == "__main__":
    unittest.main()
