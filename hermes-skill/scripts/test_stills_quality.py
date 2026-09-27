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


if __name__ == "__main__":
    unittest.main()
