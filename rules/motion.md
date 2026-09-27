# RULE: Motion — MiniMax H3 Ref2VA int8 Only

## Engines (verified weights on disk 2026-09-25, live render pending)

- **MiniMax H3 Ref2VA pruned-int8** (Tomw852 recipe: `UNETLoader`
  int8 DiT + Qwen3-VL 32B NVFP4 text encoder on CPU + video VAE;
  LoRA chain PDD Acc-8Step 1.0 + skin 0.85 + camera 0.80). Two tiers:
  **fast** = 960×544, 8 steps, CFG 1.0, 124 frames (~5s);
  **final** = 1280×720, 8 steps, CFG 1.0, 243 frames (~10s).
  Frame counts must satisfy `(F-5)%17==0`. Single pass, no chaining;
  final-tier OOM falls back to fast. PDD is guidance-free, so the
  KSampler feeds conditioning to both positive and negative sockets.
- int8 is what makes H3 fit 16GB. LTX (all variants) and Wan (all
  variants) are REMOVED from the pipeline (2026-09-25); old
  `chNNN_ltxNN.mp4` / `chNNN_wanNN.mp4` caches are ignored, never deleted.

## Gate (current map, ch1-calibrated)

- **H3:** wide / extreme-wide / establishing + motion close-ups per
  `is_motion_scene` (ch1: s2, 5, 6, 8, 9, 15, 17, 19, 21, 22, 25).
  `type: action` is EXCLUDED from gating (model labels all scenes
  action); substring keywords alone matched 25/25 → 6h phase.
- **Cinematic** (parallax → zoompan fallback): everything else.
- `video_engine` is `h3`-only (API + schema reject anything else).
- P2: per-scene `h3_steps` override for quality A/B;
  `motion_prompt_extend: true` tries text-LLM 4-part expansion, falls
  back verbatim when the LLM server is down.

## Motion prompt doctrine

- Locked faces get SUBTLE motion (breathing, blinks, head shifts, same
  face, no morph) — never frozen, never free. Open wides get full motion.
- Physics block on all builders: weight, momentum, follow-through,
  cloth/hair response, planted feet, no sliding.
- Negatives always include: warping, morphing, melting, extra limbs,
  sliding feet, jitter, flicker, popping.
- Cache: `images/chNNN_h3NN.mp4`, engine-matching file preferred on
  resume. Legacy `chNNN_wanNN.mp4` / `chNNN_ltxNN.mp4` files are ignored, never deleted.

## Cadence law (BINDING, post-9-17 — the wavy-video postmortem)

- **One delivery cadence: 24fps.** Echo generates at 24fps (`echo_fps`).
  `fps=` frame-drops (25→24) and frame-dups (12→24) both read as wave —
  never mix cadences and fix it in norm.
- **Computed loops, never fixed.** Norm uses `loops=ceil(slot/clip)-1`
  (0 = no loop flag when the clip covers the slot). Fixed `-stream_loop 3`
  restarted 0.76s talking heads 3× per scene (lip seams) and decoded long
  clips 4× for nothing. Per-scene clip/slot/loops land in the receipt.
- **Cache provenance is checked.** A cached motion file under 20fps is a
  stale raw (pre-H3 era, e.g. 12fps LTX): delete once, regenerate
  through the H3 path. Never serve judder to protect GPU time.

## Grading (blocks bad clips before they cost assembly)

- `grade_clip`: face-count drift (hallucinated/vanished) + hist corr < 0.45
  (subject jump) + sharpness collapse → retry with new seed (attempt×977),
  then fallback. Grades pre-cache since 2026-09-16; assembly QA is the
  second net, not the first.
- Prefer native-720p thinking; the 1080p ffmpeg scale is a delivery preset
  for concat, not a quality correction.
- YuNet scores 0 on anime — face COUNTS come from the grader's own logic,
  never from a detector gate.
