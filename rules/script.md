# RULE: Script — Novel Chapter → Viral Scenes

Source of truth for `break_into_scenes` (llama-server `Qwen3-14B-abliterated`,
temperature 0.2, seed `llm_seed + chapter`, OAI chat completions + `/no_think`).

## LLM Directives (injected into every script prompt)

- Scene 1 opens with a SHOCKING hook (curiosity, danger, mystery). Never slow.
- Each scene: 1 narration (under 20 words, SIMPLE everyday language) OR 1 dialogue.
- Bedtime-storyteller energy, viral-optimized: hook in first 5 seconds,
  short plain sentences, one idea per scene, talk TO the viewer sometimes,
  concrete picturable things, re-hook every scene.
- ≥20% establishing WORLD shots (white-sky city, canals, fog, exteriors),
  SPREAD through first/middle/final quarter — never clustered.
- Vary shots: close-up, wide establishing, object detail, reaction.
- Power words: secret, forbidden, dead, betrayed, hidden, final, escaped, caught.
- Return ONLY a valid JSON array, EXACTLY the requested count, top-level `[...]`.
- Schema per scene: scene_number, type, characters, narration, dialogue,
  image_prompt, animation_hint, shot_size, angle, camera_move, mood,
  stages[], text_overlay (3–6 VIRAL CAPS WORDS), hook_type.

## Beat structure (retention engineering, 2026-09-16 audit)

- Scene 1 MUST name one visible verb readable at phone scale (no mood-only
  openers — "you have been here before" over a static close-up is banned).
- Beat map: minor turn ~every 10s, major turn ~45% and in the last 15%;
  final scene ends on a face or an unanswered question, never a flat wide.
- One action + ≤1 camera move per shot; dialogue ≤8 words/scene.
- Purpose per shot (HOOK early, TURN mid, LAND late) lives in hook_type +
  text_overlay — read them when boarding, don't re-derive.

## Uncensored Adaptation Policy (mandatory)

- The novel's darkness is LOAD-BEARING. Fire, corpses, marked flesh,
  dread, moral rot — all of it stays. Never soften, summarize away, or
  moralize grim content into lessons.
- Narration may thrill and chill; it must never preach, warn the viewer,
  or append comforting conclusions the chapter didn't earn.
- If a scene disturbs, good — that means it was adapted, not sanitized.
- banter, warmth, and hope stay ONLY where the chapter put them.

## Verified Guards (all in code — do not weaken)

1. **Count guard:** fewer than max(3, target/2) scenes → retry with new
   seed (2026-09-11: Qwen3 collapses from-zero gens to a single `{...}`).
2. **Degenerate guard:** <50% unique lines → reject.
3. **Tail guard:** last 5 identical → reject (ch001 s21–25 passed the
   global ratio and shipped a repeated ending once).
4. **Timeout 300s, 3 attempts**, temperature +0.1 and seed +1000 per retry.
5. **From-zero generation is UNRELIABLE** on current Qwen3 — curated
   `scenes/*.json` is the source of truth. "New video" = new seed take.
6. **Shot-diversity post-pass** (`_enforce_shot_diversity`): the LLM
   ignores "vary shots" (ch001: 25× static/eye-level/somber), so repeats
   rotate through pools deterministically — no re-prompt. BINDING: runs
   on cached `scenes/*.json` loads too, never fresh-gens only (the static
   ch001 file shipped for weeks because the cache path skipped it). The
   script gate measures top-move share (≤40%) and aborts otherwise.
   Shot-size strings are normalized (`_shot_norm`: "close up"→"close-up")
   because every downstream gate compares them.
7. **Framing follows shot size** (enforced in stills, stated here because
   the script chooses it): close-up = face-fills-frame; medium = chest-up
   face large (never torso-only); wide = full-body head-to-toe. A blanket
   full-body rule in a landscape frame draws torso-only close-ups.
8. **P2 shot-plan pass** (`shot_plan_pass`, no LLM): purpose HOOK/TURN/
   LAND per shot, ≤1 camera move, pose seeded from animation_hint.
   `canon_chNNN.json` snapshot per chapter; `llm_narrative_check`
   optional text spot-check every 8 scenes (`vlm_narrative: true`,
   best-effort, never blocks).
