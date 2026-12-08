# RULE: Cinematography — direct every shot like a camera, not a caption

Every chapter is shot with an intentional lens, camera move and light. The
director's `scene_plan` owns these decisions; `_apply_director_plan` copies them
onto the scenes, `_cine_phrase()` turns them into prompt language, and the same
phrase reaches BOTH the Qwen still and the H3 clip so a shot and its motion
share one camera.

## Lens (perspective only — never bokeh)
The whole frame is drawn sharp (script rule). Describe perspective/compression,
never "blurry background", "bokeh" or "shallow depth of field".

- close-up → 85mm portrait lens, compressed perspective, tight framing
- extreme close-up → 100mm macro lens, compressed perspective, intimate framing
- medium → 50mm lens, natural perspective
- wide → 35mm wide-angle lens, deep focus
- extreme-wide → 24mm wide-angle lens, deep focus, expansive scale

A scene may override with an explicit `lens` field in the director package.

## Light
From the director's `lighting` field, else the scene's `mood`/`time_of_day`:

- menacing/tense → hard directional key light, deep chiaroscuro shadows, high contrast
- somber/melancholic → soft diffused light, low contrast, muted palette
- hopeful → soft warm key light, gentle rim light
- night → warm gaslamp key light, deep shadows, cool moonlight rim

## Camera movement
Exactly ONE move per shot, from `camera_movement` (single value, never a comma
list): `static|push-in|pull-out|pan-left|pan-right|tracking|handheld`. It reaches
the H3 prompt through `_h3_prompt()`; a still never gets a move, only the lens
and light. No consecutive duplicate compositions (shot_budget rule still holds).

## No two clips may look the same (owner rule 2026-11-23)
The director's `scene_plan` carries `camera_angle`, `camera_movement` and
`effects` for every shot. Their combination is the clip's visual signature;
`_enforce_clip_uniqueness()` re-rolls collisions from fixed pools before any GPU
work, so every clip in an episode has a distinct angle/move/effect combo and no
two neighbouring shots share an angle+move pair. The same `effects` string
reaches the Qwen still prompt and the H3 clip prompt via the lead description.
`camera_move_diversity` still caps any single move at 40% of the episode.

## Camera direction is REQUIRED and must serve the narration (owner 2026-11-25)
Every `scene_plan` item MUST carry `camera_angle`, `camera_movement`, `effects`
and `narration_visuals` (enforced by `SCENE_PLAN_ITEM` schema validation — they
are required keys, not optional). Their values must be chosen to match what the
voice says and how it feels: low/heroic for power, over-shoulder for
confrontation, top-down for isolation, dutch for unease; push-in for
realization, tracking for movement, pull-out for reveals, handheld for panic;
rim light for divinity, fog for mystery, firelight for warmth, cold rim for
dread. Arbitrary or missing values fail validation. This is the must-have
companion to the narration-driven and clip-uniqueness rules above.

## No clip repeats its own opening (owner rule 2026-11-24)
Assembly used `-stream_loop` to stretch a short clip to a longer voice slot,
which replayed the clip from its start — the clip's opening scene reappeared at
the end of itself. `assemble_video_v2` now plays each clip ONCE, slowed in place
via `setpts=PTS*<stretch>` with a 0.5s last-frame `tpad=stop_mode=clone` for
rounding. Consecutive forward motion, no restart seam. A clip longer than its
slot is simply trimmed by `-t`. The video receipt records `stream_loop: 0`.
(The music bed still loops its audio with `-stream_loop -1` — that is audio,
not a visible repeat.)

## Clips act out the narration (owner rule 2026-11-24)
The director's `scene_plan` carries `narration_visuals` — the concrete physical
event the narrator describes. `_apply_director_plan` copies it to the scene, and
`_h3_prompt` prepends `depicting: <narration_visuals>` (or the narration itself)
to the clip description, so for most of the shot the visible action matches the
voice rather than showing a static mood piece. The shot's `image_prompt` still
anchors subject and setting. This applies to future renders; a running dashboard
keeps its imported code until restarted (never restart mid-render).

## Voice reference (owner rule 2026-11-23)
TTS narrator uses `cosy-server/ref_mic.wav` built by `prep_ref.py` from
`voice_user/mic_voice_10s.wav` (9.4s clip, verified Whisper transcript in
`cosy-server/ref.json`, ICL mode `x_vector_only=false`). The mic reference is
regenerated per request; keep its transcript in sync with its audio.
(Dev-machine setup only — none of these files ship; fresh installs use the
narrator preset or a self-installed reference.)

## Why this exists
Before this rule the still prompt carried shot size + mood but no lens or light,
and the H3 prompt carried motion but no camera identity — clips drifted from
their stills and many frames read as the same flat candlelit interior. Lens and
light are now deterministic and versioned with the director package, so all
following videos stay consistent. Do not remove them to "simplify" a prompt.
