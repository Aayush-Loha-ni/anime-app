# Local AI Anime Pipeline Upgrade Specification

## Mission

Upgrade this repository into a dependable **novel-to-original-anime production pipeline**. It must make a distinctive, watchable episodic series from the owner's novel, rather than a sequence of generic AI clips. The finished episodes must be technically fit for YouTube and retain a clear record that all story, visuals, voices, music, sound effects, and assets can be used commercially.

The commercial goal is a monetizable YouTube channel. Do not interpret that as permission to imitate a living studio, artist, actor, celebrity, or existing anime franchise. Create an original visual identity and only use assets with commercial rights.

## Existing System: Preserve What Works

The project currently has a production engine at `hermes-skill/scripts/episode_producer.py`, with:

- Local Qwen LLM for script/scene generation; Qwen-VL for visual review.
- ComfyUI with Qwen-Image-2.1 for stills, MiniMax H3 Ref2VA int8 for motion, and EchoMimic for eligible lip-sync shots.
- XTTS v2 using the owner's supplied voice reference.
- Character sheets, character dossiers, deterministic seeds, shot-diversity checks, cache-aware rebuilds, FFmpeg assembly, A/V sync checks, and VLM QA.
- `rules/` as the authoritative production doctrine. Read all relevant rules before changing code.

Do not remove working QA gates, deterministic seeding, cache isolation, phase gates, or fail-loud behavior. Do not delete any source artwork, models, chapter files, audio, or existing outputs. Use `apply_patch` for code/config/documentation edits. Keep changes focused and backwards-compatible.

## Priority Improvements

Implement these in order. First inspect the code and existing tests, then make the smallest robust change that satisfies each requirement. Add or update tests where they are practical.

### P0 — Make the stories genuinely directed, not mass-produced

The pipeline must add a **director's package** between novel ingestion and image generation. Do not let an LLM jump from a chapter straight to scenes.

For every episode, generate and save a human-editable JSON and Markdown package in `scenes/` containing:

1. A one-sentence episode promise and target audience/emotion.
2. A cold-open hook (0–20 seconds), central dramatic question, midpoint reversal, climax, and ending question/payoff.
3. A beat sheet with source-chapter references. Preserve the novel's facts; summarize rather than inventing major plot changes.
4. A scene plan with purpose, conflict/change, focal character, location/time, narration/dialogue distinction, visual motif, intended shot type, camera movement, and target duration.
5. A shot budget that bans consecutive duplicate compositions and limits any one shot type, camera angle, and location palette.
6. A continuity ledger: character state, wardrobe, injuries, props, relationships, location/time, unresolved promises, and prohibited contradictions.

Generation must be schema-validated, retry malformed results, and fail safely with a clear message. Since the current LLM is known to sometimes collapse scene output into one object, retain a curated/manual-scene workflow as first-class. Never overwrite a manually edited director's package unless an explicit force flag is passed.

### P0 — Character and world consistency

Treat the character bible as a versioned production asset, not a loose prompt.

- Add a `style_bible` / `series_bible` document or JSON with the original art direction: line weight, palette, lighting, lens language, aspect ratio, recurring motifs, prohibited visual traits, and negative prompts.
- Version each character profile with a stable `character_id`, canonical description, outfit variants, age category, voice notes, safety restrictions, reference image paths, LoRA details if used, and approval status.
- Every generated still must write a sidecar manifest: episode/scene/shot IDs, prompt, negative prompt, seed, checkpoint, LoRAs and weights, reference image hashes, generation settings, and timestamp.
- Require a character-continuity check before a still is accepted. Detect wrong hair/eye/outfit colors, missing signature props, wrong age category, duplicate characters, malformed anatomy, unreadable hands where hands are story-critical, and style drift. If automated vision confidence is low, label the shot `needs_human_review`; do not silently call it a pass.
- For prominent characters, use the approved full-body sheet or an approved LoRA/reference conditioning path. Do not claim that a reference-only workflow guarantees identity.

### P0 — Rights, provenance, and safety gate

Create `rights_manifest.json` and update it as an episode is produced. It must list every non-trivial input and its source, license/permission, commercial-use status, and local file/hash where applicable:

- Novel ownership/adaptation rights.
- Image/video model and LoRA licenses.
- Character references and external visual assets.
- Voice consent for every cloned voice; never use a third party's voice without their explicit documented permission.
- Music and SFX licenses, including generated-audio service terms when applicable.
- Fonts, stock material, and thumbnails.

Add a preflight gate that blocks final assembly or marks the deliverable `NOT_RELEASE_READY` when any required item is unknown, non-commercial, or disallowed. Do not present this as legal advice; surface the exact item requiring owner confirmation.

Also prevent prompts and titles that request imitation of a named artist/studio/franchise or use a real person's likeness/voice without a documented consent record.

### P1 — Upgrade the audio experience

Narration without intentional sound design feels like a slideshow. Add an audio plan per scene:

- voice priority, intended silence, ambience, music cue, SFX cue, and emotional intensity;
- an asset ID tied to the rights manifest;
- no default music selection from unverified folders or ripped media.

Make licensed-safe music an explicit dependency: owner-created tracks, commercially licensed tracks, or verified commercially usable generated music. Start with a small, reusable original cue library (tension, mystery, grief, resolve, action, transition) and vary arrangement, tempo, instrumentation, and cue timing by episode.

Keep narration intelligible. Target integrated loudness around -14 LUFS, use side-chain ducking, prevent clipping, and add audio QC for silence, harsh peaks, incorrect cue overlap, and music covering speech. Keep the existing A/V synchronization checks.

Use dialogue/lip-sync only where it adds value. Prefer narration, reaction shots, inserts, and environmental storytelling over forcing every scene into talking heads.

### P1 — Improve editing, pacing, and accessibility

- Derive each shot duration from the actual voice/audio timing plus deliberate breathing room; do not rely mainly on a fixed 5-second scene duration.
- Add a scene-rhythm pass: tense/action scenes can cut faster; emotional reveals hold longer; no abrupt cut under a word unless intentional.
- Add an edit decision list (EDL) that records scene, shot, in/out times, transition, sound cue, and captions.
- Generate accurate subtitle files (`.srt` and `.vtt`) from the final approved script/audio, with speaker labels for dialogue. Keep clean optional captions rather than permanently burning large text over artwork by default.
- Render a 1080p 16:9 master at 24 fps, a clean upload version, and a review version with timecode/watermark. Add optional 9:16 teaser/Shorts extraction only from approved scenes; it must tell a self-contained micro-story and not just crop the master.
- Add thumbnail planning: 3 original concepts per episode with one focal face/object, strong contrast, short readable original text (if any), and no deceptive claims.

### P1 — Make QA measurable and reviewable

Create a release report per episode that groups results into: `BLOCKER`, `REVIEW`, `WARNING`, and `PASS`.

Blockers include: missing/invalid rights entries; no narration audio; silence over a spoken line; missing scene/clip; corrupt render; content-policy violation; unapproved character identity; copyright-risky audio; wrong output dimensions/frame rate; and unhandled script/schema error.

Review items include: low vision confidence; motion warping; face drift; lip-sync mismatch; unmotivated camera move; subtitle timing/reading speed issue; noticeable repeated composition; low contrast; unclear story beat; or AI artifacts in a focal frame.

The review artifact should include representative contact sheets or timestamps so the owner can approve/reject efficiently. Do not let an LLM's self-rating be the sole approval mechanism.

### P2 — YouTube release package and channel learning loop

For each approved episode, produce a local `release_package/` containing:

- the final upload video and SHA-256 hash;
- subtitle files;
- title options, description, chapters, pinned-comment draft, and tag/keyword ideas based only on the actual episode;
- disclosure checklist (synthetic/altered content, licensed music, voice consent, age suitability, sponsorship if relevant);
- thumbnail concepts/source files;
- release report and rights manifest;
- a public-facing credit note that accurately describes the project as an original AI-assisted animated adaptation.

Do not automatically upload, post, or make monetization claims. The owner retains final creative, legal, and YouTube Studio decisions.

Maintain a simple `analytics_learning_log.json` that can store owner-entered performance data: impressions, click-through rate, average view duration, retention at 30 seconds, completion rate, subscribers gained, comments themes, and manual lesson. Use it only to propose future experiments—not to overwrite the novel or chase trends blindly.

## Recommended Configuration Corrections

Review and reconcile the active configuration with the documented production memory. In particular:

- `config.json` currently specifies `voice_speed: 1.2`, while project memory records 1.0 as the clarity-preserving choice. Make the default 1.0 unless an explicit per-character approved override exists.
- Captions are currently disabled. Add clean sidecar subtitle generation while preserving a configuration switch for on-screen captions.
- The current music directory is not proof of commercial clearance. Treat it as untrusted until each asset exists in `rights_manifest.json`.
- Preserve 1920×1080, 24 fps, and the current motion fallbacks unless test evidence supports a change.

## Implementation Plan

1. Read `memory.md`, the relevant `rules/*.md`, `config.json`, `episode_producer.py`, and existing tests. Report the exact integration points before editing.
2. Define stable schemas and fixtures for director package, character/style bible, rights manifest, audio plan, shot manifest, release report, and release package.
3. Add a non-destructive migration/init command that creates missing files without changing existing curated scene JSON.
4. Implement P0 preflight gates and manifests first. Write tests proving a missing commercial-rights entry and an invalid director package block a release.
5. Implement P1 audio/edit/subtitle/QA improvements with sample fixture scenes; preserve cache behavior and fail-loud checks.
6. Implement P2 packaging and analytics log.
7. Run the existing focused tests plus new tests. Do not launch long GPU renders without the owner's request. If a short smoke test is safe, use a tiny fixture and report all changed paths.
8. End with a concise migration guide: commands, new editable files, defaults, how to approve a release, and any manual choices still required.

## Definition of Done

The work is done only when:

- a curated novel chapter can produce or consume a validated director package without overwriting human edits;
- every accepted visual and audio asset has traceable metadata and commercial-use status;
- final-release preflight fails on missing rights, malformed plans, invalid source/media, or blocking QA issues;
- character/style continuity has a clear approval path and visible review artifacts;
- audio, timing, subtitles, and EDL are built from approved final material;
- an approved episode yields a complete local YouTube release package;
- all changes are documented, tested where feasible, and do not weaken current health, cache, synchronization, or fail-loud protections.

## Operating Principles

1. Original story and meaningful creative direction are the product; automation supports them.
2. One strong, varied episode is worth more than many mechanically similar uploads.
3. Human approval is required for story adaptation, character identity, rights, and release readiness.
4. Keep the owner in control of external publishing and any paid service.
5. Be transparent about uncertainty. Never label an asset commercial-safe without evidence.
