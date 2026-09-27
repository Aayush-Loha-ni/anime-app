# Local AI Anime Pipeline — Implementation Brief

## Mission

Turn this existing Windows-local AI animation project into a reliable, rights-aware, human-directed pipeline that adapts original English novel chapters into 60–120 second anime-style YouTube episodes.

The immediate deliverable is a **release-quality Chapter 1 pilot**. The owner owns the novel/adaptation rights and the narration voice, wants narration only (no character dialogue/lip-sync for now), requires a fully local workflow, and has a $0 operating budget. Do not add paid APIs, cloud inference, subscriptions, automatic uploads, or automatic publishing.

This is not a request to replace the existing project. Preserve working production behavior and improve it incrementally.

## Hard constraints

- Hardware: RTX 5080 Laptop, 16 GB VRAM, Blackwell `sm_120`. CUDA/PyTorch must support Blackwell; do **not** install or recommend `cu124` builds that lack required kernels. The project records `cu128` as the required build family.
- GPU scheduling: exactly one heavyweight GPU service at a time: LLM/VLM, ComfyUI, or TTS. Preserve explicit unload/free-VRAM behavior.
- Output: 1920×1080, 24fps, stereo audio. Episode target: 60–120 seconds (Chapter 1 pilot target: 90 seconds).
- Existing production code: `hermes-skill/scripts/episode_producer.py`.
- Existing configuration: `hermes-skill/scripts/config.json`.
- Existing rules: `rules/`.
- Existing source: `chapters/sinners_world_chapter1.txt`.
- Existing character assets: `characters/`, including `characters/characters.json`, references, sheets, and the Edvyn LoRA.
- Existing assets must never be deleted or regenerated wholesale without an explicit owner action.
- Preserve deterministic seeds, cache/resume behavior, health checks, A/V synchronization checks, true-peak checks, and fail-loud behavior.
- Do not run a long GPU render without an explicit owner request. Use no-GPU tests and a short fixture/smoke test first.
- No automatic YouTube upload. The owner retains all publishing and YouTube Studio decisions.

## Current project reality to preserve or correct

The project already has a substantial local stack:

- Qwen script/VLM process on port 8080.
- ComfyUI on port 8188, using Qwen-Image-2.1 for stills and MiniMax H3 Ref2VA int8 for motion.
- Actual narrator implementation is XTTS v2 at port 5003, served by `cosy-server/server.py`. The endpoint name `/cosy` is legacy; do not treat it as evidence that CosyVoice is active.
- ffmpeg assembles video and audio.
- Existing render rules, cache behavior, character sheets, clip grading, and assembly receipts already exist.

The current documentation is inconsistent. Reconcile it to the verified active system:

- `memory.md` says XTTS is active, but portions of `rules/voice.md` and `rules/00_overview.md` refer to Kokoro.
- `music/ATTRIBUTION.txt` says Fesliyan tracks are commercially usable with credit, while other project notes say the directory must be treated as untrusted until verified. Do not make automatic music/credit claims until exact license evidence is retained.
- Current scene/storyboard data for Chapter 1 is mechanically repetitive (many static eye-level close-ups). It is not acceptable as the release-quality creative plan.

## Definition of done

The implementation is complete only when all of the following are true:

1. A Chapter 1 render starts only after a validated and owner-approved director package exists.
2. Director decisions actually control scene JSON, shot plans, prompts, timing, and the edit decision list; they are not merely saved as an unused side file.
3. Every used non-trivial visual/audio input has a traceable rights/provenance record. Unknown commercial status blocks the upload-ready package.
4. Each still and clip has immutable production metadata including prompt, negative prompt, seed, model/LoRA/version/reference hashes, output hash, scene/shot ID, and QA outcome.
5. Prominent characters have approved, versioned identity records. Low-confidence continuity checks yield review items, not silent passes.
6. Audio plans drive actual asset selection, timing, ducking, and EDL entries. No unverified music or SFX is silently used.
7. Captions are timed to final narration audio, obey reading-speed/line-length constraints, and produce `.srt` and `.vtt` files.
8. An owner-approved episode yields a self-contained upload package containing a copied final MP4, captions, hashes, rights manifest, release report, thumbnail source files, and truthful metadata.
9. A failed preflight or QA produces, at most, a clearly marked review package. It must never be described as release-ready.
10. Focused tests and a no-GPU smoke test pass. A 30-second Chapter 1 proof succeeds before any full Chapter 1 render is attempted.

## Mandatory implementation order

Implement in this exact order. Finish, test, and document each phase before moving to the next phase.

### Phase 0 — Inspect, baseline, and recover

1. Read before changing anything:

   - `memory.md`
   - `LOCAL_AI_ANIME_PIPELINE_UPGRADE.md`
   - `rules/*.md`
   - `hermes-skill/scripts/config.json`
   - `hermes-skill/scripts/episode_producer.py`
   - `hermes-skill/scripts/pipeline_server.py`
   - `issues.json`, `verification_report.txt`, `render_crash.log`
   - Existing tests and pipeline modules, including director package, rights, audio plan, release package, subtitle, and QA modules.

2. Produce a read-only baseline report before edits. It must identify:

   - Unresolved critical items in `issues.json` and why current preflight blocks rendering.
    - Which configured ComfyUI models/custom nodes are missing (H3, EchoMimic) and whether each is truly available from ComfyUI node metadata.
   - The true TTS implementation, configuration, and license evidence.
   - The broken Python runtime/virtual environment and a supported repair path.
   - GPU driver, CUDA/PyTorch compatibility, system RAM, free disk space, thermal reading availability, and power state. This probe must be read-only and human-readable.

3. Implement a `health` or `preflight --diagnose` command/UI route that checks all of the above without starting a render.

4. Make the error ledger actionable:

   - Do not silently ignore unresolved critical errors.
   - Provide a documented human triage/resolve action with timestamp, reason, and evidence.
   - Fix and retest the true-peak condition before clearing that issue; do not merely mark it resolved.
   - Ensure stale historical service entries do not permanently block new work after verified recovery, while genuine current failures still block.

5. Repair the supported Python/runtime bootstrap. Do not depend on a virtual environment whose base interpreter is missing. Add a reproducible setup/verification command and pin compatible versions where necessary.

Acceptance tests:

- Health report accurately reports unavailable services/models and current free storage/RAM when Windows permits access.
- A missing service/model fails preflight with a useful remediation message.
- A current unresolved critical blocks a render; a documented, verified resolution permits preflight to continue.
- Existing focused tests plus a new no-GPU fixture test execute from the supported runtime.

### Phase 1 — Rights, consent, and prompt-safety gate

Create a versioned root-level `rights_manifest.json` and schema. Default every entry to `unknown`; never infer commercial permission from a model name or installed file.

Required categories:

- `source_story`: novel ownership/adaptation confirmation.
- `voice`: narrator consent, reference file hash, owner confirmation, and TTS model/version/license evidence.
- `image_models`, `video_models`, `llm_models`, `vlm_models`, `loras`, `custom_nodes`, `upscalers`, `interpolators`.
- `music`, `sfx`, `fonts`, `stock_assets`, and character-reference inputs.
- Each record must include stable ID, used/unused state, exact version, local path, SHA-256 when locally present, source URL, license URL or locally stored license text, commercial status (`approved`, `unknown`, `not_allowed`), reviewer, reviewed timestamp, and notes.

Implement rights behavior:

- The final manifest must be derived from the models/assets actually used in final still sidecars, clip sidecars, audio plan, and EDL—not from a hard-coded starter list.
- Missing, unknown, expired, or non-commercial rights block `UPLOAD_READY`.
- A review package may be created with explicit blocker notices; it cannot imply clearance.
- Do not automatically assert Fesliyan licensing or any music credit. Use no music by default until the exact local source/version/license is reviewed and recorded.
- Store the owner’s novel-rights and narrator-voice confirmation without uploading or exposing the private source recording.

Implement prompt/title/thumbnail safety checks:

- Apply checks to chapter adaptation output, director package text, image/video prompts, titles, descriptions, thumbnail text, and voice inputs before render.
- Reject or block: named living artists/studios/franchises requested as style imitation; real-person likenesses; third-party cloned voices; and unverified externally sourced character references.
- Allow original fictional character names only when they appear in the character bible and have approved status.
- Record explicit human overrides, including rationale and timestamp. Overrides cannot bypass a missing third-party voice/likeness consent record.

Acceptance tests:

- Unknown music or LoRA status blocks an upload package.
- A final EDL that uses an unregistered asset blocks release.
- A prompt that names a protected person or artist is rejected with a useful error.
- A Chapter 1 manifest can be initialized with only owner-confirmed story and narrator entries, while all other entries remain honestly unknown.

### Phase 2 — Director package and series bible

Add or complete schemas and editable JSON/Markdown artifacts for:

- `series_bible`: original art direction, palette, line treatment, lighting, lens language, aspect ratio, recurring motifs, prohibited traits, negative prompts, and original-series positioning.
- `character_bible`: stable `character_id`, canonical physical description, approved references, wardrobe variants, age category, voice notes, safety restrictions, LoRA details/version, approval state, and change history.
- `director_package`: one-sentence episode promise; intended audience/emotion; 0–20 second hook; central dramatic question; midpoint reversal; climax; ending question/payoff; source spans; beat sheet; scene plan; shot budget; continuity ledger; and explicit `owner_approved` metadata.

For Chapter 1, create a new director package rather than using the existing repetitive `scenes/ch001.json` as creative truth.

Chapter 1 pilot specifications:

- Target runtime: 90 seconds; acceptable range 60–120 seconds.
- English narration only; approximately 200–240 words at the validated final TTS speed.
- 10–14 story scenes and 18–24 meaningful shots.
- Suggested composition budget: at least 3 wide/establishing shots, 5 medium shots, 5 close-ups, 3 inserts/detail shots, and 2–3 environmental transitions.
- No consecutive duplicate composition/location/camera combinations unless a deliberate hold is marked and justified.
- Give each scene a purpose, conflict/change, focal character, location/time, narration versus dialogue designation, visual motif, intended shot type, camera movement, duration, and source references.
- Preserve novel facts. Summarize and compress; do not invent major plot changes.

Implement integration, not just generation:

- Validate existing packages before use.
- Never overwrite an owner-edited package without an explicit `--force` or a new version.
- Derive or reconcile scene JSON, shot plan, prompt plan, continuity data, and duration plan from the approved package.
- Emit a clear diff and fail if downstream scenes contradict approved story facts or continuity.
- Invalid LLM JSON must retry safely, then stop for human correction. It must not fall through to a generic scene generator.

Acceptance tests:

- A malformed or unapproved director package blocks render.
- A manual change to an approved scene/shot is retained across reruns.
- A forced regeneration creates a new version and preserves the old package.
- Scene JSON contains traceable source/beat/shot IDs from the approved package.

### Phase 3 — Visual provenance and continuity

Make each accepted still/clip write an immutable sidecar manifest. Required fields:

- Episode, scene, beat, and shot IDs.
- Final prompt and negative prompt.
- Seed, checkpoint/model version/hash, sampler/settings, LoRAs and weights, reference paths/hashes, and timestamp.
- Linked director-package and character-bible version.
- Output file hash and dimensions/frame rate where relevant.
- Automated QA results, confidence, retries/fallbacks, and `approved` / `needs_human_review` / `rejected` state.

Continuity requirements:

- Prominent characters must use an approved reference sheet or approved LoRA/reference-conditioning path.
- Validate signature hairstyle, eye color, wardrobe, age category, identity, required props, duplicate characters, framing, anatomy, and story-critical hands.
- If confidence is insufficient, produce a review item with a timestamp/contact-sheet reference. Never label it as a pass just because a model returned a score.
- Ensure `style_bible` is actually injected into production prompts and manifests, not merely imported.

Motion requirements:

- First detect and truthfully report unavailable H3/EchoMimic dependencies.
- Restore only dependencies with reviewed source/license records. Do not install arbitrary nodes or models from unverified sources.
- H3 Ref2VA int8 is the sole motion engine (2026-09-25); Wan/LTX are removed, not retained.
- Use the existing stable cinematic/parallax path as the default fallback.
- Keep narration-only production. Disable talking-head/lip-sync attempts for the Chapter 1 pilot unless the owner later explicitly enables them.
- Preserve 24fps cadence and existing clip-grade/fallback behavior.

Acceptance tests:

- An accepted still includes all required manifest fields.
- A missing character approval/reference blocks the relevant prominent-character shot.
- An unavailable motion dependency routes to the verified local fallback and records that fallback in the EDL.
- No model use is claimed unless it is discovered in the active ComfyUI environment.

### Phase 4 — Narration, audio plan, and captions

Use the verified local XTTS narrator only. Keep narration speed at the clarity-preserving default unless a documented per-episode override is approved.

Build an executable audio plan for every scene:

- Narration asset and timing.
- Intended silence/breathing room.
- Optional ambience/music/SFX asset IDs, cue timing, emotional intensity, and ducking amount.
- Rights-manifest validation for every selected non-voice asset.

The audio plan must feed the actual assembly process and final EDL; saving unused JSON is insufficient.

Audio requirements:

- Narration remains intelligible.
- Preserve −14 LUFS target and true peak at or below −2 dBTP on the final muxed bytes.
- Fix true-peak failures by correcting audio processing and rerunning verification; no raw/un-normalized fallback may ship.
- Do not add music by default for the zero-cost local pilot. Deliberate silence and owner-created ambience are acceptable.
- Preserve existing A/V correlation and speech-survival QA.

Caption requirements:

- Generate both `.srt` and `.vtt` from final approved narration audio, not estimated scene-only timing.
- Use a local alignment method available under compatible terms; do not add a paid service.
- Segment captions to readable line length and characters-per-second; avoid long whole-scene cues and overlap.
- Add automated timing/readability checks and a sampled human-review checklist.
- Keep captions sidecar by default, with an optional non-destructive burned-in review version.

Acceptance tests:

- An audio-plan asset missing rights evidence blocks final assembly/release.
- Captions have timing from final narration, pass configured reading-speed rules, and include both SRT/VTT.
- A true-peak test failure deletes/rejects the candidate output and produces a useful diagnosis.

### Phase 5 — QA, review assets, and release packages

Implement a release report that groups findings as `BLOCKER`, `REVIEW`, `WARNING`, and `PASS`.

Blockers include at minimum:

- Unresolved rights or consent.
- Missing or invalid director package.
- Missing narration, corrupt media, silence during speech, invalid output dimensions/frame rate/stereo, failed true-peak, A/V sync failure, missing required visual/clip, or content-safety violation.

Review items include at minimum:

- Low visual confidence, character/style drift, warped motion, repeated composition, unclear beat, weak framing, subtitle readability/timing issue, low contrast, or unmotivated camera movement.

Create review assets:

- Timecoded/watermarked review master.
- Contact sheets or timestamped representative frames for every review item.
- Three original thumbnail source images plus concepts; handle empty scenes safely.
- EDL including every scene/shot in/out point, transition, clip fallback, narration/audio cue, captions, and actual asset IDs.

Create two explicit packages:

1. `review_package/`: may be produced with clear blockers/review notices. Never call it release-ready.
2. `upload_package/`: can be created only after all automated blockers are absent and the owner explicitly approves the episode. It must copy—not merely reference—the final MP4, verify its SHA-256 after copy, and include SRT, VTT, EDL, rights manifest, release report, source thumbnails, hash file, and truthful title/description/chapter/pinned-comment drafts.

Metadata requirements:

- Derive credits only from the actual final EDL and approved rights manifest.
- Omit absent music, SFX, or tool credits rather than inventing them.
- Include an accurate public-facing note that this is an original AI-assisted animated adaptation of an original story.
- Do not automatically disclose animation as realistic altered content. Provide a checklist reminding the owner that realistic synthetic scenes, real people, or other policy-relevant content may require YouTube Studio disclosure.
- Do not automatically upload.

Acceptance tests:

- `NOT_RELEASE_READY` cannot generate an `upload_package`.
- An `upload_package` includes and verifies a local MP4 copy.
- Metadata changes accurately when no music is used.
- A review package visibly lists every blocker and review item.

### Phase 6 — Chapter 1 proof-of-quality and validation

After all previous phases pass tests:

1. Build and obtain owner approval for the Chapter 1 director package.
2. Run preflight. Resolve all blockers before rendering.
3. Render a 30-second, 4–6-scene proof using the approved package and local fallback motion.
4. Review story clarity, visual identity, narration, caption readability, pacing, audio levels, and release report.
5. Fix only evidenced issues; preserve good caches and do not purge working assets unnecessarily.
6. With owner approval, render the 90-second Chapter 1 pilot.
7. Generate the review package; require final human approval before producing the upload package.

## Testing requirements

- Inspect existing tests first; update them rather than duplicating coverage.
- Add schema tests for director package, rights manifest, style/character bible, audio plan, shot sidecars, and release report.
- Add tests proving failure on: malformed/unapproved director package, unknown rights, unsafe prompt, missing character approval, unavailable asset, invalid subtitle timing, true-peak failure, incomplete final-media copy, and unresolved critical issue.
- Add a no-GPU end-to-end fixture that creates placeholder media/audio and validates preflight → package behavior.
- Add a short GPU smoke path only after service health is confirmed; it must not perform a full episode render.
- Run focused tests after each phase and report exact commands/results.

## Change discipline

- Use small, reviewable commits/changes grouped by phase.
- Do not alter unrelated user changes.
- Do not delete caches, models, chapters, character assets, or existing outputs to make tests pass.
- Make defaults safe: no unverified music, no automatic upload, no automatic commercial-rights claims, no silent fallback that hides missing assets.
- Update `memory.md`, `rules/`, configuration comments, and user-facing documentation only after verified behavior changes. Resolve contradictions rather than preserving stale claims.
- At completion, provide a concise migration guide: setup command, health command, where the owner edits/approves the director package, how to register rights evidence, how to run a smoke test, how to approve a release, and all remaining manual choices.

## Final response format

When implementation is complete, report:

1. What changed, grouped by phase.
2. Tests and verification performed, including anything that could not be verified.
3. Exact paths to the Chapter 1 director package, rights manifest, review package, and upload package.
4. Any unresolved rights, model, hardware, or creative review items.
5. The single next safe action for the owner.
