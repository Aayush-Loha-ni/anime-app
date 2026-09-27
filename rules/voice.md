# RULE: Voice — The User's Own Clone, One Engine

## Direction (mandated — XTTS v2 since 2026-09-20)

- **Single TTS engine: XTTS v2 (Coqui TTS) on :5003.**
  CosyVoice 3, Chatterbox, F5, Kokoro presets, per-character clone
  refs, DeepFilterNet and VoiceFixer are DELETED — not disabled, gone.
  One narrator voice (the user's, `voice_user/New Recording 3.m4a`) for every scene.
  No consent risk (own voice), deterministic.
- Zero-shot, no training. Handles imperfect references gracefully —
  no exact transcript match required. Raw `.m4a` recordings work.
  Canonical ref: `voice_user/New Recording 3.m4a`.
- `cosy-server/server.py`: XTTS v2 model + preload-at-startup lifespan,
  SYNC endpoint, single-level infer lock, raw-wav `/cosy`, MAX_CHARS 600,
  fail-loud 400/502. Same API shape as CosyVoice for pipeline compat.
- Install: `pip install coqui-tts` (already installed). Uses CUDA when
  available, falls back to CPU. Model: `tts_models/multilingual/multi-dataset/xtts_v2`.

## Mastering

- Target: integrated −14 LUFS, true peak ≤ −2.0 dBTP, LRA 11 (YouTube).
- STEREO dual-mono master (mono voice in both channels); post-music
  loudnorm + TP assert on shipped bytes.
- Trim chain (engine-agnostic, keep): silenceremove 0.2s/−50dB both
  ends (reverse), `apad=0.25`, `volume=-3dB`. QA detects at the same
  −50dB so soft consonants aren't flagged as silence.

## Sidecar cache (sacred, gated)

- Every `.wav` has a `.txt` sidecar holding the EXACT sent text.
  Match = cache hit (no server call). Mismatch = regen.
- BINDING: the voice gate requires every wav to carry a NON-EMPTY
  sidecar. Untrusted cache aborts the render — never ship mystery audio.
- `compute_scene_durations` kills dead air from real wav lengths;
  `voice_speed` 1.0; `voice_speeds: {<char_key>: <speed>}` overrides per
  voice (XTTS v2 takes `speed` per request).
- Voice-swap (new reference, same text) still needs manual wav delete —
  documented gap, rare path.
