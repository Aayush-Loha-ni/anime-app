# RULE: Voice — The User's Own Clone, One Engine

## Direction (mandated — Qwen3-TTS since 2026-09-28)

- **Single TTS engine: Qwen3-TTS-12Hz-1.7B-Base on :5003.**
  XTTS v2, CosyVoice 3, Chatterbox, F5 and Kokoro presets,
  per-character clone refs, DeepFilterNet and VoiceFixer are DELETED —
  not disabled, gone.
  One narrator voice (the user's) for every scene. No consent risk
  (own voice), deterministic.
- **Why:** XTTS v2 is Coqui Public Model License 1.0.0 — non-commercial
  use of the model AND its outputs only. We ship to YouTube. Qwen3-TTS
  weights are Apache-2.0. This is a licensing fix, not a taste call.
- Zero-shot, no training. Handles imperfect references gracefully.
  Canonical ref: `voice_user/qwen_ref_24k.wav` (8.63 s cut from
  `voice_user/New Recording 3.m4a`), transcript in `cosy-server/ref.json`.
- **Qwen3-TTS needs a reference transcript** (`ref_text`, ICL mode).
  Changing the ref means changing both `ref.json` keys together —
  an empty `text` aborts server startup by design, not silently.
- `cosy-server/server.py`: Qwen3-TTS model + preload-at-startup lifespan,
  SYNC endpoint, single-level infer lock, raw-wav `/cosy`, MAX_CHARS 600,
  fail-loud 400/502. Same API shape as before, pipeline untouched.
  Install: `pip install --no-deps qwen-tts==0.1.1` + `accelerate` +
  `transformers==4.57.3` + `sox`. No torch pin — chatterbox-tts pins
  `torch==2.6.0`, which has no sm_120 kernels and cannot run on the 5080.
- Output is 24000 Hz, same as XTTS v2, so the trim chain and the 44.1 kHz
  assembly resample are unchanged.
- `speed` is accepted and IGNORED. Qwen3-TTS has no speed control.
  `voice_speed` is pinned to 1.0; wire an atempo pass if it ever moves.
- Throughput: ~5x real-time on the 5080 (≈29 s for 5.8 s of audio) with
  `attn_implementation="sdpa"`. flash-attn has no Windows wheel.
  Cost is a few extra minutes per episode; quality/licence is the point.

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
  voice. NOT honoured by Qwen3-TTS — see Direction.
- Voice-swap (new reference, same text) still needs manual wav delete —
  documented gap, rare path.
