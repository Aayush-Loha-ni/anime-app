# RULE: Stills — Qwen-Image-2.1 Reference Images

## Engine (verified)

- `qwen_image_2.1_Q4_K_M.gguf` via `UnetLoaderGGUF` (safetensors alt via
  `UNETLoader`) + `qwen3vl_8b_int8_convrot` text encoder on CPU
  (`CLIPLoader`, `device: cpu`) + `qwen_image_vae` (`VAELoader`,
  SaveImage id `7b`). 30 steps, CFG 6.0, `dpmpp_2m` + `karras`.
  Landscape 1344×768, portrait 768×1344 (platform-native, never squeezed).
- CFG 5.0–6.0 is the sweet spot (7.0 oversaturates). No ClipSkip node on
  the DiT path — ClipSkip is an SDXL-only concept, N/A here.
- Seeds: `image_seed_base + chapter*1000 + scene` — deterministic takes.
  New take = bump `image_seed_base` (1000 → 2000 was take 2).
- SDXL LoRAs (e.g. Edvyn) are architecture-locked and NEVER attach to the
  Qwen DiT — the builder logs a skip. Character identity comes from sheet
  anchors + bible tags. `pose` per scene picks from POSE_PRESETS
  (stand/walk/run/sit/kneel/reach/look/carry).

## Anime DNA (baked into every still prompt)

`2d anime, masterpiece, best quality, absurdres, highres, detailed face,
detailed eyes, sharp pronounced facial structure, defined jawline and
cheekbones, crisp facial detail` + bible `prompt_tags`/`danbooru_tags` +
shot preset + setting tags + hard cel-shadow/ink-line block. Anti-CGI
block bans photoreal/3d/pixar/disney explicitly (drift creeps back).

## Consistency stack (in order — each layer compounds)
1. **Bible tags** (`characters/characters.json`): danbooru + prompt tags
   injected per cast member. Identity fallback composes from bible fields.
2. **Shot-aware framing** (BINDING, post-9-17 + torso ban): close-up =
   face-fills-frame portrait (head/shoulders, not torso); medium =
   chest-up with face large and centered; wide = full-body head-to-toe.
   Negatives ban torso-only / waist-up / body-without-face on close-up
   and medium. The old blanket full-body rule drew torso-only close-ups
   in 1344×768 (the model fills frame width and pushes the head out).
   The images gate requires every A-still FILE on disk before clips.
3. **Sheet anchor** (config `sheet_anchor_denoise: 0.7`): character scenes
   start from the sheet front (cover-cropped to scene aspect) via I2I.
   Establishing shots (no cast) stay pure T2I. Eye-verified: green eyes
   carry over, outfits hold.
4. **Character LoRA (SDXL path only):** convention
   `models/loras/<key>*.safetensors`, strength 0.7, trigger word
   auto-appended. Skipped with a log line on the Qwen DiT (identity via
   sheets + anchor there). Mains only (Edvyn ✓); incidentals live on
   sheets + anchor.
5. **Head-inside-frame gate** (fresh A-stills, cast only): prompt locks
   head + headroom, negatives ban cropped/decapitated heads; VLM
   `face_visibility_check` (regex on explicit head/crop phrases, hair
   exclusion) then ONE reframed retry (`face_check_retry_offset`,
   default 50000). Episode budget `face_check_max_reframes` (default 4),
   then keep + flag. Best-available always wins — a flagged still beats a
   gap, never aborts. Cached stills get warn-only flags (no GPU spend).
   HONEST LIMIT: the LLM server is stopped before Phase 2 and no vision
   adapter is staged, so in normal renders the VLM is unreachable and
   the gate passes — the prompt lock is the real net.
   `face_check_enabled: false` to disable.

## Limits (do not re-learn)

- Fringe hides faces BY DESIGN (messy parted-left hair). Sheets lock
  outfit/hair/eye-color; frontal face detail will not come from sheets.
- Civitai LoRAs need login (blocked). Impact-Pack detectors score 0 on
  anime — no detector-based refiner will fire.
- Sheet prompt doctrine: fullbody FIRST as I2I anchor; never say
  "reference/model sheet" (the image model renders collages); xstack tiling
  (ffmpeg v9 `tile` takes one input).
- Grade once: `unsharp` lives in the assembly norm stage ONLY. Build-stage
  filters (cinematic/parallax) run fit-only — double sharpening shimmers
  edges into fake motion.
