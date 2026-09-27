# RULE: Characters — Sheets, Dossiers, LoRA

## Pipeline (automatic from first appearance)

1. **Bible first** (`characters/characters.json`): prompt_tags +
   danbooru_tags per character. New character = bible entry BEFORE any
   generation. No bible entry, no sheet, no stills. Enforced by the
   sheets gate (missing sheet aborts before GPU spend).
2. **Sheet** (`characters/sheets/<key>_sheet.png` + 6 labeled views):
   fullbody FIRST as I2I anchor; BOTH tag sets in every prompt;
   per-view denoise (0.6 near / 0.75 angles); xstack tiling.
3. **Dossier** (`characters/pages/<key>.html` + index): sheet, views,
   bio table, copyable prompt tags, voice player. One page = full profile.
4. **LoRA** (`models/loras/<key>*.safetensors`, trigger = key):
    10–20 captioned 1024px (sheets + episode stills, pruned captions —
    identity in the trigger, variables in the caption), rank16/alpha8,
    unet 1e-4 / TE 5e-5, cosine, bf16, isolated `_training/` env.
    Eye-verify trigger+description before wiring. SDXL-only: the Qwen-DiT
    still path skips LoRA attach (sheets + anchor carry identity there).

## Trigger discipline

- LoRA fires ONLY with `<key>` in the prompt + description support
  (trigger alone draws empty streets — verified).
- Pipeline auto-appends trigger + LoraLoader @0.7 for cast scenes on the
  SDXL checkpoint path; skipped with a log line on Qwen-Image-2.1.
- Caption pruning is load-bearing: hair/eye/coat words OUT of captions
  (bound to trigger), pose/setting/background words IN.
