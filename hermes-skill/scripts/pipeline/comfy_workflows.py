"""ComfyUI still-workflow builder, extracted verbatim from
episode_producer.generate_image (pure move; call-time ep resolution).

Producer-coupled collaborators (CONFIG, log, LoRA helpers) resolve
through episode_producer AT CALL TIME -- the quality_evolve pattern --
so patch.object(ep, "CONFIG"/...) in tests keeps intercepting exactly
as before. The workflow dict construction below is byte-identical to
the nested original.
"""


def _ep_get():
    import episode_producer as ep
    return ep


def _resolve():
    ep = _ep_get()
    return (ep.CONFIG, ep.log, ep._novel_style_lora,
            ep._lora_candidate_order, ep._comfy_dirs, ep._lora_is_qwen,
            ep._lora_trigger_suffix)


def build_still_workflow(scene, prompt_text, negative, gen_w, gen_h, seed, save_prefix):
    (CONFIG, log, _novel_style_lora, _lora_candidate_order,
     _comfy_dirs, _lora_is_qwen, _lora_trigger_suffix) = _resolve()
    # ponytail: character LoRA (edvyn ep5 proven: trigger + description
    # summons him on-model). Convention: models/loras/<key>*.safetensors.
    # Qwen-Image-2.1 (DiT): UNETLoader/UnetLoaderGGUF + CLIPLoader + VAELoader.
    # Legacy SDXL checkpoint path kept for old caches only.
    _ckpt = str(CONFIG.get("checkpoint", ""))
    _is_qwen = "qwen" in _ckpt.lower()
    _unet_cls = "UnetLoaderGGUF" if _ckpt.lower().endswith(".gguf") else "UNETLoader"
    _te = str(CONFIG.get("qwen_text_encoder", "qwen3vl_8b_int8_convrot.safetensors"))
    _vae = str(CONFIG.get("qwen_vae", "qwen_image_2.1_vae_bf16.safetensors"))
    _model_ref, _clip_ref, _extra = ["1", 0], ["0", 0], {}
    # The novel's STYLE LoRA goes FIRST in the chain, so the character's
    # identity LoRA sits on top of the book's look (Qwen-Image chains
    # LoRAs natively: 21 -> 20 -> sampler).
    _style_lora = _novel_style_lora()
    if _style_lora:
        _extra["21"] = {"class_type": "LoraLoader",
                        "inputs": {"model": ["1", 0], "clip": ["0", 0],
                                   "lora_name": _style_lora["name"],
                                   "strength_model": _style_lora["strength"],
                                   "strength_clip": _style_lora["strength"]}}
        _model_ref, _clip_ref = ["21", 0], ["21", 1]
        log(f"  Style LoRA: {_style_lora['name']} @ {_style_lora['strength']}", 2)
    # (LoRA/anchor selection helpers live at module scope — the anchor
    # block above needs the same Qwen-vs-SDXL test)
    # Anime character LoRAs fight non-anime styles — chain none there
    # (the style LoRA above still applies; trigger gated likewise in
    # episode_producer._lora_trigger_suffix).
    _non_anime = _ep_get()._is_non_anime_style(scene)
    for _ck in (() if _non_anime else _lora_candidate_order(scene)):
        _hits = sorted(f for _d in _comfy_dirs("models")
                       if (_d / "loras").exists()
                       for f in (_d / "loras").glob(f"{_ck}*.safetensors"))
        # prefer a Qwen-format LoRA when the DiT is Qwen (sorted() alone
        # would pick the older SDXL file alphabetically)
        if _hits and _is_qwen:
            _qwen_hits = [f for f in _hits if _lora_is_qwen(f)]
            _hits = _qwen_hits or _hits
        if _hits:
            if _is_qwen and not _lora_is_qwen(_hits[-1]):
                log(f"  LoRA skipped on Qwen DiT (SDXL-only): {_hits[-1].name}", 2)
                break
            _ls = float(CONFIG.get("lora_strength", 0.7))
            # chain from whatever is already loaded (the style LoRA), so
            # the character identity sits ON TOP of the book's style
            _extra["20"] = {"class_type": "LoraLoader",
                             "inputs": {"model": _model_ref, "clip": _clip_ref,
                                        "lora_name": _hits[-1].name,
                                        "strength_model": _ls, "strength_clip": _ls}}
            _model_ref, _clip_ref = ["20", 0], ["20", 1]
            log(f"  LoRA: {_hits[-1].name} @ {_ls}", 2)
            break
    # Trigger resolution hoisted to _lora_trigger_suffix (shared with the
    # hosted still path): token only when a usable LoRA loaded above,
    # bible lora_trigger wins, global token only for its configured
    # owner, plus the style LoRA's own trigger. Same _ptest bytes.
    _ptest = prompt_text + _lora_trigger_suffix(scene)
    if _is_qwen:
        wf = {
            "1": ({"class_type": "UnetLoaderGGUF",
                   "inputs": {"unet_name": _ckpt}}
                  if _unet_cls == "UnetLoaderGGUF" else
                  {"class_type": "UNETLoader",
                   "inputs": {"unet_name": _ckpt, "weight_dtype": "default"}}),
             "0": {"class_type": "CLIPLoader",
                   "inputs": {"clip_name": _te, "type": "qwen_image",
                              "device": str(CONFIG.get(
                                  "still_encoder_device", "default"))}},
            "7": {"class_type": "VAELoader",
                  "inputs": {"vae_name": _vae}},
             "2": {"class_type": "TextEncodeQwenImage21",
                   "inputs": {"prompt": _ptest, "negative_prompt": negative,
                              "clip": _clip_ref, "vae": ["7", 0],
                              # INT, multiples of 32; 0 = keep each ref at own size.
                              "resolution": 1024}},
            "4": {"class_type": "EmptyLatentImage",
                  "inputs": {"width": gen_w, "height": gen_h, "batch_size": 1}},
             "5": {"class_type": "KSampler",
                   "inputs": {"seed": seed,
                              "steps": int(CONFIG.get("auto_tune", {}).get("image_steps", 25)),
                              "cfg": float(CONFIG.get("image_cfg", 1.0)),
                              "sampler_name": str(CONFIG.get("image_sampler", "euler")),
                              "scheduler": str(CONFIG.get("image_scheduler", "simple")),
                              "denoise": 1.0, "model": _model_ref,
                              "positive": ["2", 0], "negative": ["2", 1],
                              "latent_image": ["4", 0]}},
            "6": {"class_type": "VAEDecode",
                  "inputs": {"samples": ["5", 0], "vae": ["7", 0]}},
            "7b": {"class_type": "SaveImage",
                   "inputs": {"filename_prefix": save_prefix, "images": ["6", 0]}},
        }
        wf.update(_extra)
        return wf
    # Legacy SDXL checkpoint path (pre-Qwen caches only).
    _model_ref, _clip_ref = ["1", 0], ["1", 1]
    if "20" in _extra:
        _extra["20"]["inputs"]["clip"] = ["1", 1]
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple",
              "inputs": {"ckpt_name": CONFIG["checkpoint"]}},
        "2": {"class_type": "CLIPTextEncode",
              "inputs": {"text": _ptest, "clip": _clip_ref}},
        "3": {"class_type": "CLIPTextEncode",
              "inputs": {"text": negative, "clip": _clip_ref}},
        "4": {"class_type": "EmptyLatentImage",
              "inputs": {"width": gen_w, "height": gen_h, "batch_size": 1}},
        "5": {"class_type": "KSampler",
              "inputs": {"seed": seed,
                         "steps": int(CONFIG.get("auto_tune", {}).get("image_steps", 25)),
                         "cfg": float(CONFIG.get("image_cfg", 1.0)),
                         "sampler_name": str(CONFIG.get("image_sampler", "euler")),
                         "scheduler": str(CONFIG.get("image_scheduler", "simple")),
                         "denoise": 1.0, "model": _model_ref,
                         "positive": ["2", 0], "negative": ["3", 0],
                         "latent_image": ["4", 0]}},
        "6": {"class_type": "VAEDecode",
              "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage",
              "inputs": {"filename_prefix": save_prefix, "images": ["6", 0]}},
    }
    wf.update(_extra)
    return wf

