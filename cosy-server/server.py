"""Qwen3-TTS zero-shot clone server (port 5003): the user's own voice.

Replaces XTTS v2. Apache-2.0 weights (XTTS v2 is CPML, non-commercial only).
Run: python server.py
"""
import hashlib
import io
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
import soundfile as sf

HERE = Path(__file__).parent
REF_JSON = HERE / "ref.json"
MAX_CHARS = 600
MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

_model = None
_prompt = None
_lock = threading.Lock()
_infer_lock = threading.Lock()


def _ref():
    cfg = json.loads(REF_JSON.read_text(encoding="utf-8"))
    wav = Path(cfg["wav"])
    if not wav.is_absolute():
        wav = HERE.parent / wav
    text = (cfg.get("text") or "").strip()
    if not text:
        raise RuntimeError(f"{REF_JSON} has no 'text' — Qwen3-TTS needs a reference transcript")
    return wav, text


def _get():
    """Load model + build the clone prompt once. The prompt is the expensive
    part (speech tokenizer encode + speaker embedding); building it per request
    re-does that work for every sentence. Reused for the process lifetime."""
    global _model, _prompt
    with _lock:
        if _model is None:
            from qwen_tts import Qwen3TTSModel
            _model = Qwen3TTSModel.from_pretrained(
                MODEL_ID,
                device_map="cuda:0" if torch.cuda.is_available() else "cpu",
                dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                # flash-attn has no Windows wheel; sdpa is the supported path.
                attn_implementation="sdpa",
            )
            wav, text = _ref()
            # ponytail: x_vector_only_mode=True keeps ONLY the speaker
            # embedding (timbre/identity) and discards the reference's audio
            # tokens. The reference is a SUNG clip ("Little Things"), and with
            # full-ref conditioning the model echoed the lyric at the start of
            # every generation: measured opening-vs-reference correlation
            # +0.273 (first 1.0s +0.240) with False, dropping to -0.121 on the
            # first second with True. The model card notes x_vector_only can
            # reduce cloning fidelity — an accepted trade against hearing your
            # own lyric on every line. Revert to False once the reference is a
            # spoken, not sung, recording.
            _prompt = _model.create_voice_clone_prompt(
                ref_audio=str(wav), ref_text=text, x_vector_only_mode=True)
    return _model, _prompt


@asynccontextmanager
async def lifespan(app: FastAPI):
    _get()
    yield


app = FastAPI(title="Qwen3-TTS Clone Server", lifespan=lifespan)


class SpeakReq(BaseModel):
    text: str
    # ponytail: accepted so the pipeline's POST is unchanged, but IGNORED —
    # Qwen3-TTS has no speed control and voice_speed is pinned to 1.0 anyway.
    # Wire it to generation kwargs (or an atempo pass) if you ever need <1.0.
    speed: float = 1.0


@app.get("/health")
async def health():
    wav, _ = _ref()
    return {"status": "ok", "loaded": _model is not None,
            "engine": MODEL_ID,
            "reference": str(wav.resolve()),
            "reference_hash": hashlib.sha256(wav.read_bytes()).hexdigest()}


@app.post("/cosy")
def speak(req: SpeakReq):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(400, "empty text")
    if len(text) > MAX_CHARS:
        raise HTTPException(400, f"text too long ({len(text)}>{MAX_CHARS})")
    try:
        model, prompt = _get()
        with _infer_lock:
            wavs, sr = model.generate_voice_clone(
                text=text,
                language="English",
                voice_clone_prompt=prompt,
            )
        wav = np.asarray(wavs[0], dtype=np.float32)
        if wav.size == 0:
            raise HTTPException(502, "Qwen3-TTS returned empty audio")
        buf = io.BytesIO()
        sf.write(buf, wav, int(sr), format="WAV", subtype="PCM_16")
        data = buf.getvalue()
        if len(data) < 1000:
            raise HTTPException(502, "Qwen3-TTS returned empty audio")
        return Response(content=data, media_type="audio/wav")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, f"Qwen3-TTS inference failed: {str(e)[:200]}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=5003)
