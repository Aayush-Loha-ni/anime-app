"""XTTS v2 zero-shot clone server (port 5003): the user's own voice.

Replaces CosyVoice — handles imperfect references gracefully.
Run: python server.py
"""
import hashlib
import io
import threading
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

ROOT = Path(__file__).parent.parent
REF_WAV = ROOT / "voice_user" / "New Recording 3.m4a"
MAX_CHARS = 600
SAMPLE_RATE = 24000

_model = None
_lock = threading.Lock()
_infer_lock = threading.Lock()


def _get():
    global _model
    with _lock:
        if _model is None:
            from TTS.api import TTS
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    return _model


@asynccontextmanager
async def lifespan(app: FastAPI):
    _get()
    yield


app = FastAPI(title="XTTS v2 Clone Server", lifespan=lifespan)


class SpeakReq(BaseModel):
    text: str
    speed: float = 1.0


def _ref_fingerprint():
    with open(REF_WAV, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@app.get("/health")
async def health():
    return {"status": "ok", "loaded": _model is not None,
            "reference": str(REF_WAV.resolve()),
            "reference_hash": _ref_fingerprint()}


@app.post("/cosy")
def speak(req: SpeakReq):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(400, "empty text")
    if len(text) > MAX_CHARS:
        raise HTTPException(400, f"text too long ({len(text)}>{MAX_CHARS})")
    try:
        speed = float(req.speed or 1.0)
    except Exception:
        raise HTTPException(400, "bad speed")

    try:
        tts = _get()
        buf = io.BytesIO()
        with _infer_lock:
            tts.tts_to_file(
                text=text,
                speaker_wav=str(REF_WAV),
                language="en",
                file_path=buf,
            )
        buf.seek(0)
        data = buf.read()
        if len(data) < 1000:
            raise HTTPException(502, "XTTS returned empty audio")
        return Response(content=data, media_type="audio/wav")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, f"XTTS inference failed: {str(e)[:200]}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=5003)
