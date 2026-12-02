"""Localhost HTTP sidecar for Chatterbox-Turbo GPU inference.

Runs inside the isolated Python 3.11 Chatterbox environment
(``~/.genshin-quest-voice-over/chatterbox-venv``) so PyTorch / numpy<2 never
conflict with the main Python 3.12 application environment.

Binds strictly to ``127.0.0.1`` and caches speaker conditionals in VRAM/RAM so
switching between NPC voices takes <0.1 ms.
"""

from __future__ import annotations

import argparse
import io
import logging
import threading
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import uvicorn
from chatterbox.tts_turbo import ChatterboxTurboTTS  # pyrefly: ignore=missing-import
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [chatterbox-sidecar] %(message)s")
logger = logging.getLogger("chatterbox_sidecar")

_FADE_MS = 5
_MODEL_LOCK = threading.Lock()
_STATE: dict[str, Any] = {
    "model": None,
    "device": "cpu",
    "voices_dir": Path.home() / ".genshin-quest-voice-over" / "voices" / "chatterbox",
    "conds_cache": {},
}


class SynthRequest(BaseModel):
    """Payload for ``POST /synthesize``."""

    text: str
    voice: str = "female_heart"
    temperature: float = 0.8
    trailing_pause_ms: int = 0


def _list_voices(voices_dir: Path) -> list[str]:
    if not voices_dir.is_dir():
        return []
    npc_voices = sorted(p.stem for p in voices_dir.glob("*.wav") if not p.name.startswith("_"))
    chars_dir = voices_dir / "characters"
    char_voices = (
        sorted(f"char/{p.stem}" for p in chars_dir.glob("*.wav") if not p.name.startswith("_"))
        if chars_dir.is_dir()
        else []
    )
    return [*npc_voices, *char_voices]


def _resolve_voice_file(voices_dir: Path, voice_name: str) -> Path:
    normalized = voice_name.strip().replace("\\", "/")
    if normalized.startswith("char/"):
        safe_char = Path(normalized[5:]).stem
        candidate = voices_dir / "characters" / f"{safe_char}.wav"
        if candidate.is_file():
            return candidate
    safe_name = Path(normalized).stem
    candidate = voices_dir / f"{safe_name}.wav"
    if candidate.is_file():
        return candidate
    available = [v for v in _list_voices(voices_dir) if not v.startswith("char/")] or _list_voices(voices_dir)
    if not available:
        raise FileNotFoundError(f"No .wav reference voices found in {voices_dir}")
    fallback_name = available[0]
    fallback = (
        voices_dir / "characters" / f"{fallback_name[5:]}.wav"
        if fallback_name.startswith("char/")
        else voices_dir / f"{fallback_name}.wav"
    )
    logger.warning("Voice '%s' not found; falling back to '%s'.", voice_name, fallback_name)
    return fallback


def _get_or_prepare_conds(model: Any, wav_path: Path) -> Any:
    cache: dict[str, tuple[float, Any]] = _STATE["conds_cache"]
    mtime = wav_path.stat().st_mtime
    key = str(wav_path)
    cached = cache.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    t0 = time.perf_counter()
    model.prepare_conditionals(str(wav_path))
    conds = model.conds
    cache[key] = (mtime, conds)
    logger.info("Prepared conditionals for '%s' in %.0f ms", wav_path.stem, (time.perf_counter() - t0) * 1000)
    return conds


def _samples_to_wav_bytes(samples: np.ndarray, sample_rate: int, trailing_pause_ms: int = 0) -> bytes:
    arr = np.asarray(samples, dtype=np.float32).squeeze().copy()
    # Trim only true dead silence (< -50 dB) with a generous 90 ms tail pad so soft
    # trailing consonants ("-ng", "-s", "-th") are never clipped.
    if len(arr) > 0 and sample_rate > 0:
        active = np.flatnonzero(np.abs(arr) > 0.003)
        if len(active) > 0:
            lead_pad = int(sample_rate * 0.03)
            tail_pad = int(sample_rate * 0.09)
            start = max(0, int(active[0]) - lead_pad)
            end = min(len(arr), int(active[-1]) + tail_pad)
            arr = arr[start:end]
    fade_samples = min(len(arr) // 4, int(sample_rate * _FADE_MS / 1000))
    if fade_samples > 1:
        ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        arr[:fade_samples] *= ramp
        arr[-fade_samples:] *= ramp[::-1]
    if trailing_pause_ms > 0 and sample_rate > 0:
        pad = np.zeros(int(sample_rate * trailing_pause_ms / 1000), dtype=np.float32)
        arr = np.concatenate([arr, pad])
    pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _STATE["device"] = device
    t0 = time.perf_counter()
    logger.info("Loading ChatterboxTurboTTS on device=%s...", device)
    model = ChatterboxTurboTTS.from_pretrained(device=device)
    _STATE["model"] = model
    logger.info("ChatterboxTurboTTS loaded in %.2fs (sr=%d)", time.perf_counter() - t0, model.sr)

    # Warm up first available NPC reference voice so the very first in-game line is fast
    voices_dir: Path = _STATE["voices_dir"]
    voices = _list_voices(voices_dir)
    if voices:
        try:
            wav_path = _resolve_voice_file(voices_dir, voices[0])
            with _MODEL_LOCK, torch.inference_mode():
                model.conds = _get_or_prepare_conds(model, wav_path)
                _ = model.generate("Ready.")
                if device == "cuda":
                    torch.cuda.synchronize()
            logger.info("GPU warmup complete (voice=%s).", voices[0])
        except Exception as exc:  # noqa: BLE001 - warmup failure should not block startup
            logger.warning("Warmup skipped: %s", exc)
    yield
    _STATE["model"] = None
    _STATE["conds_cache"].clear()
    if device == "cuda":
        torch.cuda.empty_cache()


app = FastAPI(title="Chatterbox-Turbo Local TTS Sidecar", lifespan=_lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    model = _STATE["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    voices_dir: Path = _STATE["voices_dir"]
    return {
        "status": "ok",
        "model": "chatterbox-turbo",
        "device": _STATE["device"],
        "sample_rate": int(model.sr),
        "voices": _list_voices(voices_dir),
    }


@app.get("/voices")
def list_voices() -> dict[str, list[str]]:
    return {"voices": _list_voices(_STATE["voices_dir"])}


@app.post("/synthesize")
def synthesize(req: SynthRequest) -> Response:
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text must not be empty")
    model = _STATE["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    voices_dir: Path = _STATE["voices_dir"]
    try:
        wav_path = _resolve_voice_file(voices_dir, req.voice)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    t0 = time.perf_counter()
    with _MODEL_LOCK, torch.inference_mode():
        model.conds = _get_or_prepare_conds(model, wav_path)
        wav_tensor = model.generate(text, temperature=req.temperature)
        if _STATE["device"] == "cuda":
            torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    samples = wav_tensor.squeeze(0).detach().cpu().numpy()
    wav_bytes = _samples_to_wav_bytes(samples, int(model.sr), trailing_pause_ms=req.trailing_pause_ms)
    duration = len(samples) / float(model.sr)
    logger.info(
        "Synthesized voice=%s chars=%d audio=%.2fs in %.0fms",
        wav_path.stem,
        len(text),
        duration,
        elapsed_ms,
    )
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Sample-Rate": str(int(model.sr)),
            "X-Duration": f"{duration:.3f}",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Chatterbox-Turbo localhost TTS sidecar")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8123)
    parser.add_argument(
        "--voices-dir",
        type=Path,
        default=Path.home() / ".genshin-quest-voice-over" / "voices" / "chatterbox",
    )
    args = parser.parse_args()
    _STATE["voices_dir"] = args.voices_dir
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
