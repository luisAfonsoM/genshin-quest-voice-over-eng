"""Localhost HTTP sidecar for Qwen3-TTS (1.7B / 0.6B) CUDA-graph GPU inference.

Runs inside the isolated Python 3.12 Qwen-TTS environment
(``~/.genshin-quest-voice-over/qwen-tts-venv``) using ``faster-qwen3-tts``
(CUDA graph capture for both the talker LLM and 15-step subtalker) so PyTorch
and ``transformers==5.15.1`` never conflict with the main app or Chatterbox.

Binds strictly to ``127.0.0.1`` and reuses the shared zero-shot reference voice
pack in ``~/.genshin-quest-voice-over/voices/chatterbox`` (including exact
named-character clips under ``characters/``). If a ``<voice>.txt`` transcript
sits next to ``<voice>.wav``, full ICL voice cloning is automatically enabled
for that clip; otherwise fast x-vector speaker cloning is used.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import threading
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from faster_qwen3_tts import FasterQwen3TTS  # pyrefly: ignore=missing-import
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [qwen-tts-sidecar] %(message)s")
logger = logging.getLogger("qwen_tts_sidecar")

DEFAULT_QWEN_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
_FADE_MS = 5
# 8 frames @ 12 Hz = 667 ms audio (~400 ms compute even under 4K Genshin GPU load).
# Chunk 0 buffers until at least _MIN_FIRST_CHUNK_SECONDS of non-silent audio is ready
# after trimming leading silence, guaranteeing >700 ms runway for Chunk 1 (zero underruns).
_STREAM_CHUNK_FRAMES = 8
_MIN_FIRST_CHUNK_SECONDS = 1.15
_SILENCE_THRESHOLD = 0.003

_MODEL_LOCK = threading.Lock()
_CANCEL_LOCK = threading.Lock()
_STATE: dict[str, Any] = {
    "model": None,
    "model_id": DEFAULT_QWEN_MODEL,
    "device": "cpu",
    "sample_rate": 24000,
    "voices_dir": Path.home() / ".genshin-quest-voice-over" / "voices" / "chatterbox",
    "active_cancel": None,
}


class SynthRequest(BaseModel):
    """Payload for ``POST /synthesize`` and ``POST /synthesize-stream``."""

    text: str
    voice: str = "female_adult_calm_3729"
    language: str = "English"
    temperature: float = 0.65
    top_p: float = 0.85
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


def _load_optional_ref_text(wav_path: Path) -> str:
    txt_path = wav_path.with_suffix(".txt")
    if txt_path.is_file():
        try:
            text = txt_path.read_text(encoding="utf-8-sig").strip()
            if text:
                return text
        except OSError:
            pass
    return ""


def _begin_request_cancel() -> threading.Event:
    cancel = threading.Event()
    with _CANCEL_LOCK:
        prev: threading.Event | None = _STATE["active_cancel"]
        if prev is not None:
            prev.set()
        _STATE["active_cancel"] = cancel
    return cancel


def _clear_request_cancel(cancel: threading.Event) -> None:
    with _CANCEL_LOCK:
        if _STATE["active_cancel"] is cancel:
            _STATE["active_cancel"] = None


def _float_to_pcm16(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def _apply_fade_in(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    fade_samples = min(len(samples) // 4, int(sample_rate * _FADE_MS / 1000))
    if fade_samples > 1:
        samples = samples.copy()
        ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        samples[:fade_samples] *= ramp
    return samples


def _samples_to_wav_bytes(samples: np.ndarray, sample_rate: int, trailing_pause_ms: int = 0) -> bytes:
    arr = np.asarray(samples, dtype=np.float32).squeeze().copy()
    if len(arr) > 0 and sample_rate > 0:
        active = np.flatnonzero(np.abs(arr) > _SILENCE_THRESHOLD)
        if len(active) > 0:
            lead_pad = int(sample_rate * 0.025)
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


def _stream_pcm_chunks(
    model: Any,
    wav_path: Path,
    text: str,
    *,
    language: str = "English",
    temperature: float = 0.65,
    top_p: float = 0.85,
    trailing_pause_ms: int = 0,
    cancel_event: threading.Event,
) -> Iterator[bytes]:
    """Stream 24 kHz mono signed-16-bit PCM chunks from ``FasterQwen3TTS``."""
    ref_text = _load_optional_ref_text(wav_path)
    xvec_only = not bool(ref_text)
    t0 = time.perf_counter()
    first_chunk_ms: float | None = None
    chunks_sent = 0
    total_samples = 0
    sr = int(_STATE["sample_rate"])

    try:
        with _MODEL_LOCK, torch.inference_mode():
            if cancel_event.is_set():
                return
            first_buf: list[np.ndarray] = []
            first_buf_samples = 0
            leading_trimmed = False

            for audio_chunk, chunk_sr, _timing in model.generate_voice_clone_streaming(
                text=text,
                language=language,
                ref_audio=str(wav_path),
                ref_text=ref_text,
                xvec_only=xvec_only,
                temperature=temperature,
                top_p=top_p,
                top_k=30,
                chunk_size=_STREAM_CHUNK_FRAMES,
            ):
                if cancel_event.is_set():
                    return
                sr = int(chunk_sr)
                seg = np.asarray(audio_chunk, dtype=np.float32).squeeze()
                if len(seg) == 0:
                    continue

                if chunks_sent == 0:
                    if not leading_trimmed:
                        active = np.flatnonzero(np.abs(seg) > _SILENCE_THRESHOLD)
                        if len(active) == 0:
                            # Pure leading silence: wait for speech onset before counting runway
                            continue
                        lead_pad = int(sr * 0.025)
                        start = max(0, int(active[0]) - lead_pad)
                        seg = seg[start:]
                        leading_trimmed = True
                    first_buf.append(seg)
                    first_buf_samples += len(seg)
                    if first_buf_samples < int(sr * _MIN_FIRST_CHUNK_SECONDS):
                        continue
                    combined = np.concatenate(first_buf) if len(first_buf) > 1 else first_buf[0]
                    combined = _apply_fade_in(combined, sr)
                    first_buf.clear()
                    first_buf_samples = 0
                    first_chunk_ms = (time.perf_counter() - t0) * 1000
                    chunks_sent += 1
                    total_samples += len(combined)
                    yield _float_to_pcm16(combined)
                    continue

                chunks_sent += 1
                total_samples += len(seg)
                yield _float_to_pcm16(seg)

            if cancel_event.is_set():
                return

            # Short utterance that finished before reaching _MIN_FIRST_CHUNK_SECONDS
            if first_buf:
                combined = np.concatenate(first_buf) if len(first_buf) > 1 else first_buf[0]
                combined = _apply_fade_in(combined, sr)
                first_chunk_ms = (time.perf_counter() - t0) * 1000
                chunks_sent += 1
                total_samples += len(combined)
                yield _float_to_pcm16(combined)

            if trailing_pause_ms > 0 and chunks_sent > 0 and sr > 0:
                pad = np.zeros(int(sr * trailing_pause_ms / 1000), dtype=np.float32)
                total_samples += len(pad)
                yield _float_to_pcm16(pad)

            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.info(
                "Streamed voice=%s mode=%s chars=%d chunks=%d audio=%.2fs ttfa=%.0fms total=%.0fms",
                wav_path.stem,
                "xvec" if xvec_only else "icl",
                len(text),
                chunks_sent,
                total_samples / float(sr),
                first_chunk_ms or elapsed_ms,
                elapsed_ms,
            )
    finally:
        _clear_request_cancel(cancel_event)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    model_id: str = _STATE["model_id"]
    _STATE["device"] = device

    t0 = time.perf_counter()
    logger.info("Loading FasterQwen3TTS model=%s on device=%s dtype=%s...", model_id, device, dtype)
    model = FasterQwen3TTS.from_pretrained(
        model_id,
        device=device,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    _STATE["model"] = model
    _STATE["sample_rate"] = int(getattr(model, "sample_rate", 24000) or 24000)
    logger.info("FasterQwen3TTS loaded in %.2fs (sr=%d)", time.perf_counter() - t0, _STATE["sample_rate"])

    # Warm up CUDA graphs + any exact named-character clips (e.g. char/paimon ICL prompt)
    # so the very first in-game line has zero cold-start latency.
    voices_dir: Path = _STATE["voices_dir"]
    voices = _list_voices(voices_dir)
    if voices:
        warmup_targets = [voices[0], *[v for v in voices if v.startswith("char/") and v != voices[0]]]
        for voice_id in warmup_targets:
            try:
                wav_path = _resolve_voice_file(voices_dir, voice_id)
                warmup_cancel = threading.Event()
                for _ in _stream_pcm_chunks(model, wav_path, "Ready.", cancel_event=warmup_cancel):
                    pass
                if device == "cuda":
                    torch.cuda.synchronize()
                logger.info("CUDA graph warmup complete (voice=%s).", voice_id)
            except Exception as exc:  # noqa: BLE001 - warmup failure should not block startup
                logger.warning("Warmup skipped for %s: %s", voice_id, exc)
    yield
    _STATE["model"] = None
    if device == "cuda":
        torch.cuda.empty_cache()


app = FastAPI(title="Qwen3-TTS Local GPU Sidecar", lifespan=_lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    model = _STATE["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    voices_dir: Path = _STATE["voices_dir"]
    return {
        "status": "ok",
        "model": _STATE["model_id"],
        "device": _STATE["device"],
        "streaming": True,
        "sample_rate": int(_STATE["sample_rate"]),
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

    ref_text = _load_optional_ref_text(wav_path)
    xvec_only = not bool(ref_text)
    cancel_event = _begin_request_cancel()
    t0 = time.perf_counter()
    chunks: list[np.ndarray] = []
    sr = int(_STATE["sample_rate"])
    try:
        with _MODEL_LOCK, torch.inference_mode():
            for audio_chunk, chunk_sr, _timing in model.generate_voice_clone_streaming(
                text=text,
                language=req.language,
                ref_audio=str(wav_path),
                ref_text=ref_text,
                xvec_only=xvec_only,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=30,
                chunk_size=_STREAM_CHUNK_FRAMES,
            ):
                if cancel_event.is_set():
                    break
                sr = int(chunk_sr)
                chunks.append(np.asarray(audio_chunk, dtype=np.float32).squeeze())
            if _STATE["device"] == "cuda":
                torch.cuda.synchronize()
    finally:
        _clear_request_cancel(cancel_event)

    samples = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    wav_bytes = _samples_to_wav_bytes(samples, sr, trailing_pause_ms=req.trailing_pause_ms)
    duration = len(samples) / float(sr) if sr > 0 else 0.0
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
            "X-Sample-Rate": str(sr),
            "X-Duration": f"{duration:.3f}",
        },
    )


@app.post("/synthesize-stream")
def synthesize_stream(req: SynthRequest) -> StreamingResponse:
    """Stream raw 24 kHz mono signed-16-bit PCM chunks as soon as Qwen3-TTS emits frames."""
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

    cancel_event = _begin_request_cancel()
    pcm_stream = _stream_pcm_chunks(
        model,
        wav_path,
        text,
        language=req.language,
        temperature=req.temperature,
        top_p=req.top_p,
        trailing_pause_ms=req.trailing_pause_ms,
        cancel_event=cancel_event,
    )
    return StreamingResponse(
        pcm_stream,
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": str(int(_STATE["sample_rate"])),
            "X-Channels": "1",
            "X-Sample-Width": "2",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-TTS CUDA-graph localhost TTS sidecar")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8124)
    parser.add_argument(
        "--model",
        default=os.environ.get("QWEN_TTS_MODEL", DEFAULT_QWEN_MODEL),
        help=f"HuggingFace model ID (default: {DEFAULT_QWEN_MODEL})",
    )
    parser.add_argument(
        "--voices-dir",
        type=Path,
        default=Path.home() / ".genshin-quest-voice-over" / "voices" / "chatterbox",
    )
    args = parser.parse_args()
    _STATE["model_id"] = args.model
    _STATE["voices_dir"] = args.voices_dir
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
