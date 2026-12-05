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
from chatterbox.models.s3gen.const import S3GEN_SIL  # pyrefly: ignore=missing-import
from chatterbox.tts_turbo import ChatterboxTurboTTS, punc_norm  # pyrefly: ignore=missing-import
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from transformers.generation.logits_process import (  # pyrefly: ignore=missing-import
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [chatterbox-sidecar] %(message)s")
logger = logging.getLogger("chatterbox_sidecar")

_FADE_MS = 5
_MAX_VALID_SPEECH_TOKEN = 6561
_SAMPLES_PER_TOKEN = 960  # 24 kHz * 40 ms per S3 speech token
# Inverted ramp-up chunk schedule (in S3 tokens, 40 ms/token):
# - Chunk 0 (38 tokens = 1.52 s): fast sub-second TTFA with enough audio runway to absorb
#   4K game GPU contention while Chunk 1 generates.
# - Chunk 1 (24 tokens = 0.96 s): intentionally SMALLER than Chunk 0 so it finishes well
#   before Chunk 0 runs dry (preventing an audible pause after the first 2-3 words).
# - Chunk 2 (34 tokens = 1.36 s) -> Chunk 3+ (44 tokens = 1.76 s): ramps up once buffer builds.
_CHUNK_SCHEDULE = (38, 24, 34, 44)
_CONTEXT_TOKENS = 10  # 400 ms left acoustic context for S3Gen continuity
_LOOKAHEAD_TOKENS = 3  # 120 ms right lookahead to avoid vocoder edge artifacts
_CROSSFADE_SAMPLES = 480  # 20 ms squared-cosine crossfade between streamed chunks
_SILENCE_THRESHOLD = 0.003

_MODEL_LOCK = threading.Lock()
_CANCEL_LOCK = threading.Lock()
_STATE: dict[str, Any] = {
    "model": None,
    "device": "cpu",
    "t3_dtype": torch.float32,
    "voices_dir": Path.home() / ".genshin-quest-voice-over" / "voices" / "chatterbox",
    "conds_cache": {},
    "active_cancel": None,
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
    t3_dtype: torch.dtype = _STATE["t3_dtype"]
    if t3_dtype != torch.float32:
        conds.t3 = conds.t3.to(dtype=t3_dtype)
    cache[key] = (mtime, conds)
    logger.info("Prepared conditionals for '%s' in %.0f ms", wav_path.stem, (time.perf_counter() - t0) * 1000)
    return conds


def _begin_request_cancel() -> threading.Event:
    """Create a cancellation token for the new request and abort any superseded GPU loop."""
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


def _crossfade(prev_tail: np.ndarray, head: np.ndarray) -> np.ndarray:
    """Blend ``prev_tail`` into the start of ``head`` with a constant-sum squared-cosine curve."""
    n = min(len(prev_tail), len(head))
    if n <= 0:
        return head
    t = np.linspace(0.0, np.pi * 0.5, n, dtype=np.float32)
    fade_in = np.sin(t) ** 2
    fade_out = 1.0 - fade_in
    blended = head.copy()
    blended[:n] = prev_tail[:n] * fade_out + head[:n] * fade_in
    return blended


def _apply_fade_in(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    fade_samples = min(len(samples) // 4, int(sample_rate * _FADE_MS / 1000))
    if fade_samples > 1:
        samples = samples.copy()
        ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        samples[:fade_samples] *= ramp
    return samples


def _apply_fade_out(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    fade_samples = min(len(samples) // 4, int(sample_rate * _FADE_MS / 1000))
    if fade_samples > 1:
        samples = samples.copy()
        ramp = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
        samples[-fade_samples:] *= ramp
    return samples


def _iter_t3_tokens(
    model: Any,
    text: str,
    *,
    temperature: float = 0.8,
    top_k: int = 1000,
    top_p: float = 0.95,
    repetition_penalty: float = 1.2,
    max_gen_len: int = 1000,
    cancel_event: threading.Event | None = None,
) -> Iterator[int]:
    """Stream valid S3 speech token IDs directly from Chatterbox-Turbo's T3 model.

    Uses BF16 T3 weights (on CUDA), a pre-allocated GPU token buffer (no ``O(N^2)``
    ``torch.cat``), zero ``tqdm`` overhead, and per-token cancellation checks.
    """
    t3 = model.t3
    norm_text = punc_norm(text)
    text_tokens = model.tokenizer(norm_text, return_tensors="pt", padding=True, truncation=True).input_ids.to(
        model.device
    )

    logits_processors = LogitsProcessorList()
    if temperature > 0 and temperature != 1.0:
        logits_processors.append(TemperatureLogitsWarper(temperature))
    if top_k > 0:
        logits_processors.append(TopKLogitsWarper(top_k))
    if top_p < 1.0:
        logits_processors.append(TopPLogitsWarper(top_p))
    if repetition_penalty != 1.0:
        logits_processors.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))

    speech_start_token = t3.hp.start_speech_token * torch.ones_like(text_tokens[:, :1])
    embeds, _ = t3.prepare_input_embeds(
        t3_cond=model.conds.t3,
        text_tokens=text_tokens,
        speech_tokens=speech_start_token,
        cfg_weight=0.0,
    )

    llm_outputs = t3.tfmr(inputs_embeds=embeds, use_cache=True)
    hidden_states = llm_outputs[0]
    past_key_values = llm_outputs.past_key_values
    speech_logits = t3.speech_head(hidden_states[:, -1:])

    processed = logits_processors(speech_start_token, speech_logits[:, -1, :].float())
    probs = torch.softmax(processed, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)

    token_buf = torch.empty((1, max_gen_len + 1), dtype=next_token.dtype, device=model.device)
    token_buf[:, 0] = next_token[:, 0]
    count = 1
    stop_token = int(t3.hp.stop_speech_token)

    tok_id = int(next_token.item())
    if tok_id == stop_token:
        return
    if tok_id < _MAX_VALID_SPEECH_TOKEN:
        yield tok_id

    current_token = next_token
    for _ in range(max_gen_len):
        if cancel_event is not None and cancel_event.is_set():
            return
        current_embed = t3.speech_emb(current_token)
        llm_outputs = t3.tfmr(
            inputs_embeds=current_embed,
            past_key_values=past_key_values,
            use_cache=True,
        )
        hidden_states = llm_outputs[0]
        past_key_values = llm_outputs.past_key_values
        speech_logits = t3.speech_head(hidden_states)

        processed = logits_processors(token_buf[:, :count], speech_logits[:, -1, :].float())
        probs = torch.softmax(processed, dim=-1)
        try:
            next_token = torch.multinomial(probs, num_samples=1)
        except RuntimeError:
            logger.warning("T3 generation hit degenerate logits at step %d", count)
            break

        tok_id = int(next_token.item())
        if tok_id == stop_token:
            break
        token_buf[:, count] = next_token[:, 0]
        count += 1
        current_token = next_token
        if tok_id < _MAX_VALID_SPEECH_TOKEN:
            yield tok_id


def _decode_s3_window(model: Any, token_ids: list[int]) -> np.ndarray:
    tokens_tensor = torch.tensor(token_ids, dtype=torch.long, device=model.device)
    wav, _ = model.s3gen.inference(
        speech_tokens=tokens_tensor,
        ref_dict=model.conds.gen,
        n_cfm_timesteps=2,
    )
    return wav.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)


def _synthesize_fast_samples(
    model: Any,
    text: str,
    *,
    temperature: float = 0.8,
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    """Fast one-shot BF16 T3 + FP32 S3Gen synthesis (no tqdm, no PerthNet watermark)."""
    tokens = list(_iter_t3_tokens(model, text, temperature=temperature, cancel_event=cancel_event))
    if not tokens:
        return np.zeros(0, dtype=np.float32)
    tokens.extend((S3GEN_SIL, S3GEN_SIL, S3GEN_SIL))
    return _decode_s3_window(model, tokens)


def _stream_pcm_chunks(
    model: Any,
    wav_path: Path,
    text: str,
    *,
    temperature: float = 0.8,
    trailing_pause_ms: int = 0,
    cancel_event: threading.Event,
) -> Iterator[bytes]:
    """Generate and yield 24 kHz mono signed-16-bit PCM chunks as T3 emits tokens."""
    sr = int(model.sr)
    t0 = time.perf_counter()
    first_chunk_ms: float | None = None
    chunks_sent = 0
    total_samples = 0

    try:
        with _MODEL_LOCK, torch.inference_mode():
            if cancel_event.is_set():
                return
            model.conds = _get_or_prepare_conds(model, wav_path)

            tokens: list[int] = []
            emitted_tokens = 0
            prev_tail: np.ndarray | None = None

            for tok_id in _iter_t3_tokens(model, text, temperature=temperature, cancel_event=cancel_event):
                tokens.append(tok_id)
                chunk_target = _CHUNK_SCHEDULE[min(chunks_sent, len(_CHUNK_SCHEDULE) - 1)]
                if len(tokens) < emitted_tokens + chunk_target + _LOOKAHEAD_TOKENS:
                    continue

                emit_end = emitted_tokens + chunk_target
                ctx_start = max(0, emitted_tokens - _CONTEXT_TOKENS)
                ctx_len = emitted_tokens - ctx_start
                window = tokens[ctx_start : emit_end + _LOOKAHEAD_TOKENS]
                wav = _decode_s3_window(model, window)

                start_sample = ctx_len * _SAMPLES_PER_TOKEN
                end_sample = (ctx_len + chunk_target) * _SAMPLES_PER_TOKEN
                seg_end = min(len(wav), end_sample + _CROSSFADE_SAMPLES)
                seg = wav[start_sample:seg_end]

                if prev_tail is None:
                    # First chunk: trim leading dead silence while preserving the crossfade tail.
                    active = np.flatnonzero(np.abs(seg) > _SILENCE_THRESHOLD)
                    if len(active) > 0:
                        lead_pad = int(sr * 0.025)
                        trim_start = max(0, int(active[0]) - lead_pad)
                        max_trim = max(0, len(seg) - _CROSSFADE_SAMPLES - 1)
                        seg = seg[min(trim_start, max_trim) :]
                    seg = _apply_fade_in(seg, sr)
                else:
                    seg = _crossfade(prev_tail, seg)

                if len(seg) > _CROSSFADE_SAMPLES:
                    out_seg = seg[:-_CROSSFADE_SAMPLES]
                    prev_tail = seg[-_CROSSFADE_SAMPLES:].copy()
                else:
                    out_seg = seg
                    prev_tail = None

                emitted_tokens = emit_end
                if len(out_seg) > 0:
                    if first_chunk_ms is None:
                        first_chunk_ms = (time.perf_counter() - t0) * 1000
                    chunks_sent += 1
                    total_samples += len(out_seg)
                    yield _float_to_pcm16(out_seg)

            if cancel_event.is_set() or not tokens:
                return

            # Final chunk: decode remaining tokens + S3GEN_SIL with left context
            ctx_start = max(0, emitted_tokens - _CONTEXT_TOKENS)
            ctx_len = emitted_tokens - ctx_start
            window = [*tokens[ctx_start:], S3GEN_SIL, S3GEN_SIL, S3GEN_SIL]
            wav = _decode_s3_window(model, window)
            seg = wav[ctx_len * _SAMPLES_PER_TOKEN :]

            if prev_tail is None:
                # Entire utterance fit in a single chunk: trim both leading and trailing silence.
                active = np.flatnonzero(np.abs(seg) > _SILENCE_THRESHOLD)
                if len(active) > 0:
                    lead_pad = int(sr * 0.025)
                    tail_pad = int(sr * 0.09)
                    start = max(0, int(active[0]) - lead_pad)
                    end = min(len(seg), int(active[-1]) + tail_pad)
                    seg = seg[start:end]
                seg = _apply_fade_in(seg, sr)
            else:
                seg = prev_tail if len(seg) == 0 else _crossfade(prev_tail, seg)
                # Trim trailing dead silence without cutting into the crossfade zone.
                active = np.flatnonzero(np.abs(seg) > _SILENCE_THRESHOLD)
                if len(active) > 0:
                    tail_pad = int(sr * 0.09)
                    min_end = min(len(seg), len(prev_tail))
                    end = max(min_end, min(len(seg), int(active[-1]) + tail_pad))
                    seg = seg[:end]

            seg = _apply_fade_out(seg, sr)
            if trailing_pause_ms > 0 and sr > 0:
                pad = np.zeros(int(sr * trailing_pause_ms / 1000), dtype=np.float32)
                seg = np.concatenate([seg, pad])

            if len(seg) > 0:
                if first_chunk_ms is None:
                    first_chunk_ms = (time.perf_counter() - t0) * 1000
                chunks_sent += 1
                total_samples += len(seg)
                yield _float_to_pcm16(seg)

            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.info(
                "Streamed voice=%s chars=%d tokens=%d chunks=%d audio=%.2fs ttfa=%.0fms total=%.0fms",
                wav_path.stem,
                len(text),
                len(tokens),
                chunks_sent,
                total_samples / float(sr),
                first_chunk_ms or elapsed_ms,
                elapsed_ms,
            )
    finally:
        _clear_request_cancel(cancel_event)


def _samples_to_wav_bytes(samples: np.ndarray, sample_rate: int, trailing_pause_ms: int = 0) -> bytes:
    arr = np.asarray(samples, dtype=np.float32).squeeze().copy()
    # Trim only true dead silence (< -50 dB) with a generous 90 ms tail pad so soft
    # trailing consonants ("-ng", "-s", "-th") are never clipped.
    if len(arr) > 0 and sample_rate > 0:
        active = np.flatnonzero(np.abs(arr) > _SILENCE_THRESHOLD)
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
    if device == "cuda" and torch.cuda.is_bf16_supported():
        model.t3.to(dtype=torch.bfloat16)
        _STATE["t3_dtype"] = torch.bfloat16
    else:
        _STATE["t3_dtype"] = torch.float32
    _STATE["model"] = model
    logger.info(
        "ChatterboxTurboTTS loaded in %.2fs (sr=%d, t3_dtype=%s)",
        time.perf_counter() - t0,
        model.sr,
        _STATE["t3_dtype"],
    )

    # Warm up first available NPC reference voice so CUDA kernels are compiled before line 1
    voices_dir: Path = _STATE["voices_dir"]
    voices = _list_voices(voices_dir)
    if voices:
        try:
            wav_path = _resolve_voice_file(voices_dir, voices[0])
            warmup_cancel = threading.Event()
            for _ in _stream_pcm_chunks(model, wav_path, "Ready.", cancel_event=warmup_cancel):
                pass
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
        "t3_dtype": str(_STATE["t3_dtype"]),
        "streaming": True,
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

    cancel_event = _begin_request_cancel()
    t0 = time.perf_counter()
    try:
        with _MODEL_LOCK, torch.inference_mode():
            model.conds = _get_or_prepare_conds(model, wav_path)
            samples = _synthesize_fast_samples(
                model,
                text,
                temperature=req.temperature,
                cancel_event=cancel_event,
            )
            if _STATE["device"] == "cuda":
                torch.cuda.synchronize()
    finally:
        _clear_request_cancel(cancel_event)

    elapsed_ms = (time.perf_counter() - t0) * 1000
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


@app.post("/synthesize-stream")
def synthesize_stream(req: SynthRequest) -> StreamingResponse:
    """Stream raw 24 kHz mono signed-16-bit PCM chunks as soon as T3 emits tokens."""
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
        temperature=req.temperature,
        trailing_pause_ms=req.trailing_pause_ms,
        cancel_event=cancel_event,
    )
    return StreamingResponse(
        pcm_stream,
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": str(int(model.sr)),
            "X-Channels": "1",
            "X-Sample-Width": "2",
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
