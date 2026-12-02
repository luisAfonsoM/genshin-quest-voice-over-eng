"""Local zero-cost neural TTS implementation powered by Kokoro-82M (kokoro-onnx).

Runs 100% offline on ONNX Runtime (reusing the project's existing ``onnxruntime``
and ``numpy`` dependencies), supports low-latency sentence-chunked WAV streaming,
automatic US/UK English accent selection, and weighted voice blending
(e.g. ``"af_bella:0.6+bf_emma:0.4"``) for large World Quest NPC casts.
"""

from __future__ import annotations

import io
import logging
import os
import re
import urllib.request
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from genshin_voice_over.common import get_app_dir
from genshin_voice_over.tts.base import TextToSpeech, TTSConfig, TTSResult

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

logger = logging.getLogger(__name__)

KOKORO_MODEL_FILENAME = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILENAME = "voices-v1.0.bin"
DEFAULT_KOKORO_VOICE = "af_heart"

KOKORO_RELEASE_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
KOKORO_MODEL_URLS: dict[str, str] = {
    KOKORO_VOICES_FILENAME: f"{KOKORO_RELEASE_BASE}/{KOKORO_VOICES_FILENAME}",
    KOKORO_MODEL_FILENAME: f"{KOKORO_RELEASE_BASE}/{KOKORO_MODEL_FILENAME}",
}

# Split paragraphs on sentence boundaries (. ! ? or CJK equivalents followed by whitespace),
# keeping mid-sentence dramatic ellipses ("searched... and if you could") intact.
_SENTENCE_SPLIT_RE = re.compile(r"(?:(?<=[!?。！？])|(?<=\.\.\.)(?!\s+[a-z])|(?<=…)(?!\s+[a-z])|(?<=[^.]\.))\s+")

_LANG_PREFIX_MAP: dict[str, str] = {
    "af": "en-us",
    "am": "en-us",
    "bf": "en-gb",
    "bm": "en-gb",
    "ef": "es",
    "em": "es",
    "ff": "fr-fr",
    "hf": "hi",
    "hm": "hi",
    "if": "it",
    "im": "it",
    "jf": "ja",
    "jm": "ja",
    "pf": "pt-br",
    "pm": "pt-br",
    "zf": "cmn",
    "zm": "cmn",
}


def get_default_kokoro_model_dir() -> Path:
    """Return the default local directory for Kokoro ONNX model assets."""
    return get_app_dir() / "models" / "kokoro"


def resolve_kokoro_model_paths(model_path: str | Path | None = None) -> tuple[Path, Path]:
    """Resolve ``(onnx_path, voices_path)`` from an optional user path or default dir.

    Accepts either a directory containing ``kokoro-v1.0.onnx`` + ``voices-v1.0.bin``
    or a direct path to an ``.onnx`` file (resolving ``voices-v1.0.bin`` next to it).
    """
    if not model_path:
        base_dir = get_default_kokoro_model_dir()
        return base_dir / KOKORO_MODEL_FILENAME, base_dir / KOKORO_VOICES_FILENAME

    path = Path(model_path).expanduser()
    if path.suffix.lower() == ".onnx":
        return path, path.parent / KOKORO_VOICES_FILENAME
    return path / KOKORO_MODEL_FILENAME, path / KOKORO_VOICES_FILENAME


def kokoro_models_present(model_path: str | Path | None = None) -> bool:
    """Return True if both Kokoro model files exist on disk."""
    onnx_path, voices_path = resolve_kokoro_model_paths(model_path)
    return onnx_path.is_file() and voices_path.is_file()


def download_kokoro_models(
    target_dir: Path | None = None,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> tuple[Path, Path]:
    """Download official Kokoro v1.0 ONNX model and voice pack atomically.

    Args:
        target_dir: Destination folder; defaults to ``~/.genshin-quest-voice-over/models/kokoro``.
        progress_cb: Optional ``(filename, downloaded_bytes, total_bytes)`` callback.

    Returns:
        Tuple of ``(onnx_path, voices_path)``.
    """
    dest_dir = target_dir or get_default_kokoro_model_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)

    for filename, url in KOKORO_MODEL_URLS.items():
        dest = dest_dir / filename
        if dest.is_file() and dest.stat().st_size > 0:
            logger.info("Kokoro asset already present: %s", dest)
            continue

        tmp = dest.with_name(f"{filename}.{os.getpid()}.tmp")
        logger.info("Downloading Kokoro asset %s from %s...", filename, url)
        req = urllib.request.Request(url, headers={"User-Agent": "genshin-quest-voice-over"})
        downloaded = 0
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(filename, downloaded, total)
            os.replace(tmp, dest)
            logger.info("Downloaded Kokoro asset: %s (%d bytes)", dest, downloaded)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise

    return dest_dir / KOKORO_MODEL_FILENAME, dest_dir / KOKORO_VOICES_FILENAME


def parse_voice_spec(spec: str) -> list[tuple[str, float]]:
    """Parse a single voice or weighted blend string into normalized ``(voice, weight)`` pairs.

    Examples:
        ``"af_heart"`` -> ``[("af_heart", 1.0)]``
        ``"af_bella:0.6+bf_emma:0.4"`` -> ``[("af_bella", 0.6), ("bf_emma", 0.4)]``
        ``"af_bella+bf_emma"`` -> ``[("af_bella", 0.5), ("bf_emma", 0.5)]``
    """
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Voice specification must not be empty.")

    raw_parts: list[tuple[str, float]] = []
    for item in cleaned.split("+"):
        token = item.strip()
        if not token:
            continue
        if ":" in token:
            name_part, weight_part = token.split(":", 1)
            name = name_part.strip()
            try:
                weight = float(weight_part.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid voice blend weight in '{spec}'.") from exc
        else:
            name = token
            weight = 1.0
        if not name:
            raise ValueError(f"Missing voice name in '{spec}'.")
        if weight <= 0:
            raise ValueError(f"Voice blend weight must be > 0 in '{spec}'.")
        raw_parts.append((name, weight))

    if not raw_parts:
        raise ValueError("Voice specification must not be empty.")

    total = sum(w for _, w in raw_parts)
    return [(name, w / total) for name, w in raw_parts]


def kokoro_lang_for_voice(voice_name: str) -> str:
    """Map a Kokoro voice ID prefix (e.g. ``af_heart``, ``bf_emma``) to its phonemizer lang code."""
    prefix = voice_name.strip().lower().partition("_")[0]
    return _LANG_PREFIX_MAP.get(prefix, "en-us")


# Minimum character target per streaming chunk so chunk N always plays longer (~2s+)
# than chunk N+1 takes to synthesize (~300-500ms), preventing mid-paragraph stalls.
_MIN_STREAM_CHUNK_CHARS = 70

# Gentle fade-in/out (5 ms) and natural inter-chunk pause (120 ms) to avoid abrupt cuts
_FADE_MS = 5
_INTER_CHUNK_PAUSE_MS = 120


def split_sentences(text: str, *, min_chunk_chars: int = _MIN_STREAM_CHUNK_CHARS) -> list[str]:
    """Split a paragraph into speakable chunks sized to prevent mid-paragraph buffer underruns."""
    stripped = text.strip()
    if not stripped:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(stripped) if p.strip()]
    if len(parts) <= 1:
        return parts or [stripped]

    # Merge short consecutive sentences so the first chunk has enough audio duration
    # (~2+ seconds) to keep playback smooth while the next chunk synthesizes.
    merged: list[str] = []
    for part in parts:
        if merged and (len(merged[-1]) < min_chunk_chars or len(part) < 15):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _samples_to_wav_bytes(
    samples: np.ndarray,
    sample_rate: int,
    volume: float = 1.0,
    *,
    trailing_pause_ms: int = 0,
) -> bytes:
    """Convert float32 mono samples in ``[-1.0, 1.0]`` into 16-bit PCM WAV bytes."""
    arr = np.asarray(samples, dtype=np.float32).copy()
    if volume != 1.0:
        arr *= float(volume)
    # Apply short linear fade at both ends to prevent clicks/abrupt edges between chunks
    fade_samples = min(len(arr) // 4, int(sample_rate * _FADE_MS / 1000))
    if fade_samples > 1:
        ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        arr[:fade_samples] *= ramp
        arr[-fade_samples:] *= ramp[::-1]
    if trailing_pause_ms > 0 and sample_rate > 0:
        pad = np.zeros(int(sample_rate * trailing_pause_ms / 1000), dtype=np.float32)
        arr = np.concatenate([arr, pad])
    pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())
    return buffer.getvalue()


class KokoroTTSEngine(TextToSpeech):
    """Offline neural TTS engine powered by ``kokoro-onnx``.

    Lifecycle: ``initialize()`` -> ``synthesize()`` / ``synthesize_stream()`` -> ``release()``.
    """

    def __init__(self) -> None:
        self._kokoro: Any = None
        self._config: TTSConfig | None = None
        self._voices: list[str] = []
        self._voice_set: set[str] = set()
        self._initialized = False

    def initialize(self, config: TTSConfig) -> bool:
        """Load the Kokoro ONNX model and voice embeddings.

        Args:
            config: TTS configuration. ``model_path`` may point to a directory containing
                ``kokoro-v1.0.onnx`` & ``voices-v1.0.bin``, a direct ``.onnx`` path, or
                be omitted/default to ``~/.genshin-quest-voice-over/models/kokoro``.

        Returns:
            True when initialized successfully.

        Raises:
            RuntimeError: ``kokoro-onnx`` is not installed or model loading fails.
            FileNotFoundError: Required model files are missing.
        """
        try:
            from kokoro_onnx import Kokoro  # pyrefly: ignore=missing-import
        except ImportError as exc:
            raise RuntimeError(
                "kokoro-onnx is not installed. Run `uv sync --extra tts-kokoro` to enable Kokoro TTS."
            ) from exc

        onnx_path, voices_path = resolve_kokoro_model_paths(config.model_path)
        if not onnx_path.is_file() or not voices_path.is_file():
            missing = [str(p) for p in (onnx_path, voices_path) if not p.is_file()]
            raise FileNotFoundError(
                f"Kokoro model files not found: {', '.join(missing)}. "
                "Click 'Download Models' in the GUI or run download_kokoro_models()."
            )

        try:
            kokoro = Kokoro(str(onnx_path), str(voices_path))
            voices = list(kokoro.get_voices())
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize Kokoro TTS engine: {exc}") from exc

        self._kokoro = kokoro
        self._config = config
        self._voices = voices
        self._voice_set = set(voices)
        self._initialized = True
        logger.info("Kokoro TTS engine initialized (%d voices, model=%s).", len(voices), onnx_path.name)
        return True

    def _resolve_voice_arg(self, voice: str | None) -> tuple[str | np.ndarray, str]:
        """Resolve a voice name or weighted blend into ``(voice_or_style, lang)``."""
        assert self._config is not None
        assert self._kokoro is not None

        spec = (voice or self._config.voice or DEFAULT_KOKORO_VOICE).strip()
        try:
            parts = parse_voice_spec(spec)
        except ValueError:
            parts = [(DEFAULT_KOKORO_VOICE, 1.0)]

        valid_parts = [(name, weight) for name, weight in parts if name in self._voice_set]
        if not valid_parts:
            fallback = DEFAULT_KOKORO_VOICE if DEFAULT_KOKORO_VOICE in self._voice_set else self._voices[0]
            logger.warning("Kokoro voice '%s' not found in voice pack; falling back to '%s'.", spec, fallback)
            return fallback, kokoro_lang_for_voice(fallback)

        primary_name = valid_parts[0][0]
        lang = kokoro_lang_for_voice(primary_name)
        if len(valid_parts) == 1:
            return primary_name, lang

        total_weight = sum(w for _, w in valid_parts)
        blended: np.ndarray | None = None
        for name, weight in valid_parts:
            style = np.asarray(self._kokoro.get_voice_style(name), dtype=np.float32)
            weighted = style * (weight / total_weight)
            blended = weighted if blended is None else (blended + weighted)
        assert blended is not None
        return blended, lang

    def _synth_piece(self, text: str, voice: str | None, *, is_final: bool) -> TTSResult:
        assert self._config is not None
        assert self._kokoro is not None
        voice_arg, lang = self._resolve_voice_arg(voice)
        try:
            samples, sample_rate = self._kokoro.create(
                text,
                voice=voice_arg,
                speed=self._config.rate,
                lang=lang,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to synthesize text with Kokoro TTS: {exc}") from exc

        trailing_pause_ms = 0 if is_final else _INTER_CHUNK_PAUSE_MS
        wav_bytes = _samples_to_wav_bytes(
            samples,
            int(sample_rate),
            volume=self._config.volume,
            trailing_pause_ms=trailing_pause_ms,
        )
        duration = (len(samples) / float(sample_rate) if sample_rate > 0 else 0.0) + (trailing_pause_ms / 1000.0)
        return TTSResult(
            audio_data=wav_bytes,
            format="wav",
            duration=duration,
            sample_rate=int(sample_rate),
            text=text,
            is_final=is_final,
        )

    def synthesize(self, text: str, voice: str | None = None) -> TTSResult:
        """Synthesize the full text into a single WAV ``TTSResult``."""
        if not text or not text.strip():
            raise ValueError("text must not be empty.")
        if not self._initialized or self._config is None or self._kokoro is None:
            raise RuntimeError("Kokoro TTS engine is not initialized.")
        return self._synth_piece(text.strip(), voice, is_final=True)

    def synthesize_stream(self, text: str, voice: str | None = None) -> Iterator[TTSResult]:
        """Synthesize text sentence-by-sentence, yielding WAV chunks for low-latency playback."""
        if not text or not text.strip():
            raise ValueError("text must not be empty.")
        if not self._initialized or self._config is None or self._kokoro is None:
            raise RuntimeError("Kokoro TTS engine is not initialized.")

        sentences = split_sentences(text)
        last_idx = len(sentences) - 1
        for idx, sentence in enumerate(sentences):
            yield self._synth_piece(sentence, voice, is_final=(idx == last_idx))

    def release(self) -> None:
        """Release the loaded ONNX session and voice table."""
        self._kokoro = None
        self._config = None
        self._voices = []
        self._voice_set = set()
        self._initialized = False
        logger.info("Kokoro TTS engine released.")

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def supports_streaming(self) -> bool:
        return True

    @property
    def available_voices(self) -> list[str]:
        return list(self._voices)
