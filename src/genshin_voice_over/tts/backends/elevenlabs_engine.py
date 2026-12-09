"""Cloud neural TTS backend using the ElevenLabs streaming API (``eleven_v4_turbo``).

Streams raw 24 kHz mono signed-16-bit PCM directly into ``MiniAudioPlayer`` for
~150-250 ms TTFA without writing temp files, reads ``ELEVENLABS_API_KEY`` from
the environment or ``.env``, and automatically discovers custom/cloned voices on
the user's ElevenLabs account (e.g. an Instant Voice Clone named ``Paimon`` is
exposed as ``char/paimon`` so ``SpeakerVoiceRouter`` routes Paimon to it
automatically).
"""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Any

from genshin_voice_over.common import get_app_dir
from genshin_voice_over.tts.base import TextToSpeech, TTSConfig, TTSResult

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)

DEFAULT_ELEVENLABS_MODEL = "eleven_v4_turbo"
DEFAULT_ELEVENLABS_VOICE = "el_sarah"
ELEVENLABS_API_HOST = "api.elevenlabs.io"
ELEVENLABS_SAMPLE_RATE = 24000
_REQUEST_TIMEOUT_SECONDS = 30.0
_STREAM_READ_BYTES = 8192
_SLUG_RE = re.compile(r"[^a-z0-9]+")

# Permanent ElevenLabs premade voice IDs mapped to friendly, readable voice keys.
ELEVENLABS_PREMADE_VOICES: dict[str, str] = {
    # Female
    "el_jessica": "cgSgspJ2msm6clMCkdW9",  # Playful, bright, warm (young)
    "el_laura": "FGY2WhTYpPnrIDTdsKH5",  # Enthusiastic, quirky (young)
    "el_sarah": "EXAVITQu4vr4xnSDxMaL",  # Mature, reassuring, confident
    "el_bella": "hpp4J3VqNfWAUOO0d1Us",  # Professional, bright, warm
    "el_alice": "Xb7hH8MSUJpSbSDYk0k2",  # British, clear, engaging educator
    "el_matilda": "XrExE9yKIg1WjnnlVkGX",  # Knowledgeable, professional
    "el_lily": "pFZP5JQG7iQjIQuC4Bku",  # British, velvety actress
    # Male
    "el_liam": "TX3LPaxmHKxFdv7VOQHJ",  # Energetic youth
    "el_will": "bIHbv24MWmeRgasZH58o",  # Relaxed optimist (young)
    "el_harry": "SOYHLrjzK2X1ezoPC6cr",  # Fierce warrior (young)
    "el_charlie": "IKne3meq5aSn9XLyUdCD",  # Australian, deep, confident
    "el_callum": "N2lVS1w4EtoT3dr4eOWO",  # Husky trickster
    "el_adam": "pNInz6obpgDQGcFmaJgB",  # Dominant, firm
    "el_eric": "cjVigY5qzO86Huf0OWal",  # Smooth, trustworthy
    "el_chris": "iP95p4xoKVk53GoZ742B",  # Charming, down-to-earth
    "el_roger": "CwhRBWXzGAHq8TQ4Fs17",  # Laid-back, casual, resonant
    "el_daniel": "onwK4e9ZLuTAKqWW03F9",  # British, steady broadcaster
    "el_george": "JBFqnCBsd6RMkjVDRZzb",  # British, warm storyteller (elder)
    "el_brian": "nPczCjzI2devNBz1zQrb",  # Deep, resonant, comforting (elder)
    "el_bill": "pqHfZKP75CvOlQylNhV4",  # Wise, mature, balanced (elder)
    # Neutral
    "el_river": "SAz9YHcvj6GT2YYXdXww",  # Relaxed, neutral
}


def _read_key_from_dotenv(path: Path, env_name: str) -> str:
    if not path.is_file():
        return ""
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == env_name:
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    except OSError:
        return ""
    return ""


def load_elevenlabs_api_key() -> str:
    """Resolve ``ELEVENLABS_API_KEY`` from environment, app dir ``.env``, or repo ``.env``."""
    direct = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if direct:
        return direct
    repo_root = Path(__file__).resolve().parents[4]
    for candidate in (get_app_dir() / ".env", Path.cwd() / ".env", repo_root / ".env"):
        found = _read_key_from_dotenv(candidate, "ELEVENLABS_API_KEY")
        if found:
            return found
    return ""


def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int = ELEVENLABS_SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _character_slug(name: str) -> str:
    """Turn an ElevenLabs custom voice name (e.g. ``'Genshin - Paimon'``) into ``'paimon'``."""
    cleaned = name.strip().lower()
    if " - " in cleaned:
        cleaned = cleaned.rsplit(" - ", 1)[-1].strip()
    return _SLUG_RE.sub("", cleaned)


class ElevenLabsTTSEngine(TextToSpeech):
    """Streaming cloud neural TTS backend backed by ElevenLabs HTTP PCM streaming."""

    def __init__(self, *, api_key: str | None = None, model_id: str | None = None) -> None:
        self._explicit_api_key = api_key
        self._explicit_model_id = model_id
        self._api_key: str = ""
        self._model_id: str = DEFAULT_ELEVENLABS_MODEL
        self._config: TTSConfig | None = None
        self._voice_ids: dict[str, str] = {}
        self._voices: list[str] = []
        self._initialized = False

    @staticmethod
    def _custom_voices_cache_path() -> Path:
        return get_app_dir() / "elevenlabs-voices-cache.json"

    def _load_cached_custom_voices(self) -> dict[str, str]:
        path = self._custom_voices_cache_path()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {str(k): str(v) for k, v in raw.items() if isinstance(k, str) and isinstance(v, str) and v}

    def _save_cached_custom_voices(self, voices: dict[str, str]) -> None:
        if not voices:
            return
        path = self._custom_voices_cache_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(voices, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def _discover_account_voices(self) -> dict[str, str]:
        """Fetch custom/cloned voices as ``char/<slug>`` or ``fantasy/<slot> -> voice_id``.

        Retries once on transient errors and falls back to the local disk cache so a brief
        network hiccup on Start never drops ``char/paimon`` for the whole session.
        """
        req = urllib.request.Request(
            f"https://{ELEVENLABS_API_HOST}/v1/voices",
            headers={"xi-api-key": self._api_key, "Accept": "application/json"},
        )
        data: dict[str, Any] | None = None
        last_exc: Exception | None = None
        for _attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=15.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                last_exc = exc

        if data is None:
            cached = self._load_cached_custom_voices()
            if cached:
                logger.warning(
                    "ElevenLabs /v1/voices unreachable (%s); loaded %d cached custom voice(s).",
                    last_exc,
                    len(cached),
                )
            else:
                logger.debug("ElevenLabs /v1/voices discovery skipped (%s); using premade voice map.", last_exc)
            return cached

        discovered: dict[str, str] = {}
        for item in data.get("voices") or []:
            voice_id = str(item.get("voice_id") or "").strip()
            name = str(item.get("name") or "").strip()
            category = str(item.get("category") or "").strip().lower()
            if not voice_id or not name:
                continue
            if category in ("cloned", "generated", "professional"):
                if name.lower().startswith("fantasy - "):
                    slot = re.sub(r"[^a-z0-9_]+", "_", name[len("fantasy - ") :].strip().lower()).strip("_")
                    if slot:
                        discovered[f"fantasy/{slot}"] = voice_id
                else:
                    slug = _character_slug(name)
                    if slug:
                        discovered[f"char/{slug}"] = voice_id
        self._save_cached_custom_voices(discovered)
        return discovered

    def initialize(self, config: TTSConfig) -> bool:
        """Load API key, resolve model ID, and discover any cloned character voices."""
        key = (self._explicit_api_key or load_elevenlabs_api_key()).strip()
        if not key:
            raise RuntimeError(
                "ELEVENLABS_API_KEY not configured. Add ELEVENLABS_API_KEY=... to your .env "
                "or environment variables to use the ElevenLabs TTS backend."
            )
        self._api_key = key

        cfg_model = config.model_path.strip() if config.model_path else ""
        model_override = (
            self._explicit_model_id
            or (cfg_model if cfg_model.startswith("eleven_") else "")
            or os.environ.get("ELEVENLABS_MODEL", "").strip()
        )
        self._model_id = model_override or DEFAULT_ELEVENLABS_MODEL
        self._config = config

        voice_ids = dict(ELEVENLABS_PREMADE_VOICES)
        custom_voices = self._discover_account_voices()
        voice_ids.update(custom_voices)
        self._voice_ids = voice_ids
        self._voices = [*ELEVENLABS_PREMADE_VOICES.keys(), *sorted(custom_voices.keys())]
        self._initialized = True
        logger.info(
            "ElevenLabs TTS initialized (model=%s, premade=%d, custom=%d).",
            self._model_id,
            len(ELEVENLABS_PREMADE_VOICES),
            len(custom_voices),
        )
        return True

    def _resolve_voice_id(self, voice: str | None) -> tuple[str, str]:
        """Return ``(voice_key, elevenlabs_voice_id)`` for synthesis."""
        assert self._config is not None
        chosen = (voice or self._config.voice or DEFAULT_ELEVENLABS_VOICE).strip()
        if chosen in self._voice_ids:
            return chosen, self._voice_ids[chosen]
        lower = chosen.lower()
        if lower in self._voice_ids:
            return lower, self._voice_ids[lower]
        # Allow passing a raw 20-char ElevenLabs voice ID directly
        if len(chosen) >= 16 and chosen.isalnum():
            return chosen, chosen
        fallback = DEFAULT_ELEVENLABS_VOICE
        logger.warning("ElevenLabs voice '%s' not found; falling back to '%s'.", chosen, fallback)
        return fallback, ELEVENLABS_PREMADE_VOICES[fallback]

    def _build_payload(self, text: str, *, is_cloned: bool) -> bytes:
        settings: dict[str, Any] = (
            {"stability": 0.45, "similarity_boost": 0.85, "style": 0.20}
            if is_cloned
            else {"stability": 0.50, "similarity_boost": 0.75}
        )
        return json.dumps(
            {
                "text": text,
                "model_id": self._model_id,
                "voice_settings": settings,
            }
        ).encode("utf-8")

    def _stream_pcm(self, text: str, voice: str | None) -> Iterator[bytes]:
        voice_key, voice_id = self._resolve_voice_id(voice)
        payload = self._build_payload(text, is_cloned=voice_key.startswith(("char/", "fantasy/")))
        path = (
            f"/v1/text-to-speech/{urllib.parse.quote(voice_id, safe='')}/stream"
            f"?output_format=pcm_{ELEVENLABS_SAMPLE_RATE}"
        )
        conn = http.client.HTTPSConnection(ELEVENLABS_API_HOST, timeout=_REQUEST_TIMEOUT_SECONDS)
        try:
            conn.request(
                "POST",
                path,
                body=payload,
                headers={
                    "xi-api-key": self._api_key,
                    "Content-Type": "application/json",
                    "Accept": "application/octet-stream",
                },
            )
            resp = conn.getresponse()
            if resp.status != 200:
                detail = resp.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"ElevenLabs HTTP {resp.status}: {detail}")
            carry = b""
            while True:
                raw = resp.read1(_STREAM_READ_BYTES)
                if not raw:
                    break
                if carry:
                    raw = carry + raw
                    carry = b""
                if len(raw) % 2 == 1:
                    carry = raw[-1:]
                    raw = raw[:-1]
                if raw:
                    yield raw
        except Exception as exc:
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError(f"ElevenLabs streaming failed: {exc}") from exc
        finally:
            with contextlib.suppress(Exception):
                conn.close()

    def synthesize(self, text: str, voice: str | None = None) -> TTSResult:
        """Synthesize text into a single WAV ``TTSResult``."""
        if not text or not text.strip():
            raise ValueError("text must not be empty.")
        if not self._initialized or self._config is None:
            raise RuntimeError("ElevenLabs TTS engine is not initialized.")
        pcm = b"".join(self._stream_pcm(text.strip(), voice))
        wav_bytes = _pcm_to_wav(pcm, ELEVENLABS_SAMPLE_RATE)
        duration = len(pcm) / float(ELEVENLABS_SAMPLE_RATE * 2)
        return TTSResult(
            audio_data=wav_bytes,
            format="wav",
            duration=duration,
            sample_rate=ELEVENLABS_SAMPLE_RATE,
            text=text.strip(),
            is_final=True,
        )

    def synthesize_stream(self, text: str, voice: str | None = None) -> Iterator[TTSResult]:
        """Stream raw 24 kHz mono signed-16-bit PCM chunks from ElevenLabs."""
        if not text or not text.strip():
            raise ValueError("text must not be empty.")
        if not self._initialized or self._config is None:
            raise RuntimeError("ElevenLabs TTS engine is not initialized.")
        clean = text.strip()
        for chunk in self._stream_pcm(clean, voice):
            yield TTSResult(
                audio_data=chunk,
                format="pcm",
                sample_rate=ELEVENLABS_SAMPLE_RATE,
                text=clean,
                is_final=False,
            )

    def release(self) -> None:
        """Release client state."""
        self._config = None
        self._voice_ids = {}
        self._voices = []
        self._initialized = False
        logger.info("ElevenLabs TTS engine released.")

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def supports_streaming(self) -> bool:
        return True

    @property
    def available_voices(self) -> list[str]:
        return list(self._voices)
