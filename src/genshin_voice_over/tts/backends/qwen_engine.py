"""Local GPU neural TTS client talking to the isolated Qwen3-TTS sidecar.

Runs ``scripts/qwen_tts_server.py`` inside ``~/.genshin-quest-voice-over/qwen-tts-venv``
using ``faster-qwen3-tts`` (CUDA-graph accelerated Qwen3-TTS-12Hz-1.7B-Base) on
``127.0.0.1:8124`` so PyTorch / ``transformers==5.15.1`` never conflict with the
main Python 3.12 ONNX environment or the Chatterbox Python 3.11 environment.

Reuses the shared zero-shot reference voice pack in
``~/.genshin-quest-voice-over/voices/chatterbox`` (including exact named-character
clips under ``characters/``). Placing a matching ``<voice>.txt`` transcript next to
a ``<voice>.wav`` automatically enables full ICL voice cloning for that voice.
"""

from __future__ import annotations

import atexit
import contextlib
import http.client
import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

from genshin_voice_over.common import get_app_dir
from genshin_voice_over.tts.backends.chatterbox_engine import (
    DEFAULT_CHATTERBOX_VOICE,
    get_chatterbox_characters_dir,
    get_chatterbox_voices_dir,
    list_all_local_chatterbox_voices,
    split_chatterbox_chunks,
)
from genshin_voice_over.tts.base import TextToSpeech, TTSConfig, TTSResult

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)

DEFAULT_QWEN_PORT = 8124
DEFAULT_QWEN_VOICE = DEFAULT_CHATTERBOX_VOICE
_STARTUP_TIMEOUT_SECONDS = 120.0
_REQUEST_TIMEOUT_SECONDS = 45.0
_STREAM_READ_BYTES = 16384
_INTER_CHUNK_PAUSE_MS = 90

_SIDECAR_LOCK = threading.Lock()
_SIDECAR_PROC: subprocess.Popen[bytes] | None = None
_ATEXIT_REGISTERED = False


def get_qwen_venv_python() -> Path:
    """Return the Python executable path for the isolated Qwen3-TTS venv."""
    env_override = os.environ.get("QWEN_TTS_PYTHON", "").strip()
    if env_override:
        return Path(env_override)
    base = get_app_dir() / "qwen-tts-venv"
    if sys.platform == "win32":
        return base / "Scripts" / "python.exe"
    return base / "bin" / "python"


def get_qwen_voices_dir() -> Path:
    """Return the shared folder storing ``*.wav`` reference voice clips."""
    return get_chatterbox_voices_dir()


def get_qwen_server_script() -> Path:
    """Locate ``scripts/qwen_tts_server.py`` relative to the repository root."""
    repo_root = Path(__file__).resolve().parents[4]
    return repo_root / "scripts" / "qwen_tts_server.py"


def _shutdown_qwen_sidecar() -> None:
    """Terminate the managed Qwen3-TTS sidecar process on main process exit."""
    global _SIDECAR_PROC  # noqa: PLW0603 - process-wide sidecar handle
    with _SIDECAR_LOCK:
        proc = _SIDECAR_PROC
        _SIDECAR_PROC = None
    if proc is not None and proc.poll() is None:
        logger.info("Shutting down Qwen3-TTS sidecar (pid=%d).", proc.pid)
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def _check_health(base_url: str, timeout: float = 1.5) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=timeout) as resp:
            if resp.status == 200:
                data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
                return data
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    return None


def _ensure_sidecar_running(
    base_url: str,
    port: int,
    voices_dir: Path,
) -> dict[str, Any]:
    """Ensure the localhost Qwen3-TTS sidecar is running and healthy."""
    global _SIDECAR_PROC, _ATEXIT_REGISTERED  # noqa: PLW0603

    health = _check_health(base_url)
    if health is not None:
        return health

    with _SIDECAR_LOCK:
        health = _check_health(base_url)
        if health is not None:
            return health

        py_exe = get_qwen_venv_python()
        script = get_qwen_server_script()
        if not py_exe.is_file():
            raise RuntimeError(
                f"Isolated Qwen3-TTS Python environment not found at {py_exe}. "
                "Set QWEN_TTS_PYTHON or install ~/.genshin-quest-voice-over/qwen-tts-venv first."
            )
        if not script.is_file():
            raise RuntimeError(f"Qwen3-TTS sidecar script not found at {script}.")

        voices_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(py_exe),
            str(script),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--voices-dir",
            str(voices_dir),
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        logger.info("Launching Qwen3-TTS sidecar on %s (voices=%s)...", base_url, voices_dir)
        _SIDECAR_PROC = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        if not _ATEXIT_REGISTERED:
            atexit.register(_shutdown_qwen_sidecar)
            _ATEXIT_REGISTERED = True

    deadline = time.monotonic() + _STARTUP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        health = _check_health(base_url, timeout=1.5)
        if health is not None:
            logger.info(
                "Qwen3-TTS sidecar ready (model=%s, device=%s, voices=%d).",
                health.get("model"),
                health.get("device"),
                len(health.get("voices", [])),
            )
            return health
        with _SIDECAR_LOCK:
            proc = _SIDECAR_PROC
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Qwen3-TTS sidecar exited unexpectedly with code {proc.returncode}.")
        time.sleep(0.5)

    raise RuntimeError(f"Timed out waiting for Qwen3-TTS sidecar at {base_url} after {_STARTUP_TIMEOUT_SECONDS:.0f}s.")


class QwenTTSEngine(TextToSpeech):
    """Local GPU neural TTS backend using the Qwen3-TTS CUDA-graph localhost sidecar."""

    def __init__(self, port: int = DEFAULT_QWEN_PORT) -> None:
        self._port = port
        self._base_url = f"http://127.0.0.1:{port}"
        self._config: TTSConfig | None = None
        self._voices_dir: Path = get_qwen_voices_dir()
        self._voices: list[str] = []
        self._sample_rate: int = 24000
        self._server_streaming: bool = False
        self._initialized = False

    def initialize(self, config: TTSConfig) -> bool:
        """Connect to (or auto-launch) the localhost Qwen3-TTS sidecar."""
        voices_dir = Path(config.model_path).expanduser() if config.model_path else get_qwen_voices_dir()
        if not list_all_local_chatterbox_voices(voices_dir):
            raise FileNotFoundError(
                f"No reference .wav voice clips found in {voices_dir}. Place 6-15s .wav files in that folder first."
            )
        get_chatterbox_characters_dir(voices_dir).mkdir(parents=True, exist_ok=True)

        health = _ensure_sidecar_running(self._base_url, self._port, voices_dir)
        self._voices_dir = voices_dir
        self._config = config
        self._voices = list(health.get("voices") or list_all_local_chatterbox_voices(voices_dir))
        self._sample_rate = int(health.get("sample_rate") or 24000)
        self._server_streaming = bool(health.get("streaming", False))
        self._initialized = True
        logger.info(
            "Qwen3-TTS engine initialized (%d voices, streaming=%s, url=%s).",
            len(self._voices),
            self._server_streaming,
            self._base_url,
        )
        return True

    def _resolve_voice(self, voice: str | None) -> str:
        assert self._config is not None
        chosen = (voice or self._config.voice or DEFAULT_QWEN_VOICE).strip()
        if chosen not in self._voices and self._voices:
            fallback = DEFAULT_QWEN_VOICE if DEFAULT_QWEN_VOICE in self._voices else self._voices[0]
            logger.warning("Qwen voice '%s' not found; falling back to '%s'.", chosen, fallback)
            chosen = fallback
        return chosen

    def _synth_piece(
        self,
        text: str,
        voice: str | None,
        *,
        is_final: bool,
        trailing_pause_ms: int | None = None,
    ) -> TTSResult:
        chosen = self._resolve_voice(voice)
        pause_ms = 0 if is_final else (_INTER_CHUNK_PAUSE_MS if trailing_pause_ms is None else trailing_pause_ms)
        payload = json.dumps(
            {
                "text": text,
                "voice": chosen,
                "language": "English",
                "temperature": 0.65,
                "top_p": 0.85,
                "trailing_pause_ms": pause_ms,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/synthesize",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=_REQUEST_TIMEOUT_SECONDS) as resp:
                wav_bytes = resp.read()
                sr = int(resp.headers.get("X-Sample-Rate") or self._sample_rate)
                dur = float(resp.headers.get("X-Duration") or 0.0)
        except Exception as exc:
            raise RuntimeError(f"Qwen3-TTS sidecar synthesis failed: {exc}") from exc

        return TTSResult(
            audio_data=wav_bytes,
            format="wav",
            duration=dur,
            sample_rate=sr,
            text=text,
            is_final=is_final,
        )

    def _stream_piece(
        self,
        text: str,
        voice: str | None,
        *,
        is_final: bool,
        trailing_pause_ms: int | None = None,
    ) -> Iterator[TTSResult]:
        chosen = self._resolve_voice(voice)
        pause_ms = 0 if is_final else (_INTER_CHUNK_PAUSE_MS if trailing_pause_ms is None else trailing_pause_ms)
        payload = json.dumps(
            {
                "text": text,
                "voice": chosen,
                "language": "English",
                "temperature": 0.65,
                "top_p": 0.85,
                "trailing_pause_ms": pause_ms,
            }
        ).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", self._port, timeout=_REQUEST_TIMEOUT_SECONDS)
        try:
            conn.request(
                "POST",
                "/synthesize-stream",
                body=payload,
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            if resp.status != 200:
                detail = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {resp.status}: {detail}")
            sr = int(resp.getheader("X-Sample-Rate") or self._sample_rate)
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
                    yield TTSResult(
                        audio_data=raw,
                        format="pcm",
                        sample_rate=sr,
                        text=text,
                        is_final=False,
                    )
        except Exception as exc:
            raise RuntimeError(f"Qwen3-TTS sidecar streaming failed: {exc}") from exc
        finally:
            with contextlib.suppress(Exception):
                conn.close()

    def synthesize(self, text: str, voice: str | None = None) -> TTSResult:
        """Synthesize text into a single WAV ``TTSResult`` via the sidecar."""
        if not text or not text.strip():
            raise ValueError("text must not be empty.")
        if not self._initialized or self._config is None:
            raise RuntimeError("Qwen3-TTS engine is not initialized.")
        return self._synth_piece(text.strip(), voice, is_final=True)

    def synthesize_stream(self, text: str, voice: str | None = None) -> Iterator[TTSResult]:
        """Stream synthesized PCM chunks (or WAV sentences if sidecar lacks streaming)."""
        if not text or not text.strip():
            raise ValueError("text must not be empty.")
        if not self._initialized or self._config is None:
            raise RuntimeError("Qwen3-TTS engine is not initialized.")

        chunks = split_chatterbox_chunks(text)
        last_idx = len(chunks) - 1
        for idx, (sentence, pause_ms) in enumerate(chunks):
            if self._server_streaming:
                yield from self._stream_piece(
                    sentence,
                    voice,
                    is_final=(idx == last_idx),
                    trailing_pause_ms=pause_ms,
                )
            else:
                yield self._synth_piece(sentence, voice, is_final=(idx == last_idx), trailing_pause_ms=pause_ms)

    def release(self) -> None:
        """Release client state (keeps the local sidecar warm until process exit)."""
        self._config = None
        self._voices = []
        self._server_streaming = False
        self._initialized = False
        logger.info("Qwen3-TTS engine released (sidecar kept warm until exit).")

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def supports_streaming(self) -> bool:
        return True

    @property
    def available_voices(self) -> list[str]:
        return list(self._voices)
