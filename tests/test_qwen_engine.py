"""Unit tests for QwenTTSEngine streaming, sidecar discovery, and voice routing."""

from __future__ import annotations

import http.server
import json
import threading
import time
from typing import TYPE_CHECKING

import pytest

from genshin_voice_over.app import voice_map_store
from genshin_voice_over.app.voice_router import SpeakerVoiceRouter, curated_voices_for_language
from genshin_voice_over.tts.backends.qwen_engine import QwenTTSEngine
from genshin_voice_over.tts.base import TTSConfig

if TYPE_CHECKING:
    from pathlib import Path


def test_qwen_initialize_missing_voices_raises(tmp_path: Path) -> None:
    eng = QwenTTSEngine(port=8199)
    with pytest.raises(FileNotFoundError, match=r"No reference \.wav"):
        eng.initialize(TTSConfig(voice="female_heart", offline=True, model_path=str(tmp_path)))


def test_qwen_voice_router_shares_voice_clone_pool_and_exact_characters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(voice_map_store, "get_voice_map_path", lambda: tmp_path / "voice-map.json")
    available = ["female_adult_warm_ex04", "male_adult_calm_ex01", "char/paimon"]
    router = SpeakerVoiceRouter(
        "female_adult_warm_ex04",
        available,
        enabled=True,
        backend="qwen",
        vision_casting=False,
    )
    assert "char/paimon" not in router.pool
    assert router.resolve("Paimon").voice == "char/paimon"
    # OCR 1-char typos on glowing speaker banner still match Paimon without polluting voice-map.json
    assert router.resolve("Raimon").voice == "char/paimon"
    assert router.resolve("Palmon").voice == "char/paimon"
    assert router.resolve("IPaimon").voice == "char/paimon"
    assert router.resolve("Monsieur Os").voice == "male_adult_calm_ex01"
    assert router.resolve("OMonsieur Os").voice == "male_adult_calm_ex01"
    assert router.resolve("FMonsieur Os").voice == "male_adult_calm_ex01"
    assert router.resolve("IMonsieur Os").voice == "male_adult_calm_ex01"
    assert voice_map_store.load_voice_map("qwen") == {
        "Paimon": "char/paimon",
        "Monsieur Os": "male_adult_calm_ex01",
    }
    assert len(curated_voices_for_language("female_adult_warm_ex04", backend="qwen")) >= 1


def test_qwen_engine_streams_chunked_pcm_incrementally(tmp_path: Path) -> None:
    (tmp_path / "female_adult_calm_3729.wav").write_bytes(b"RIFF")

    chunk1 = b"\x03\x00" * 1200
    chunk2 = b"\x04\x00" * 1200

    class _MockQwenSidecar(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps(
                    {
                        "status": "ok",
                        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                        "device": "cuda",
                        "streaming": True,
                        "sample_rate": 24000,
                        "voices": ["female_adult_calm_3729"],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            _ = self.rfile.read(length)
            if self.path == "/synthesize-stream":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("X-Sample-Rate", "24000")
                self.end_headers()
                part_a = chunk1[:-1]
                part_b = chunk1[-1:] + chunk2
                for part in (part_a, part_b):
                    self.wfile.write(f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n")
                    self.wfile.flush()
                    time.sleep(0.03)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, _format: str, *_args: object) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _MockQwenSidecar)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    engine = QwenTTSEngine(port=port)
    try:
        assert engine.initialize(TTSConfig(voice="female_adult_calm_3729", offline=True, model_path=str(tmp_path)))
        results = list(engine.synthesize_stream("Hello Traveler."))
        assert len(results) >= 2
        assert all(r.format == "pcm" and r.sample_rate == 24000 for r in results)
        assert all(len(r.audio_data) % 2 == 0 for r in results)
        assert b"".join(r.audio_data for r in results) == chunk1 + chunk2
    finally:
        engine.release()
        srv.shutdown()
        srv.server_close()
