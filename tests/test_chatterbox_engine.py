"""Unit tests for ChatterboxTTSEngine helpers, gender routing, and GUI integration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from genshin_voice_over.app import character_caster, speaker_gender, voice_map_store
from genshin_voice_over.app.speaker_gender import SpeakerGender
from genshin_voice_over.app.voice_router import SpeakerVoiceRouter, curated_voices_for_language
from genshin_voice_over.tts.backends.chatterbox_engine import (
    ChatterboxTTSEngine,
    infer_chatterbox_voice_gender,
    list_local_chatterbox_voices,
    split_chatterbox_chunks,
)
from genshin_voice_over.tts.base import TTSConfig

if TYPE_CHECKING:
    from pathlib import Path


def test_infer_chatterbox_voice_gender_and_local_listing(tmp_path: Path) -> None:
    (tmp_path / "female_heart.wav").write_bytes(b"RIFF")
    (tmp_path / "male_adam.wav").write_bytes(b"RIFF")
    (tmp_path / "_ignored.wav").write_bytes(b"RIFF")
    (tmp_path / "readme.txt").write_text("hi", encoding="utf-8")

    assert list_local_chatterbox_voices(tmp_path) == ["female_heart", "male_adam"]
    assert infer_chatterbox_voice_gender("female_heart") is SpeakerGender.FEMALE
    assert infer_chatterbox_voice_gender("male_george_uk") is SpeakerGender.MALE
    assert infer_chatterbox_voice_gender("custom_narrator") is None


def test_chatterbox_initialize_missing_voices_raises(tmp_path: Path) -> None:
    eng = ChatterboxTTSEngine()
    with pytest.raises(FileNotFoundError):
        eng.initialize(TTSConfig(voice="female_heart", offline=True, model_path=str(tmp_path)))


def test_voice_router_chatterbox_gender_matching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(voice_map_store, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(speaker_gender, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(character_caster, "get_app_dir", lambda: tmp_path)

    available = ["female_heart", "female_bella", "female_emma_uk", "male_adam", "male_george_uk"]
    router = SpeakerVoiceRouter("female_heart", available, enabled=True, backend="chatterbox")
    assert "female_heart" not in router.pool

    katheryne = router.resolve("Katheryne")
    arthur = router.resolve("Arthur")
    assert katheryne.voice.startswith("female_")
    assert arthur.voice.startswith("male_")

    # Saved under 'chatterbox' backend without touching 'kokoro' or 'edge'
    assert voice_map_store.load_voice_map("chatterbox") == {
        "Katheryne": katheryne.voice,
        "Arthur": arthur.voice,
    }
    assert voice_map_store.load_voice_map("kokoro") == {}

    choices = curated_voices_for_language("female_heart", backend="chatterbox")
    assert len(choices) >= 1


def test_split_chatterbox_chunks_clause_splitting_for_fast_first_audio() -> None:
    # Single sentences — even long ones with commas or ", and" — stay intact as one continuous take
    vocative_line = (
        "Since you can see these things, Kindred, that means that some fragment "
        "of the Sebastos's will and memory remains in this underwater symphony."
    )
    assert split_chatterbox_chunks(vocative_line) == [(vocative_line, 0)]

    long_single = (
        "That is the barrier separating the inner and outer parts of the capital, "
        "and the Symphony weaved by the Sebastos and the musicians which covered all of "
        "Remuria passed through the Initium Iani and its golden waterways."
    )
    assert split_chatterbox_chunks(long_single) == [(long_single, 0)]

    # Short sentence stays intact
    short_chunks = split_chatterbox_chunks("Wanna play a game with me?")
    assert short_chunks == [("Wanna play a game with me?", 0)]

    # Mid-sentence dramatic ellipsis ("... and") stays intact as one continuous sentence
    ellipsis_line = (
        "Long millennia have I searched... and if you could touch some more of these "
        "memories, perhaps I may find the answers I have sought all this time..."
    )
    assert split_chatterbox_chunks(ellipsis_line) == [(ellipsis_line, 0)]

    # Multi-sentence paragraph with a >=55-char opening sentence splits cleanly on sentence boundary
    two_long = (
        'In that way, to master the "Symphony" is to master "fate"... '
        "This is the secret that the Great Golden Bee Sybilla imparted."
    )
    two_chunks = split_chatterbox_chunks(two_long)
    assert len(two_chunks) == 2
    assert two_chunks[0][0] == 'In that way, to master the "Symphony" is to master "fate"...'
    assert two_chunks[1][0].startswith("This is the secret")


def test_exact_named_character_voice_matching_and_pool_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from genshin_voice_over.tts.backends.chatterbox_engine import (
        list_all_local_chatterbox_voices,
        list_local_chatterbox_character_voices,
    )

    monkeypatch.setattr(voice_map_store, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(speaker_gender, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(character_caster, "get_app_dir", lambda: tmp_path)

    (tmp_path / "female_adult_warm_ex04.wav").write_bytes(b"RIFF")
    (tmp_path / "male_adult_calm_ex01.wav").write_bytes(b"RIFF")
    chars_dir = tmp_path / "characters"
    chars_dir.mkdir()
    (chars_dir / "paimon.wav").write_bytes(b"RIFF")
    (chars_dir / "Monsieur Os.wav").write_bytes(b"RIFF")

    assert list_local_chatterbox_character_voices(tmp_path) == ["char/Monsieur Os", "char/paimon"]
    all_voices = list_all_local_chatterbox_voices(tmp_path)
    assert "char/paimon" in all_voices

    router = SpeakerVoiceRouter(
        "female_adult_warm_ex04",
        all_voices,
        enabled=True,
        backend="chatterbox",
        vision_casting=False,
    )
    # Exact character clips must NOT leak into the generic NPC pool
    assert "char/paimon" not in router.pool
    assert "char/Monsieur Os" not in router.pool

    # Paimon and Monsieur Os match their exact clips automatically
    assert router.resolve("Paimon").voice == "char/paimon"
    assert router.resolve("Monsieur Os").voice == "char/Monsieur Os"
    # Random NPC still gets a generic NPC voice, never Paimon's clip
    assert router.resolve("Random Guard").voice == "male_adult_calm_ex01"


def test_chatterbox_engine_streams_chunked_pcm_incrementally(tmp_path: Path) -> None:
    import http.server
    import json
    import threading
    import time

    (tmp_path / "female_heart.wav").write_bytes(b"RIFF")

    chunk1 = b"\x01\x00" * 1200  # 50 ms @ 24 kHz mono
    chunk2 = b"\x02\x00" * 1200

    class _MockSidecar(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps(
                    {
                        "status": "ok",
                        "model": "chatterbox-turbo",
                        "device": "cuda",
                        "streaming": True,
                        "sample_rate": 24000,
                        "voices": ["female_heart"],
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
                # Split across an odd byte boundary to test 2-byte sample alignment carry
                part_a = chunk1[:-1]
                part_b = chunk1[-1:] + chunk2
                for part in (part_a, part_b):
                    self.wfile.write(f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n")
                    self.wfile.flush()
                    time.sleep(0.05)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, _format: str, *_args: object) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _MockSidecar)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    engine = ChatterboxTTSEngine(port=port)
    try:
        assert engine.initialize(TTSConfig(voice="female_heart", offline=True, model_path=str(tmp_path)))
        results = list(engine.synthesize_stream("Hello world."))
        assert len(results) >= 2
        assert all(r.format == "pcm" and r.sample_rate == 24000 for r in results)
        assert all(len(r.audio_data) % 2 == 0 for r in results)
        assert b"".join(r.audio_data for r in results) == chunk1 + chunk2
    finally:
        engine.release()
        srv.shutdown()
        srv.server_close()
