"""Unit tests for the ElevenLabs streaming TTS backend and voice router integration."""

from __future__ import annotations

import json
import urllib.error
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from genshin_voice_over.app.config import parse_args
from genshin_voice_over.app.voice_router import SpeakerVoiceRouter, curated_voices_for_language
from genshin_voice_over.tts.backends.elevenlabs_engine import (
    DEFAULT_ELEVENLABS_MODEL,
    DEFAULT_ELEVENLABS_VOICE,
    ELEVENLABS_PREMADE_VOICES,
    ELEVENLABS_SAMPLE_RATE,
    ElevenLabsTTSEngine,
    _character_slug,
)
from genshin_voice_over.tts.base import TTSConfig

if TYPE_CHECKING:
    from pathlib import Path


def test_character_slug_strips_prefix() -> None:
    assert _character_slug("Paimon") == "paimon"
    assert _character_slug("Genshin - Paimon") == "paimon"
    assert _character_slug("  Hu Tao  ") == "hutao"


def test_parse_args_accepts_elevenlabs_backend() -> None:
    cfg = parse_args(["--tts", "elevenlabs", "--voice", "el_sarah"])
    assert cfg.tts_backend == "elevenlabs"
    assert cfg.voice == "el_sarah"
    tts_cfg = cfg.to_tts_config()
    assert tts_cfg.offline is False
    assert tts_cfg.voice == "el_sarah"


def test_initialize_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    with patch(
        "genshin_voice_over.tts.backends.elevenlabs_engine.load_elevenlabs_api_key",
        return_value="",
    ):
        engine = ElevenLabsTTSEngine()
        with pytest.raises(RuntimeError, match="ELEVENLABS_API_KEY"):
            engine.initialize(TTSConfig(voice="el_sarah"))


def test_initialize_discovers_cloned_paimon_and_ignores_non_eleven_model_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ELEVENLABS_MODEL", raising=False)
    monkeypatch.setattr(
        ElevenLabsTTSEngine,
        "_custom_voices_cache_path",
        staticmethod(lambda: tmp_path / "elevenlabs-voices-cache.json"),
    )
    fake_resp = MagicMock()
    fake_resp.read.return_value = json.dumps(
        {
            "voices": [
                {"voice_id": "abc12345678901234567", "name": "Genshin - Paimon", "category": "cloned"},
                {"voice_id": "EXAVITQu4vr4xnSDxMaL", "name": "Sarah", "category": "premade"},
            ]
        }
    ).encode("utf-8")
    fake_resp.__enter__.return_value = fake_resp

    with patch("urllib.request.urlopen", return_value=fake_resp):
        engine = ElevenLabsTTSEngine(api_key="test-key")
        # Passing a leftover local folder path should NOT override the ElevenLabs model ID
        engine.initialize(TTSConfig(voice="el_sarah", model_path="C:/some/local/voices"))

    assert engine.is_initialized
    assert engine._model_id == DEFAULT_ELEVENLABS_MODEL
    assert "char/paimon" in engine.available_voices
    assert engine._resolve_voice_id("char/paimon") == ("char/paimon", "abc12345678901234567")
    assert engine._resolve_voice_id("el_george") == ("el_george", ELEVENLABS_PREMADE_VOICES["el_george"])
    assert engine._resolve_voice_id("unknown_voice") == (
        DEFAULT_ELEVENLABS_VOICE,
        ELEVENLABS_PREMADE_VOICES[DEFAULT_ELEVENLABS_VOICE],
    )


def test_initialize_gracefully_handles_restricted_voices_read_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ElevenLabsTTSEngine,
        "_custom_voices_cache_path",
        staticmethod(lambda: tmp_path / "elevenlabs-voices-cache.json"),
    )
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("401")):
        engine = ElevenLabsTTSEngine(api_key="test-key")
        engine.initialize(TTSConfig(voice="el_sarah", model_path="eleven_v4"))

    assert engine.is_initialized
    assert engine._model_id == "eleven_v4"
    assert "el_sarah" in engine.available_voices
    assert "char/paimon" not in engine.available_voices


def test_synthesize_stream_yields_even_aligned_pcm_chunks() -> None:
    engine = ElevenLabsTTSEngine(api_key="test-key")
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("skip")):
        engine.initialize(TTSConfig(voice="el_sarah"))

    fake_resp = MagicMock()
    fake_resp.status = 200
    # Odd byte chunk followed by remaining odd byte -> should merge cleanly on 2-byte PCM boundary
    fake_resp.read1.side_effect = [b"\x01\x02\x03", b"\x04\x05\x06", b""]
    fake_conn = MagicMock()
    fake_conn.getresponse.return_value = fake_resp

    with patch("http.client.HTTPSConnection", return_value=fake_conn):
        chunks = list(engine.synthesize_stream("Hello Traveler!", voice="el_sarah"))

    assert len(chunks) == 2
    assert all(c.format == "pcm" and c.sample_rate == ELEVENLABS_SAMPLE_RATE for c in chunks)
    assert all(len(c.audio_data) % 2 == 0 for c in chunks)
    assert b"".join(c.audio_data for c in chunks) == b"\x01\x02\x03\x04\x05\x06"
    fake_conn.close.assert_called_once()


def test_router_routes_paimon_to_cloned_voice_and_npcs_to_curated_pool(tmp_path: Path) -> None:
    available = [*ELEVENLABS_PREMADE_VOICES.keys(), "char/paimon"]
    with (
        patch("genshin_voice_over.app.voice_router.load_voice_map", return_value={}),
        patch("genshin_voice_over.app.voice_router.save_voice_map"),
        patch("genshin_voice_over.app.voice_router.load_gender_overrides", return_value={}),
        patch("genshin_voice_over.app.character_caster.load_character_profiles", return_value={}),
        patch("genshin_voice_over.app.character_caster.save_character_profiles"),
    ):
        router = SpeakerVoiceRouter(
            default_voice="el_sarah",
            available_voices=available,
            backend="elevenlabs",
            vision_casting=False,
        )
        paimon = router.resolve("Paimon")
        npc = router.resolve("Monsieur Os")

    assert paimon.voice == "char/paimon"
    assert npc.voice != "char/paimon"
    assert npc.voice != "el_sarah"
    assert npc.voice in ELEVENLABS_PREMADE_VOICES
    assert "el_sarah" in curated_voices_for_language("el_sarah", backend="elevenlabs")


def test_router_never_persists_placeholder_speakers() -> None:
    available = [*ELEVENLABS_PREMADE_VOICES.keys(), "char/paimon"]
    save_mock = MagicMock()
    with (
        patch("genshin_voice_over.app.voice_router.load_voice_map", return_value={"???": "el_george"}),
        patch("genshin_voice_over.app.voice_router.save_voice_map", save_mock),
        patch("genshin_voice_over.app.voice_router.load_gender_overrides", return_value={}),
    ):
        router = SpeakerVoiceRouter(
            default_voice="el_sarah",
            available_voices=available,
            backend="elevenlabs",
            vision_casting=False,
        )
        mystery = router.resolve("???")

    assert mystery.voice == "el_sarah"
    assert mystery.is_default is True
    assert not save_mock.called


def test_router_routes_fantasy_creatures_and_keeps_them_out_of_human_pool() -> None:
    available = [
        *ELEVENLABS_PREMADE_VOICES.keys(),
        "char/paimon",
        "fantasy/male_adult_beast_bear",
        "fantasy/male_adult_dwarf_folk",
        "fantasy/female_adult_dwarf_folk",
        "fantasy/male_adult_automaton_meka",
    ]
    with (
        patch("genshin_voice_over.app.voice_router.load_voice_map", return_value={}),
        patch("genshin_voice_over.app.voice_router.save_voice_map"),
        patch("genshin_voice_over.app.voice_router.load_gender_overrides", return_value={}),
        patch("genshin_voice_over.app.character_caster.load_character_profiles", return_value={}),
        patch("genshin_voice_over.app.character_caster.save_character_profiles"),
    ):
        router = SpeakerVoiceRouter(
            default_voice="el_sarah",
            available_voices=available,
            backend="elevenlabs",
            vision_casting=False,
        )
        bear = router.resolve("Old Grizzly Bear")
        domovoy = router.resolve("Trapped Domovoy")
        meka = router.resolve("Clockwork Meka Unit 04")
        human = router.resolve("Monsieur Os")

    assert bear.voice == "fantasy/male_adult_beast_bear"
    assert domovoy.voice in ("fantasy/male_adult_dwarf_folk", "fantasy/female_adult_dwarf_folk")
    assert meka.voice == "fantasy/male_adult_automaton_meka"
    assert not human.voice.startswith("fantasy/")


def test_vision_json_unwraps_list_and_blocks_offscreen_beast_hallucination() -> None:
    import numpy as np

    from genshin_voice_over.app.character_caster import _extract_json_object, classify_with_gemini_vision

    unwrapped = _extract_json_object('[{"gender": "female", "age_group": "child", "archetype": "noble"}]')
    assert unwrapped == {"gender": "female", "age_group": "child", "archetype": "noble"}

    fake_resp = MagicMock()
    fake_resp.read.return_value = json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    [
                                        {
                                            "visual_notes": "Speaker not clearly visible in scenery pan",
                                            "speaker_visible": False,
                                            "gender": "male",
                                            "age_group": "adult",
                                            "archetype": "beast",
                                            "confidence": 0.95,
                                        }
                                    ]
                                )
                            }
                        ]
                    }
                }
            ]
        }
    ).encode("utf-8")
    fake_resp.__enter__.return_value = fake_resp

    with (
        patch("genshin_voice_over.app.character_caster.load_env_setting", return_value="fake-gemini-key"),
        patch("urllib.request.urlopen", return_value=fake_resp),
    ):
        prof = classify_with_gemini_vision(np.zeros((64, 64, 3), dtype=np.uint8), "Thrud")

    assert prof is not None
    assert prof.archetype is None
    assert prof.confidence <= 0.45


def test_paimon_ocr_variants_fuzzy_match_without_creating_duplicate_entries() -> None:
    from genshin_voice_over.recognition.dialogue_gate import _looks_like_speaker_name

    # Yellow dialogue fragments must not hijack SPEAKER_NAME, while 1-word OCR lowercase glitches stay allowed
    assert _looks_like_speaker_name("killed from the front.") is False
    assert _looks_like_speaker_name("the light of a Luminous Lamp Crystal...") is False
    assert _looks_like_speaker_name("Paimon") is True
    assert _looks_like_speaker_name("Paimon!") is True
    assert _looks_like_speaker_name("lPaimon") is True
    assert _looks_like_speaker_name("paimon") is True
    assert _looks_like_speaker_name("Royal Guard Member") is True

    available = [*ELEVENLABS_PREMADE_VOICES.keys(), "char/paimon"]
    save_mock = MagicMock()
    with (
        patch("genshin_voice_over.app.voice_router.load_voice_map", return_value={"Paimon": "char/paimon"}),
        patch("genshin_voice_over.app.voice_router.save_voice_map", save_mock),
        patch("genshin_voice_over.app.voice_router.load_gender_overrides", return_value={}),
    ):
        router = SpeakerVoiceRouter(
            default_voice="el_sarah",
            available_voices=available,
            backend="elevenlabs",
            vision_casting=False,
        )
        for noisy in ("&Paimon", "Paimon-", "Paimon!", "Raimon", "Pairnon", "Ralmon", "Paim0n", "01Paimon"):
            res = router.resolve(noisy)
            assert res.voice == "char/paimon", f"Failed to match '{noisy}' -> char/paimon (got {res.voice})"

    # None of the noisy OCR variants should ever write duplicate keys to voice-map.json!
    assert not save_mock.called


def test_elevenlabs_falls_back_to_cached_custom_voices_on_transient_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_file = tmp_path / "elevenlabs-voices-cache.json"
    cache_file.write_text(json.dumps({"char/paimon": "cached_paimon_id"}), encoding="utf-8")
    monkeypatch.setattr(ElevenLabsTTSEngine, "_custom_voices_cache_path", staticmethod(lambda: cache_file))

    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("timeout")):
        engine = ElevenLabsTTSEngine(api_key="test-key")
        engine.initialize(TTSConfig(voice="el_sarah"))

    assert "char/paimon" in engine.available_voices
    assert engine._resolve_voice_id("char/paimon") == ("char/paimon", "cached_paimon_id")
