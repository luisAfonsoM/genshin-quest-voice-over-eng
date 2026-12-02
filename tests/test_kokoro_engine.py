"""Unit and integration tests for KokoroTTSEngine, voice blending, Kokoro voice routing, and WAV streaming."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from genshin_voice_over.app import character_caster, speaker_gender, voice_map_store
from genshin_voice_over.app.speaker_gender import SpeakerGender
from genshin_voice_over.app.voice_router import (
    CURATED_KOKORO_EN_VOICES,
    SpeakerVoiceRouter,
    curated_voices_for_language,
)
from genshin_voice_over.tts.backends.kokoro_engine import (
    KOKORO_MODEL_FILENAME,
    KOKORO_VOICES_FILENAME,
    KokoroTTSEngine,
    get_default_kokoro_model_dir,
    kokoro_lang_for_voice,
    kokoro_models_present,
    parse_voice_spec,
    resolve_kokoro_model_paths,
    split_sentences,
)
from genshin_voice_over.tts.base import TTSConfig

if TYPE_CHECKING:
    from pathlib import Path


def test_parse_voice_spec_single_and_blended() -> None:
    assert parse_voice_spec("af_heart") == [("af_heart", 1.0)]
    assert parse_voice_spec("af_bella+bf_emma") == [("af_bella", 0.5), ("bf_emma", 0.5)]
    blended = parse_voice_spec("af_bella:0.6+bf_emma:0.4")
    assert blended[0][0] == "af_bella" and pytest.approx(blended[0][1]) == 0.6
    assert blended[1][0] == "bf_emma" and pytest.approx(blended[1][1]) == 0.4

    with pytest.raises(ValueError):
        parse_voice_spec("")
    with pytest.raises(ValueError):
        parse_voice_spec("af_heart:0")
    with pytest.raises(ValueError):
        parse_voice_spec("af_heart:abc")


def test_kokoro_lang_mapping_and_sentence_splitting() -> None:
    assert kokoro_lang_for_voice("af_heart") == "en-us"
    assert kokoro_lang_for_voice("am_adam") == "en-us"
    assert kokoro_lang_for_voice("bf_emma") == "en-gb"
    assert kokoro_lang_for_voice("bm_george") == "en-gb"
    assert kokoro_lang_for_voice("jf_alpha") == "ja"
    assert kokoro_lang_for_voice("zf_xiaobei") == "cmn"
    assert kokoro_lang_for_voice("unknown") == "en-us"

    assert split_sentences(
        "Hello there, citizen. Welcome to Fontaine! Ready for an adventure?",
        min_chunk_chars=20,
    ) == [
        "Hello there, citizen.",
        "Welcome to Fontaine!",
        "Ready for an adventure?",
    ]
    # Short leading sentences merge into one chunk so chunk N plays longer than chunk N+1 takes to synthesize
    merged = split_sentences(
        "Wait! Look over there. That's what you get for abandoning honor and pride. "
        "Next thing I know, you're going to be as hopeless as those Fatui."
    )
    assert len(merged) == 2
    assert merged[0].startswith("Wait! Look over there. That's what you get")
    assert merged[1].startswith("Next thing I know")
    assert split_sentences("Wait... Oh.") == ["Wait... Oh."]


def test_resolve_kokoro_model_paths(tmp_path: Path) -> None:
    onnx_p, voices_p = resolve_kokoro_model_paths(tmp_path)
    assert onnx_p == tmp_path / KOKORO_MODEL_FILENAME
    assert voices_p == tmp_path / KOKORO_VOICES_FILENAME

    direct = tmp_path / "custom.onnx"
    onnx_p2, voices_p2 = resolve_kokoro_model_paths(direct)
    assert onnx_p2 == direct
    assert voices_p2 == tmp_path / KOKORO_VOICES_FILENAME


def test_kokoro_initialize_missing_models_raises(tmp_path: Path) -> None:
    eng = KokoroTTSEngine()
    with pytest.raises(FileNotFoundError):
        eng.initialize(TTSConfig(voice="af_heart", offline=True, model_path=str(tmp_path)))


def test_voice_router_kokoro_gender_pool_and_curated_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(voice_map_store, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(speaker_gender, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(character_caster, "get_app_dir", lambda: tmp_path)

    kokoro_female = {e.voice for e in CURATED_KOKORO_EN_VOICES if e.gender is SpeakerGender.FEMALE}
    kokoro_male = {e.voice for e in CURATED_KOKORO_EN_VOICES if e.gender is SpeakerGender.MALE}
    available = [e.voice for e in CURATED_KOKORO_EN_VOICES]

    router = SpeakerVoiceRouter("af_heart", available, enabled=True, backend="kokoro")
    assert "af_heart" not in router.pool
    assert set(router.pool).issubset(set(available))

    katheryne = router.resolve("Katheryne")
    arthur = router.resolve("Arthur")
    assert katheryne.voice in kokoro_female
    assert arthur.voice in kokoro_male

    gui_choices = curated_voices_for_language("af_heart", backend="kokoro")
    assert "af_heart" in gui_choices and "bm_george" in gui_choices


@pytest.mark.skipif(not kokoro_models_present(), reason="Kokoro ONNX model files not downloaded locally")
def test_kokoro_live_synthesis_stream_and_blending() -> None:
    eng = KokoroTTSEngine()
    try:
        assert eng.initialize(TTSConfig(voice="af_heart", offline=True, model_path=str(get_default_kokoro_model_dir())))
        assert eng.supports_streaming is True
        assert "af_heart" in eng.available_voices

        # One-shot synthesis returns valid WAV header
        one_shot = eng.synthesize("Hello Traveler!", "bf_emma")
        assert one_shot.format == "wav"
        assert one_shot.audio_data[:4] == b"RIFF"
        assert one_shot.duration > 0.2

        # Streamed blended synthesis yields multiple WAV chunks for long paragraphs with is_final only on last
        chunks = list(
            eng.synthesize_stream(
                "Running with your tail between your legs, are we? You see? That's what you get for "
                "abandoning honor and pride. Next thing I know, you're going to be as hopeless as those Fatui.",
                "af_bella:0.6+bf_emma:0.4",
            )
        )
        assert len(chunks) >= 2
        assert chunks[0].is_final is False
        assert chunks[-1].is_final is True
        assert all(c.format == "wav" and c.audio_data[:4] == b"RIFF" for c in chunks)
    finally:
        eng.release()
