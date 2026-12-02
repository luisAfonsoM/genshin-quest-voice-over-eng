"""Unit tests for locale-aware SpeakerVoiceRouter and v2 per-backend voice-map persistence."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from genshin_voice_over.app import character_caster, speaker_gender, voice_map_store
from genshin_voice_over.app.speaker_gender import SpeakerGender
from genshin_voice_over.app.voice_map_store import load_voice_map, save_voice_map
from genshin_voice_over.app.voice_router import (
    CURATED_EN_VOICES,
    CURATED_ZH_VOICES,
    SpeakerVoiceRouter,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_voice_map_v1_migration_and_backend_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(voice_map_store, "get_app_dir", lambda: tmp_path)

    # Write legacy v1 file
    v1_path = tmp_path / voice_map_store.VOICE_MAP_FILE_NAME
    v1_path.write_text(
        json.dumps({"version": 1, "mapping": {"Musina": "en-US-AriaNeural"}}),
        encoding="utf-8",
    )

    # Legacy entries load under "edge"
    assert load_voice_map("edge") == {"Musina": "en-US-AriaNeural"}
    assert load_voice_map("kokoro") == {}

    # Saving another backend upgrades to v2 while preserving "edge"
    assert save_voice_map({"Musina": "af_bella"}, backend="kokoro") is True
    assert load_voice_map("edge") == {"Musina": "en-US-AriaNeural"}
    assert load_voice_map("kokoro") == {"Musina": "af_bella"}


def test_speaker_voice_router_english_gender_matching_and_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(voice_map_store, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(speaker_gender, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(character_caster, "get_app_dir", lambda: tmp_path)

    en_female = {e.voice for e in CURATED_EN_VOICES if e.gender is SpeakerGender.FEMALE}
    en_male = {e.voice for e in CURATED_EN_VOICES if e.gender is SpeakerGender.MALE}
    available = [e.voice for e in (*CURATED_EN_VOICES, *CURATED_ZH_VOICES)]

    router = SpeakerVoiceRouter("en-US-JennyNeural", available, enabled=True, backend="edge")
    assert all(v.startswith("en-") for v in router.pool)
    assert "en-US-JennyNeural" not in router.pool

    katheryne = router.resolve("Katheryne")
    arthur = router.resolve("Arthur")
    sister = router.resolve("Zelra", title="Sister of the Church")

    assert katheryne.voice in en_female
    assert arthur.voice in en_male
    assert sister.voice in en_female

    # Persists across router instances
    router2 = SpeakerVoiceRouter("en-US-JennyNeural", available, enabled=True, backend="edge")
    assert router2.resolve("Katheryne").voice == katheryne.voice
    assert router2.resolve("Arthur").voice == arthur.voice

    # Manual profile management helpers
    router2.set_assignment("Musina", "en-GB-SoniaNeural")
    assert router2.list_assignments()["Musina"] == "en-GB-SoniaNeural"
    router2.remove_assignment("Musina")
    assert "Musina" not in router2.list_assignments()
    router2.clear_assignments()
    assert router2.list_assignments() == {}


def test_speaker_voice_router_deduplicates_space_dropped_speaker_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(voice_map_store, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(speaker_gender, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(character_caster, "get_app_dir", lambda: tmp_path)

    available = ["female_adult_warm_ex04", "male_adult_calm_ex01", "male_adult_scholar_2300"]
    router = SpeakerVoiceRouter(
        "female_adult_warm_ex04",
        available,
        enabled=True,
        backend="chatterbox",
        vision_casting=False,
    )
    first = router.resolve("Monsieur Os")
    # OCR dropping the space ("MonsieurOs") must reuse the exact same voice and not create a duplicate entry
    second = router.resolve("MonsieurOs")
    assert second.voice == first.voice
    assert second.assigned_new is False
    assert list(router.list_assignments().keys()) == ["Monsieur Os"]
