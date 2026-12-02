"""Unit tests for character casting (text heuristics, profile persistence, age/archetype voice routing)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from genshin_voice_over.app import character_caster, speaker_gender, voice_map_store
from genshin_voice_over.app.character_caster import (
    AgeGroup,
    CharacterProfile,
    VoiceArchetype,
    cast_character,
    infer_profile_from_text,
    load_character_profiles,
    save_character_profiles,
)
from genshin_voice_over.app.speaker_gender import SpeakerGender
from genshin_voice_over.app.voice_router import SpeakerVoiceRouter

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_text_heuristics_infer_child_elder_and_archetypes() -> None:
    timmie = infer_profile_from_text("Timmie")
    assert timmie.age_group is AgeGroup.CHILD
    assert timmie.archetype is VoiceArchetype.BRIGHT

    little_girl = infer_profile_from_text("Little Mia")
    assert little_girl.gender is SpeakerGender.FEMALE
    assert little_girl.age_group is AgeGroup.CHILD

    granny = infer_profile_from_text("Granny Ruoxin")
    assert granny.gender is SpeakerGender.FEMALE
    assert granny.age_group is AgeGroup.ELDER

    guard = infer_profile_from_text("Vasil", title="Druzhna Captain")
    assert guard.archetype is VoiceArchetype.SOLDIER


def test_character_profile_persistence_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(character_caster, "get_app_dir", lambda: tmp_path)
    profiles = {
        "Shakhovskaya": CharacterProfile(
            gender=SpeakerGender.FEMALE,
            age_group=AgeGroup.ADULT,
            archetype=VoiceArchetype.SOLDIER,
            confidence=0.92,
            source="gemini-vision",
        )
    }
    assert save_character_profiles(profiles) is True
    loaded = load_character_profiles()
    assert loaded == profiles


def test_voice_router_casts_child_and_elder_to_appropriate_chatterbox_voices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(character_caster, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(voice_map_store, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(speaker_gender, "get_app_dir", lambda: tmp_path)

    pool = [
        "female_heart",
        "female_aoede",
        "female_child_ana",
        "female_elder_alice",
        "male_adam",
        "male_child_puck",
        "male_elder_roger",
    ]
    router = SpeakerVoiceRouter(
        "female_heart",
        pool,
        enabled=True,
        backend="chatterbox",
        vision_casting=False,
    )

    klee = router.resolve("Klee")
    timmie = router.resolve("Little Arthur")
    granny = router.resolve("Granny Ruoxin")
    grandpa = router.resolve("Grandpa Ivan")

    assert klee.voice == "female_child_ana"
    assert timmie.voice == "male_child_puck"
    assert granny.voice == "female_elder_alice"
    assert grandpa.voice == "male_elder_roger"


def test_cast_character_uses_vision_once_and_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(character_caster, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(character_caster, "has_gemini_api_key", lambda: True)

    calls = 0

    def _fake_vision(*_args: object, **_kwargs: object) -> CharacterProfile:
        nonlocal calls
        calls += 1
        return CharacterProfile(
            gender=SpeakerGender.FEMALE,
            age_group=AgeGroup.CHILD,
            archetype=VoiceArchetype.BRIGHT,
            confidence=0.95,
            source="gemini-vision",
        )

    monkeypatch.setattr(character_caster, "classify_with_gemini_vision", _fake_vision)

    # First encounter calls Gemini Vision once
    first = cast_character("Pippin", dialogue="Look at the pretty bird!", frame=object(), allow_vision=True)
    assert first.age_group is AgeGroup.CHILD
    assert first.source == "gemini-vision"
    assert calls == 1

    # Second encounter hits cached character-profiles.json (zero extra Vision calls)
    second = cast_character("Pippin", dialogue="Another line!", frame=object(), allow_vision=True)
    assert second == first
    assert calls == 1
