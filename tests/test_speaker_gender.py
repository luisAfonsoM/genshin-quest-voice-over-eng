"""Unit tests for English + Chinese gender inference and override persistence."""

from __future__ import annotations

from typing import TYPE_CHECKING

from genshin_voice_over.app import speaker_gender
from genshin_voice_over.app.speaker_gender import (
    SpeakerGender,
    infer_gender,
    load_gender_overrides,
    save_gender_overrides,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_infer_gender_curated_english_and_chinese() -> None:
    assert infer_gender("Paimon") is SpeakerGender.FEMALE
    assert infer_gender("Katheryne") is SpeakerGender.FEMALE
    assert infer_gender("furina") is SpeakerGender.FEMALE
    assert infer_gender("Neuvillette") is SpeakerGender.MALE
    assert infer_gender("Dainsleif") is SpeakerGender.MALE
    assert infer_gender("琴") is SpeakerGender.FEMALE
    assert infer_gender("钟离") is SpeakerGender.MALE


def test_infer_gender_titles_and_honorifics() -> None:
    assert infer_gender("Lady Vance") is SpeakerGender.FEMALE
    assert infer_gender("Sir Gareth") is SpeakerGender.MALE
    assert infer_gender("Xylar", title="Sister of the Church") is SpeakerGender.FEMALE
    assert infer_gender("Xylar", title="Master Blacksmith") is SpeakerGender.MALE


def test_infer_gender_english_first_name_classifier() -> None:
    assert infer_gender("Elena") is SpeakerGender.FEMALE
    assert infer_gender("Sophia") is SpeakerGender.FEMALE
    assert infer_gender("Arthur") is SpeakerGender.MALE
    assert infer_gender("Christopher") is SpeakerGender.MALE


def test_infer_gender_user_overrides_win_case_insensitively() -> None:
    overrides = {"Musina": SpeakerGender.FEMALE, "Paimon": SpeakerGender.MALE}
    assert infer_gender("musina", overrides) is SpeakerGender.FEMALE
    assert infer_gender("Paimon", overrides) is SpeakerGender.MALE


def test_save_and_load_gender_overrides_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(speaker_gender, "get_app_dir", lambda: tmp_path)
    data = {"Musina": SpeakerGender.FEMALE, "Varka": SpeakerGender.MALE}
    assert save_gender_overrides(data) is True
    loaded = load_gender_overrides()
    assert loaded == data
