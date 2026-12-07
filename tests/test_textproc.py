"""Unit tests for OCR segment joining, English UI noise filtering, and typewriter debounce."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from genshin_voice_over.app.textproc import TextTracker, filter_ui_noise, split_merged_speaker_prefix
from genshin_voice_over.recognition.dialogue_gate import join_ocr_segments
from genshin_voice_over.recognition.preprocess import downscale_to_max_side

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_join_ocr_segments_english_and_cjk() -> None:
    assert join_ocr_segments(["Druzhna's", "jurisdiction."]) == "Druzhna's jurisdiction."
    assert (
        join_ocr_segments(["Hello there, citizen.", "This military installation"])
        == "Hello there, citizen. This military installation"
    )
    assert join_ocr_segments(["派蒙：", "我们走吧！"]) == "派蒙：我们走吧！"
    assert join_ocr_segments(["some-", "thing"]) == "some-thing"
    assert join_ocr_segments(["Already ", "spaced"]) == "Already spaced"
    assert join_ocr_segments(["", "Hello", "", "world!"]) == "Hello world!"


def test_english_ui_noise_filtered_without_blocking_dialogue() -> None:
    for hud in ("Co Op Mode", "Co-Op Mode", "Auto", "Skip", "History", "Hide UI"):
        assert filter_ui_noise(hud) is None
    for line in ("OK", "Wait a second!", "Hello there, citizen."):
        assert filter_ui_noise(line) == line


def test_text_tracker_typewriter_debounce_and_flush() -> None:
    tracker = TextTracker(debounce_ms=350)

    # Typewriter builds sentence over multiple frames: must not emit prematurely
    assert tracker.should_play("Ugh, I'm so", "Musina", speaker_title="Guard", now=1.00) is None
    assert tracker.should_play("Ugh, I'm so bored...", "Musina", speaker_title="Guard", now=1.20) is None
    assert tracker.should_play("Ugh, I'm so bored... Gotta keep it together!", "Musina", now=1.40) is None

    # Before 350ms passes, flush stays quiet
    assert tracker.flush(now=1.65) is None

    # Once stabilized >= 350ms (even if OCR was skipped by frame diff!), flush emits one clean full line
    req = tracker.flush(now=1.76)
    assert req is not None
    assert req.kind == "full"
    assert req.text == "Ugh, I'm so bored... Gotta keep it together!"
    assert req.speaker == "Musina"
    assert req.speaker_title == "Guard"

    # Repeated identical frame after emission does not replay
    assert tracker.should_play("Ugh, I'm so bored... Gotta keep it together!", "Musina", now=2.00) is None
    assert tracker.flush(now=3.00) is None


def test_text_tracker_debounce_replaced_by_new_line_and_reset() -> None:
    tracker = TextTracker(debounce_ms=300)
    assert tracker.should_play("Partial line one", "A", now=1.0) is None
    # Player clicks through before debounce finishes: new sentence replaces pending
    assert tracker.should_play("Completely new line two.", "B", now=1.1) is None
    assert tracker.flush(now=1.35) is None
    req = tracker.flush(now=1.45)
    assert req is not None
    assert req.text == "Completely new line two."
    assert req.speaker == "B"

    # Dialogue disappears before debounce finishes -> reset drops pending line
    assert tracker.should_play("Fleeting text", "C", now=2.0) is None
    tracker.reset()
    assert tracker.flush(now=5.0) is None


def test_text_tracker_zero_debounce_preserves_legacy_delta_behavior() -> None:
    tracker = TextTracker(debounce_ms=0)
    first = tracker.should_play("Hello", "Paimon")
    assert first is not None and first.kind == "full" and first.text == "Hello"
    second = tracker.should_play("Hello Traveler!", "Paimon")
    assert second is not None and second.kind == "delta" and second.text == "Traveler!"


def test_downscale_to_max_side_4k_preserves_dimensions_and_dtype() -> None:
    img = np.zeros((2160, 3840, 3), dtype=np.uint8)
    out = downscale_to_max_side(img, 1280)
    assert isinstance(out, np.ndarray)
    assert out.shape == (720, 1280, 3)
    assert out.dtype == np.uint8


def test_text_tracker_mid_sentence_uses_extended_debounce_and_fuzzy_growth() -> None:
    tracker = TextTracker(debounce_ms=350)

    # Incomplete line (no terminal punctuation) should NOT emit at 350ms
    assert (
        tracker.should_play("Running with your tail between your legs, are we? That's what yo", "S", now=1.00) is None
    )
    assert tracker.flush(now=1.45) is None

    # Fuzzy growth (trailing half-rendered glyph 'yo' -> 'you get for...') resets debounce cleanly
    assert (
        tracker.should_play(
            "Running with your tail between your legs, are we? That's what you get for abandoning honor.",
            "S",
            now=1.50,
        )
        is None
    )
    # Now ends with terminal '.', so emits after 1x debounce (350ms)
    req = tracker.flush(now=1.86)
    assert req is not None
    assert req.kind == "full"
    assert req.text.endswith("abandoning honor.")


def test_dialogue_gate_accepts_third_line_continuation_but_rejects_standalone_hud() -> None:
    from genshin_voice_over.common import Point
    from genshin_voice_over.recognition.base import RecognitionBox
    from genshin_voice_over.recognition.dialogue_gate import (
        DEFAULT_GATE_CONFIG,
        BoxRole,
        BoxVisual,
        ViewportBasis,
        classify_boxes,
    )

    def _box(text: str, cy_px: int, left: int = 100, right: int = 900) -> RecognitionBox:
        return RecognitionBox(
            points=[
                Point(left, cy_px - 15),
                Point(right, cy_px - 15),
                Point(right, cy_px + 15),
                Point(left, cy_px + 15),
            ],
            text=text,
            confidence=0.99,
        )

    vis = BoxVisual(hue=14.0, saturation=6.0, value=250.0, red_minus_blue=5.0, background_luma=85.0)
    # Standalone box at cy=0.933 (no dialogue above) must remain NOISE (protects HUD/button hints)
    standalone = classify_boxes(
        [_box("Press X to continue", 933)],
        (1000, 1000),
        DEFAULT_GATE_CONFIG,
        [vis],
        vertical=ViewportBasis(),
    )
    assert standalone[0].role is BoxRole.NOISE

    # 3-line paragraph: line 1 (0.833), line 2 (0.884), line 3 (0.933) -> all 3 accepted as DIALOGUE
    three_lines = classify_boxes(
        [
            _box("Line one text here.", 833),
            _box("Line two text here.", 884),
            _box("hopeless as those Fatui.", 933, left=350, right=650),
        ],
        (1000, 1000),
        DEFAULT_GATE_CONFIG,
        [vis, vis, vis],
        vertical=ViewportBasis(),
    )
    assert [c.role for c in three_lines] == [BoxRole.DIALOGUE, BoxRole.DIALOGUE, BoxRole.DIALOGUE]


def test_clean_text_preserves_dashes_and_fixes_english_punctuation_spacing() -> None:
    from genshin_voice_over.app.textproc import clean_text

    assert (
        clean_text("This was our ancient civilization,the beginning of all stories.")
        == "This was our ancient civilization, the beginning of all stories."
    )
    assert clean_text("Wait— don't go!What about the well-known plan ?") == (
        "Wait— don't go! What about the well-known plan?"
    )
    assert clean_text("About 3.5 seconds... or 1,000 Mora .") == "About 3.5 seconds... or 1,000 Mora."
    assert clean_text("▸ - Hello there") == "Hello there"
    assert (
        clean_text("Or was his passing Remuria'strue death knell?") == "Or was his passing Remuria's true death knell?"
    )
    assert clean_text('to master the"Symphony" in the depths..*') == 'to master the "Symphony" in the depths...'


def test_frame_dumper_throttles_and_writes_asynchronously(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import logging
    import time

    from genshin_voice_over.capture import debug as capture_debug

    monkeypatch.setattr(capture_debug, "get_app_dir", lambda: tmp_path)
    monkeypatch.setattr(capture_debug.logger, "isEnabledFor", lambda lvl: lvl == logging.DEBUG)

    dumper = capture_debug.FrameDumper(enabled=True, min_interval_seconds=10.0)
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    dumper.dump(frame)
    # Second immediate call is throttled
    dumper.dump(frame)

    deadline = time.monotonic() + 3.0
    while not (tmp_path / capture_debug.DEFAULT_DUMP_FILENAME).is_file() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert (tmp_path / capture_debug.DEFAULT_DUMP_FILENAME).is_file()


def test_text_tracker_sentence_ahead_streams_completed_sentence_while_typing() -> None:
    tracker = TextTracker(debounce_ms=220)

    # Frame 1: Sentence 1 still typing
    assert tracker.should_play('In that way, to master the "Symphony"', "Monsieur Os", now=1.00) is None
    # Frame 2: Sentence 1 finishes on screen (not yet followed by Sentence 2 -> still pending)
    assert (
        tracker.should_play(
            'In that way, to master the "Symphony" is to master "fate"...',
            "Monsieur Os",
            now=1.50,
        )
        is None
    )
    # Frame 3: Typewriter moves into Sentence 2 -> Sentence 1 is locked & emits immediately as "full"!
    first = tracker.should_play(
        'In that way, to master the "Symphony" is to master "fate"... This is the secret',
        "Monsieur Os",
        now=1.80,
    )
    assert first is not None
    assert first.kind == "full"
    assert first.text == 'In that way, to master the "Symphony" is to master "fate"...'
    assert first.speaker == "Monsieur Os"

    # Frame 4: Sentence 2 finishes typing (with a tiny 1-char OCR flicker inside Sentence 1!)
    assert (
        tracker.should_play(
            'In that way, to master the "Symphony" is to master "fate".. This is the secret that the Great Golden Bee Sybilla imparted.',
            "Monsieur Os",
            now=3.20,
        )
        is None
    )
    # After 220ms debounce, flush emits ONLY Sentence 2 as a "delta" (without slicing "This"!)
    second = tracker.flush(now=3.45)
    assert second is not None
    assert second.kind == "delta"
    assert second.text == "This is the secret that the Great Golden Bee Sybilla imparted."
    assert second.speaker == "Monsieur Os"


def test_text_tracker_sentence_ahead_ignores_abbreviations() -> None:
    tracker = TextTracker(debounce_ms=220)
    assert tracker.should_play("Please speak with Mr.", "Guard", now=1.0) is None
    # Must NOT prematurely split after "Mr."
    assert tracker.should_play("Please speak with Mr. Os about the", "Guard", now=1.2) is None

    # Must NOT split a mid-sentence dramatic ellipsis followed by lowercase ("... and")
    t2 = TextTracker(debounce_ms=220)
    assert t2.should_play("Long millennia have I searched...", "Monsieur Os", now=1.0) is None
    assert (
        t2.should_play(
            "Long millennia have I searched... and if you could touch some more",
            "Monsieur Os",
            now=1.3,
        )
        is None
    )


def test_text_tracker_never_swallows_late_suffix_after_mid_sentence_pause() -> None:
    tracker = TextTracker(debounce_ms=220)
    s1 = "At the request of the people, the Sebastos wrote all melodies into the grandest of melodies."
    partial = f"{s1} This new Symphony would bring us all the greatest of happiness -and its name"
    final = f'{s1} This new Symphony would bring us all the greatest of happiness-and its name was "Phobos."'

    # Mid-sentence dramatic pause (~550ms) should NOT emit prematurely (waits 3.5x = 770ms)
    assert tracker.should_play(s1, "Monsieur Os", now=1.00) is None
    first = tracker.should_play(partial, "Monsieur Os", now=1.50)
    assert first is not None and first.kind == "full" and first.text == s1
    assert tracker.flush(now=2.05) is None

    # Even if an extra-long pause (>800ms) forces the mid-sentence flush...
    mid = tracker.flush(now=2.35)
    assert mid is not None and mid.kind == "delta" and mid.text.endswith("its name")

    # ...when 'was "Phobos."' finally appears (>92% similar to _last_text!), it MUST NOT be swallowed!
    assert tracker.should_play(final, "Monsieur Os", now=2.60) is None
    tail = tracker.flush(now=2.85)
    assert tail is not None
    assert tail.kind == "delta"
    assert tail.text == 'was "Phobos."'


def test_text_tracker_long_200plus_char_paragraph_ignores_punctuation_flicker() -> None:
    """Regression test for Python difflib SequenceMatcher autojunk=True on >=200-char English lines."""
    tracker = TextTracker(debounce_ms=220)
    original = (
        "Perhaps Scylla sought to go before the Sebastos's throne, but such an opportunity is now forever lost. "
        "Afterward, the evil dragon sank alongside Remuria, and the Sebastos too was lost, remaining so to this very day..."
    )
    flickered = (
        "Perhaps Scylla sought to go before the Sebastos's throne! but such an opportunity is now forever lost. "
        "Afterward, the evil dragon sank alongside Remuria; and the Sebastos too was lost, remaining so to this very day..."
    )
    assert len(original) >= 200
    assert tracker.should_play(original, "Monsieur Os", now=1.0) is None
    emitted = tracker.flush(now=1.3)
    assert emitted is not None and emitted.kind == "full"

    # Two punctuation flickers on a >200-char paragraph MUST NOT replay the paragraph!
    assert tracker.should_play(flickered, "Monsieur Os", now=2.0) is None
    assert tracker.flush(now=3.0) is None


def test_text_tracker_ignores_transient_partial_ocr_drop_without_replaying() -> None:
    """A 1-frame partial OCR drop of an already-spoken line must not wipe _last_text or replay."""
    tracker = TextTracker(debounce_ms=150)
    full_line = 'Well, "fell dragon" was the name they gave, but it was no more than a vishap that was a teensy bit stronger than normal.'
    dropped_line = 'Well, "fell dragon" was the name they gave, but it was no more than'

    assert tracker.should_play(full_line, "Monsieur Os", now=1.0) is None
    first = tracker.flush(now=1.2)
    assert first is not None and first.kind == "full" and first.text == full_line

    # Transient OCR drop to line 1 only -> ignored, must NOT emit or wipe _last_text
    assert tracker.should_play(dropped_line, "Monsieur Os", now=1.5) is None
    assert tracker.flush(now=2.5) is None

    # Full line reappears -> still already spoken, must NOT replay!
    assert tracker.should_play(full_line, "Monsieur Os", now=2.6) is None
    assert tracker.flush(now=3.0) is None


def test_text_tracker_ignores_trailing_speckle_and_inline_quote_lowercase() -> None:
    """Trailing OCR speckle ('to0...' -> 'too.o6') and inline quoted '!' + lowercase must not split."""
    tracker = TextTracker(debounce_ms=200)
    spoken = "Yup, that bit where he kicked up a storm in Mondstadt. We had a big fight because of it, to0..."
    speckled = "Yup, that bit where he kicked up a storm in Mondstadt. We had a big fight because of it, too.o6"
    assert tracker.should_play(spoken, "Paimon", now=1.0) is None
    first = tracker.flush(now=1.3)
    assert first is not None and first.kind == "full"
    # Trailing particle speckle adding <=5 chars after terminal punctuation must NOT emit 'too.o6'
    assert tracker.should_play(speckled, "Paimon", now=5.0) is None
    assert tracker.flush(now=6.0) is None

    # Inline quoted exclamation followed by lowercase continuation ('"..., mwahaha!" nonsense') stays intact
    t2 = TextTracker(debounce_ms=200)
    p1 = "What's with this \"I'll wait for you at Domus Aurea, mwahaha!\""
    p2 = "What's with this \"I'll wait for you at Domus Aurea, mwahaha!\" nonsense when you"
    assert t2.should_play(p1, "Paimon", now=1.0) is None
    assert t2.should_play(p2, "Paimon", now=1.3) is None


def test_split_merged_speaker_prefix_only_splits_merged_header() -> None:
    # Merged speaker label + capitalized sentence start -> split cleanly
    text, speaker = split_merged_speaker_prefix("Paimon Don't worry, we'll get you out!", "")
    assert speaker == "Paimon"
    assert text == "Don't worry, we'll get you out!"

    # Paimon speaking in third person (lowercase continuation) -> never alter!
    text2, speaker2 = split_merged_speaker_prefix("Paimon thinks this chest looks shiny!", "")
    assert speaker2 == ""
    assert text2 == "Paimon thinks this chest looks shiny!"

    # Already has a speaker -> untouched
    text3, speaker3 = split_merged_speaker_prefix("Paimon Don't worry!", "Koshkin")
    assert speaker3 == "Koshkin"
    assert text3 == "Paimon Don't worry!"


def test_text_tracker_suppresses_lowercase_ui_prompt_and_leading_delta_punct() -> None:
    tracker = TextTracker(debounce_ms=150)
    # 2-word all-lowercase UI toast without speaker/punctuation must be suppressed
    assert tracker.should_play("obtain rewards", "", now=1.0) is None
    assert tracker.flush(now=2.0) is None

    # Stray leading period in a fuzzy delta chunk must be stripped
    delta = TextTracker._extract_fuzzy_delta(
        "The machine itself is still intact, but its power module is missing",
        "The machine itself is still intact, but its power module is missing. With any luck, some miner didn't sneak it home.",
    )
    assert delta == "With any luck, some miner didn't sneak it home."


def test_pipeline_text_mask_skips_animated_bg_but_catches_new_subtitle_chars() -> None:
    from genshin_voice_over.app.config import AppConfig
    from genshin_voice_over.app.pipeline import VoiceOverApp

    app = VoiceOverApp(AppConfig())
    # Simulated downsampled 4K dialogue band (120x400 BGR) with static white text + gold speaker
    f1 = np.full((120, 400, 3), 30, dtype=np.uint8)
    f1[20:28, 160:220] = (40, 180, 230)  # gold speaker (BGR)
    f1[60:72, 80:200] = (240, 240, 240)  # white subtitle line

    m1 = app._extract_subtitle_mask(f1)
    assert m1 is not None
    assert app._frame_skipped(f1, m1, now=10.0) is False
    app._last_frame = f1
    app._last_text_mask = m1
    app._last_text_mask_count = int(np.count_nonzero(m1))
    app._last_ocr_ts = 10.0

    # Animated 3D background (dark/mid-tone grass/water moving) while subtitle is static -> SKIP OCR!
    f2 = f1.copy()
    f2[0:18, :] = (90, 120, 70)
    f2[80:115, :] = (110, 85, 60)
    m2 = app._extract_subtitle_mask(f2)
    assert app._frame_skipped(f2, m2, now=10.2) is True

    # Periodic safety refresh after 1.2s -> must NOT skip!
    assert app._frame_skipped(f2, m2, now=11.5) is False

    # Typewriter appends a new white character block (+30 bright pixels) -> must NOT skip!
    f3 = f2.copy()
    f3[60:70, 205:211] = (245, 245, 245)
    m3 = app._extract_subtitle_mask(f3)
    assert app._frame_skipped(f3, m3, now=10.3) is False


def test_frame_dumper_downscales_4k_frame_before_encoding() -> None:
    import cv2

    from genshin_voice_over.capture.debug import _MAX_DUMP_SIDE, FrameDumper

    frame_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    encoded = FrameDumper._encode(cv2, frame_4k, ".png")
    decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert max(decoded.shape[:2]) == _MAX_DUMP_SIDE
