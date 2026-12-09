"""Unit tests for Genshin readable-note / lore-paper icon detection and skip_notes config."""

from __future__ import annotations

import cv2
import numpy as np

from genshin_voice_over.app.config import AppConfig, parse_args
from genshin_voice_over.recognition.note_detector import _build_note_icon_template, is_readable_note_screen


def _make_synthetic_note_frame(
    width: int = 1920, height: int = 1080, *, icon_bgr: tuple[int, int, int] = (120, 148, 165), bg_luma: int = 12
) -> np.ndarray:
    frame = np.full((height, width, 3), bg_luma, dtype=np.uint8)
    icon_h = round(height * 0.036)
    tpl = _build_note_icon_template(cv2, np, icon_h)
    th, tw = tpl.shape[:2]
    y0 = round(height * 0.028)
    x0 = round(width * 0.041)
    alpha = (tpl.astype(np.float32) / 255.0)[:, :, None]
    patch = frame[y0 : y0 + th, x0 : x0 + tw].astype(np.float32)
    color = np.array(icon_bgr, dtype=np.float32).reshape(1, 1, 3)
    blended = patch * (1.0 - alpha) + color * alpha
    frame[y0 : y0 + th, x0 : x0 + tw] = np.clip(blended, 0, 255).astype(np.uint8)
    return frame


def test_detects_readable_note_at_1080p_and_4k() -> None:
    assert is_readable_note_screen(_make_synthetic_note_frame(1920, 1080)) is True
    assert is_readable_note_screen(_make_synthetic_note_frame(3840, 2160)) is True


def test_rejects_bright_scene_blue_icon_and_blank_frames() -> None:
    # Bright gameplay background (not dimmed note overlay)
    assert is_readable_note_screen(_make_synthetic_note_frame(1920, 1080, bg_luma=180)) is False
    # Wrong icon hue (cold blue instead of warm parchment beige)
    assert is_readable_note_screen(_make_synthetic_note_frame(1920, 1080, icon_bgr=(210, 130, 60))) is False
    # Blank dark frame without icon
    assert is_readable_note_screen(np.full((1080, 1920, 3), 12, dtype=np.uint8)) is False
    # Tiny frame
    assert is_readable_note_screen(np.zeros((64, 64, 3), dtype=np.uint8)) is False


def test_skip_notes_config_roundtrip_and_cli_flags() -> None:
    default_cfg = AppConfig()
    assert default_cfg.skip_notes is True

    cfg_off = parse_args(["--no-skip-notes"])
    assert cfg_off.skip_notes is False
    restored = AppConfig.from_dict(cfg_off.to_dict())
    assert restored.skip_notes is False

    cfg_on = parse_args(["--skip-notes"])
    assert cfg_on.skip_notes is True
