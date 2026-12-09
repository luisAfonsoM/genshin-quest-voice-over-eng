"""Detector for Genshin Impact's full-screen readable note / lore paper overlays.

Readable documents (letters, lab notes, stone tablets, paintings) display a distinctive
parchment-colored 3-line rounded-rectangle icon in the top-left corner over a dimmed dark
backdrop. Detecting this icon before OCR (~1 ms) prevents scrolled note text or document
titles from being read aloud as dialogue or polluting ``voice-map.json``.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Normalized top-left search window (covers 16:9 and ultrawide HUD placements)
_ROI_Y_FRAC = 0.11
_ROI_X_FRAC = 0.10
_REF_HEIGHT = 1080.0
# Candidate template heights at 1080p reference scale (~3.6% of screen height)
_TEMPLATE_HEIGHTS = (35, 38, 41)
_MATCH_SCORE_MIN = 0.56
_BACKDROP_LUMA_MAX = 65.0
_STROKE_CONTRAST_MIN = 55.0

_CACHED_TEMPLATES: list[Any] | None = None


def _build_note_icon_template(cv2: Any, np: Any, height: int) -> Any:
    """Render an anti-aliased 3-line rounded document icon template programmatically."""
    width = max(12, round(height * 0.88))
    scale = 4
    sh, sw = height * scale, width * scale
    canvas = np.zeros((sh, sw), dtype=np.uint8)
    stroke = max(4, round(sh * 0.095))
    radius = round(sh * 0.14)
    pad = stroke // 2 + round(sh * 0.04)

    # Rounded outer frame
    cv2.line(canvas, (pad + radius, pad), (sw - 1 - pad - radius, pad), 255, stroke)
    cv2.line(canvas, (pad + radius, sh - 1 - pad), (sw - 1 - pad - radius, sh - 1 - pad), 255, stroke)
    cv2.line(canvas, (pad, pad + radius), (pad, sh - 1 - pad - radius), 255, stroke)
    cv2.line(canvas, (sw - 1 - pad, pad + radius), (sw - 1 - pad, sh - 1 - pad - radius), 255, stroke)
    cv2.ellipse(canvas, (pad + radius, pad + radius), (radius, radius), 180, 0, 90, 255, stroke)
    cv2.ellipse(canvas, (sw - 1 - pad - radius, pad + radius), (radius, radius), 270, 0, 90, 255, stroke)
    cv2.ellipse(canvas, (sw - 1 - pad - radius, sh - 1 - pad - radius), (radius, radius), 0, 0, 90, 255, stroke)
    cv2.ellipse(canvas, (pad + radius, sh - 1 - pad - radius), (radius, radius), 90, 0, 90, 255, stroke)

    # Three interior document lines (two full, one shorter bottom line)
    line_t = max(4, round(sh * 0.09))
    lx0 = round(sw * 0.28)
    lx1 = round(sw * 0.72)
    lx_short = round(sw * 0.48)
    for y_frac, rx in ((0.30, lx1), (0.49, lx1), (0.68, lx_short)):
        y = round(sh * y_frac)
        cv2.line(canvas, (lx0, y), (rx, y), 255, line_t, cv2.LINE_AA)

    return cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)


def _get_templates(cv2: Any, np: Any) -> list[Any]:
    global _CACHED_TEMPLATES  # noqa: PLW0603 - lazy one-time template cache
    if _CACHED_TEMPLATES is None:
        _CACHED_TEMPLATES = [_build_note_icon_template(cv2, np, h) for h in _TEMPLATE_HEIGHTS]
    return _CACHED_TEMPLATES


def is_readable_note_screen(frame: Any) -> bool:
    """Return True if ``frame`` shows Genshin Impact's readable note/document overlay.

    Verifies three joint conditions in the top-left corner (~1 ms):
    1. Dark dimmed overlay backdrop (median luma <= 65),
    2. High normalized template match (>= 0.56) against the 3-line rounded document icon,
    3. Warm parchment-colored icon strokes (R > G > B, R >= 90, contrast >= 55).
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return False

    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3 or frame.dtype != np.uint8:
        return False

    h, w = frame.shape[:2]
    if h < 240 or w < 320:
        return False

    roi_h = max(1, round(h * _ROI_Y_FRAC))
    roi_w = max(1, round(w * _ROI_X_FRAC))
    roi = frame[:roi_h, :roi_w, :3]

    scale = _REF_HEIGHT / float(h)
    scaled_w = max(1, round(roi_w * scale))
    scaled_h = max(1, round(roi_h * scale))
    roi_scaled = cv2.resize(roi, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(roi_scaled, cv2.COLOR_BGR2GRAY)

    backdrop_luma = float(np.median(gray))
    if backdrop_luma > _BACKDROP_LUMA_MAX:
        return False

    best_score = -1.0
    best_loc = (0, 0)
    best_tpl: Any = None
    for tpl in _get_templates(cv2, np):
        if tpl.shape[0] >= gray.shape[0] or tpl.shape[1] >= gray.shape[1]:
            continue
        res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) > best_score:
            best_score = float(max_val)
            best_loc = max_loc
            best_tpl = tpl

    if best_tpl is None or best_score < _MATCH_SCORE_MIN:
        return False

    x, y = best_loc
    th, tw = best_tpl.shape[:2]
    patch = roi_scaled[y : y + th, x : x + tw]
    stroke_pixels = patch[best_tpl > 128]
    if stroke_pixels.size == 0:
        return False

    # Parchment/beige icon check in BGR: R > G > B, clearly brighter than dimmed backdrop
    b_med, g_med, r_med = (float(v) for v in np.median(stroke_pixels, axis=0))
    stroke_luma = 0.114 * b_med + 0.587 * g_med + 0.299 * r_med
    is_parchment = r_med >= 90.0 and r_med > g_med > b_med and (r_med - b_med) >= 12.0
    return is_parchment and (stroke_luma - backdrop_luma) >= _STROKE_CONTRAST_MIN
