# Phase 1: OCR Accuracy, Typewriter Debounce & Interruptible Playback

## Problems Observed in Live 4K English Testing

1. **Aliased 4K Downscaling:** `downscale_to_max_side()` in `src/genshin_voice_over/recognition/preprocess.py` downscaled `3840x2160` frames to `1280px` using pure numpy nearest-neighbor indexing (`image[y][:, x]`). At 3x shrink, thin English glyphs (`i`, `l`, `'`, word gaps) distort or vanish.
2. **Missing Spaces Across OCR Boxes:** `split_dialogue_parts()` (`dialogue_gate.py`) and `RapidOCREngine.recognize()` joined multiple boxes using `"".join(...)`. Multi-line or split English text became glued (`Druzhna'sjurisdiction`).
3. **English HUD Leakage:** Short English HUD banners such as `Co Op Mode` / `Co-Op Mode` passed through `_UI_NOISE_PATTERNS` (which were written for Chinese UI).
4. **Typewriter Splitting:** Speaking immediately on frame 1 caused Genshin's typewriter text animation to split into disjoint TTS calls (`"Ugh, I'm so"` → `"bored... Gotta keep it together somehow...!"`), breaking natural intonation.
5. **Blocking Playback:** Advancing dialogue early could not interrupt the currently playing voice line because `play_stream()` blocked the capture loop.

## Design Changes

### 1. Area-Averaged Downscaling (`preprocess.py`)
- When OpenCV (`cv2`) is available, `downscale_to_max_side()` uses `cv2.resize(..., interpolation=cv2.INTER_AREA)` for downscaling.
- Falls back to numpy nearest-neighbor only when OpenCV is not installed.

### 2. CJK-Aware Segment Joining (`dialogue_gate.py`, `rapidocr_engine.py`)
- `join_ocr_segments(segments: list[str]) -> str` joins consecutive non-empty segments with:
  - `""` if either side is already whitespace, or if the boundary involves CJK characters (preserving all Chinese dialogue corpus tests identically);
  - `" "` if the left segment ends with an ASCII letter/digit/closing punctuation (`. , ! ? ; : ' " ) ]`) and the right segment starts with an ASCII letter/digit/opening punctuation (`( [ " '`).

### 3. English UI Noise Filtering (`textproc.py`)
- Add narrow, exact patterns for English Genshin HUD elements that can appear near the lower screen without matching real dialogue (`Co-Op Mode` / `Co Op Mode`, `Auto`, `Skip`, `History`, `Hide UI`).

### 4. Typewriter Stability Debounce (`textproc.py`, `config.py`, `pipeline.py`)
- `TextTracker(debounce_ms: int = 350)` buffers a newly detected or growing sentence in `_pending_text` / `_pending_speaker` / `_pending_title` / `_pending_since`.
- While consecutive frames keep extending `_pending_text` (prefix growth or minor OCR jitter), `_pending_since` resets so TTS waits for the typewriter animation to settle.
- `flush(now)` emits `PlayRequest(text, kind="full", speaker, speaker_title)` once `now - _pending_since >= debounce_ms / 1000.0`, commits `_last_text`, and clears pending state.
- If a brand-new unrelated sentence replaces `_pending_text` before debounce elapsed, the old partial line is simply discarded in favor of the new one.
- Setting `debounce_ms=0` preserves legacy immediate `[full]` + `[delta]` streaming behavior.

### 5. Interruptible Async Playback (`player.py`, `pipeline.py`)
- `AudioPlayer.interrupt()` stops active playback cleanly:
  - `MiniAudioPlayer`: sets `_cancel_event`, stops `self._device`, and unblocks `pcm_queue` so `play_stream()` exits immediately without raising a spurious error.
  - `WinsoundPlayer`: calls `winsound.PlaySound(None, winsound.SND_PURGE)`.
- `_SpeechDispatcher` runs TTS synthesis and playback on a dedicated background worker thread so OCR never stalls while speech plays. Any new `"full"` dialogue request cancels the active speech immediately.
