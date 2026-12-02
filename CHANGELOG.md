# Changelog

All notable changes to this project are documented in this file.

This fork diverges from upstream [`MorningK/genshin-quest-voice-over`](https://github.com/MorningK/genshin-quest-voice-over) at `v0.3.0` (commit `3977472`) to add first-class English World Quest support, zero-cost local neural TTS backends (Kokoro-82M & Chatterbox-Turbo), AI visual character casting, real-human studio NPC voice packs, and major OCR / playback responsiveness improvements.

---

## [0.4.1] - 2026-12-02

### Fixed
- **Eliminated 48 kHz → 24 kHz audio resampling aliasing** in `scripts/build_human_voice_pack.py`: replaced unfiltered linear interpolation (`np.interp`, which caused metallic/underwater distortion on high-pitched voices) with `miniaudio` anti-aliased resampling and a Blackman-windowed sinc low-pass FIR fallback.

---

## [0.4.0] - 2026-12-02

### Added

#### Local Neural AI TTS Backends
- **Kokoro-82M (`kokoro-onnx`)** offline CPU neural TTS backend (`tts_backend="kokoro"`, optional `tts-kokoro` extra):
  - Runs 100% offline on existing `onnxruntime` + `numpy` dependencies — ideal for lower-spec PCs and sharing with friends.
  - One-click **Download Kokoro** button in the GUI downloads the official v1.0 ONNX model (`kokoro-v1.0.onnx`) and voice pack (`voices-v1.0.bin`) into `~/.genshin-quest-voice-over/models/kokoro/`.
  - Supports US/UK English accents, weighted voice blending (e.g., `af_bella:0.6+bf_emma:0.4`), and sentence-chunked WAV streaming.
- **Chatterbox-Turbo (`chatterbox`)** local GPU neural TTS backend via an isolated Python 3.11 + PyTorch CUDA localhost sidecar (`scripts/chatterbox_server.py`, `127.0.0.1:8123`):
  - Keeps PyTorch / `numpy<2` strictly isolated in `~/.genshin-quest-voice-over/chatterbox-venv` so Kokoro & Edge environments remain clean and lightweight.
  - Auto-launches and warms up on GPU, caches speaker conditionals in memory for instant NPC voice switching, runs under `torch.inference_mode()`, and trims excess leading/trailing dead silence cleanly.
- **Open-License Real-Human Studio NPC Voice Pack** (`scripts/build_human_voice_pack.py`):
  - Streams and stitches 19 studio-recorded human voices (24 kHz mono WAV, peak-normalized) from **Meta Expresso** (CC-BY-NC 4.0) and **LibriTTS-R** (CC-BY 4.0), paired with dedicated child voices for a 22-voice NPC cast covering `child` / `young` / `adult` / `elder` and `bright` / `warm` / `noble` / `soldier` / `scholar` / `gruff` / `calm`.
- **Exact Named-Character Voice Clips (`voices/chatterbox/characters/<name>.wav`)**:
  - Automatically matches named speakers (e.g. `paimon.wav` → `char/paimon`) and excludes `char/*` clips from the generic NPC pool.
  - Added `voices/`, `*.wav`, `*.ogg`, and `*.mp3` to `.gitignore` so private local clips are never committed to GitHub.

#### Character Casting & Voice Management
- **AI Visual Casting** (`src/genshin_voice_over/app/character_caster.py`):
  - Optional once-per-NPC visual classification via Gemini Vision (`gemini-flash-lite-latest`, configured via `GEMINI_API_KEY` in `.env` and sent via `x-goog-api-key` header) to infer `{gender, age_group, archetype}` from the full game frame — automatically casting children to child voices, elders to elder voices, soldiers/nobles/scholars to matching vocal archetypes, and caching results in `~/.genshin-quest-voice-over/character-profiles.json`.
  - 100% offline-friendly fallback using curated Genshin character rosters, title/honorific cues, and `gender-guesser` when no API key is set or **AI Visual Casting** is toggled off.
- **English GUI & Character Voices Manager** (`src/genshin_voice_over/gui/window.py`, `voice_profiles_dialog.py`):
  - Translated the desktop GUI to English and added **Per-Speaker Voices**, **AI Visual Casting**, **Debounce (ms)**, **Download Kokoro**, and **Manage Voices...** controls.
  - Built a modal **Character Voices Manager** displaying saved NPC assignments and inferred traits, with search, gender override, voice dropdown, live audio preview (`▶`), and delete/re-cast (`✕`).
- **Per-Backend Voice Persistence (`voice-map.json` v2)** (`src/genshin_voice_over/app/voice_map_store.py`):
  - Isolates saved speaker-to-voice assignments per backend (`edge`, `kokoro`, `chatterbox`) with automatic migration from v1 files.
  - Space/case-insensitive speaker name matching (`canonical_speaker_key`) prevents OCR space drops (e.g. `MonsieurOs` vs `Monsieur Os`) from re-casting or switching an NPC's voice mid-conversation.
- **Expansion Documentation Hub** under `docs/voiceover-expansion/` (`README.md`, `architecture.md`, `ocr-and-playback.md`, `character-profiles.md`, `ai-tts-backends.md`) and `.env.example`.

### Changed & Improved

#### English OCR, 4K Scaling & Dialogue Detection
- **Dedicated English OCR Model & 4K Scaling** (`rapidocr_engine.py`, `preprocess.py`):
  - Switched `OCR Lang = en` to RapidOCR's dedicated English recognizer (`en_PP-OCRv5_rec_mobile.onnx`) instead of the multilingual CJK `PP-OCRv6` model.
  - Upgraded 4K downscaling to `cv2.INTER_AREA` and raised the English dialogue-band width cap to `1600 px` for crisper glyph and word-space separation.
- **3-Line & 4-Line Wrapped Dialogue Support** (`dialogue_gate.py`):
  - Added CJK-aware `join_ocr_segments()` (inserts spaces between English lines while keeping CJK seamless) and a continuation-line rule (`dialogue_continuation_cy_max=0.96`, `gap<=0.08`) so bottom lines of 3-line English paragraphs are never dropped while standalone HUD prompts remain blocked.
- **English Text Normalization & UI Noise Filtering** (`textproc.py`):
  - Added English HUD noise filters (`Co-Op Mode`, `Auto`, `Skip`, `History`, `Hide UI`, etc.).
  - Preserved hyphens (`-`) and em-dashes (`—`) for natural TTS prosody, fixed missing/extra English punctuation spaces (`civilization,the`, `Remuria'strue`, `the"Symphony"`), and stripped trailing glowing-pixel speckles (`depths..*`).

#### Low-Latency Typewriter Streaming & Seamless Audio Playback
- **Sentence-Ahead Typewriter Streaming & Smart Debounce** (`textproc.py`):
  - Emits completed opening sentences (`≥ 55` chars) as soon as the typewriter moves into the next sentence, ignoring abbreviations (`Mr.`, `Lv.`) and mid-sentence dramatic ellipses (`... and`).
  - Uses `1x` debounce (`220 ms` default) for punctuated endings and `3.5x` for unpunctuated mid-sentence pauses so dramatic typewriter pauses don't chop sentences in half.
- **Two-Stage Pre-Synthesizing Audio Pipeline** (`pipeline.py`, `player.py`):
  - Separated synthesis (`speech-synthesizer` thread) from playback (`speech-player` thread) so follow-up `delta` sentences pre-synthesize in the background while Sentence 1 is still playing — eliminating dead-air gaps between sentences while still interrupting immediately on new `full` dialogue lines.
- **Non-Blocking Debug Frame Dumping** (`capture/debug.py`):
  - Made `FrameDumper` asynchronous and throttled (`2.0 s` interval), cutting capture latency with Debug Log enabled from `~250 ms` down to `~4 ms`.

### Fixed
- Upgraded `edge-tts` (`7.2.8` → `7.4.2`) to resolve Edge TTS HTTP 403 handshake errors and fixed `MiniAudioPlayer` silently swallowing initial stream decode errors.
- Fixed `MiniAudioPlayer` clipping the last ~100 ms of sentences (`"somethi"` instead of `"something"`) by removing a premature worker-exit break and yielding 160 ms of hardware buffer drain silence before closing WASAPI.
- Fixed `difflib.SequenceMatcher` default `autojunk=True` bug on `≥ 200`-character 3-line English lore paragraphs (where 2 punctuation flickers dropped similarity from `0.991` to `0.850` and triggered phantom replays).
- Fixed phantom paragraph replays caused by bright characters/particles (e.g. Paimon's white cape) temporarily washing out subtitle contrast: `TextTracker` now never resets while a speaker nameplate is still visible and requires 3 consecutive empty frames otherwise.
- Fixed `TextTracker` swallowing late appended suffixes (e.g. `was "Phobos."`) when overall similarity exceeded `90%`.
- Fixed `config_store.py` reading UTF-8 BOM `config.json` files (`encoding="utf-8-sig"`) so Windows editors/PowerShell cannot silently reset config to defaults.
- Added automated unit test suites (`test_textproc.py`, `test_speaker_gender.py`, `test_voice_router.py`, `test_player_interrupt.py`, `test_kokoro_engine.py`, `test_chatterbox_engine.py`, `test_character_caster.py`) alongside the existing 109-screenshot `test_dialogue_gate.py` corpus.

---

## Upstream History (`MorningK/genshin-quest-voice-over`)

### [0.3.0] - 2026-09-08
- Added multi-monitor full-screen capture selection (`--select-region` single-click and GUI "Select Screen...").
- Added pure-white dialogue detection and color-based dialogue gating.

### [0.2.1] - 2026-09-04
- Bug fixes and refinements following speaker separation.

### [0.2.0] - 2026-09-03
- Separated speaker name and dialogue text in OCR; added per-speaker voice switching and persistent `voice-map.json`.
- Added custom GUI logo icon, PyPI CLI packaging (`gqvo`), and Windows executable build workflow.

### [0.1.0]
- Initial release: screen capture (DXCam/MSS), OCR (RapidOCR/PaddleOCR), Edge TTS streaming, and desktop GUI.
