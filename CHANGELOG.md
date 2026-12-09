# Changelog

All notable changes to this project are documented in this file.

This fork diverges from upstream [`MorningK/genshin-quest-voice-over`](https://github.com/MorningK/genshin-quest-voice-over) at `v0.3.0` (commit `3977472`) to add first-class English World Quest support, zero-cost local neural TTS backends (Kokoro-82M & Chatterbox-Turbo), AI visual character casting, real-human studio NPC voice packs, and major OCR / playback responsiveness improvements.

---

## [0.5.3] - 2026-12-09

### Added
- **Fantasy & Creature Voice Casting** (`src/genshin_voice_over/app/character_caster.py`, `app/voice_router.py`, `tts/backends/elevenlabs_engine.py`):
  - Added 5 non-human archetypes (`dwarf`, `beast`, `sprite`, `automaton`, `ominous`) across Gemini Vision, offline heuristics, local Qwen voice packs, and ElevenLabs (`fantasy/*` custom voice auto-discovery), while keeping fantasy voices isolated from generic human NPCs.
- **Native 1-Click Windows Launcher** (`scripts/build_launcher.ps1`, `launch_gui.bat`, `INSTRUCTIONS.md`):
  - Builds a lightweight icon-embedded `GenshinQuestVoiceOver.exe` launching `.venv\Scripts\pythonw.exe gui.py` directly (zero console flash, never triggers `uv sync`, preserves `onnxruntime-gpu`).

### Performance
- **~3–4× CPU Usage Reduction** (`src/genshin_voice_over/app/pipeline.py`, `capture/debug.py`, `gui/window.py`):
  - Replaced exact RGB frame equality with a `0.28 ms` bright-white subtitle + gold-speaker mask check so animated 3D backgrounds behind static dialogue skip redundant OCR.
  - Added adaptive idle polling (`2.5 FPS` when no dialogue is on screen, instant snap-back to full FPS on dialogue onset).
  - Downscaled 4K debug PNG dumps to `<= 1280px` with fast PNG compression and `10 s` throttling; kept the live GUI log panel at `INFO+` even when **Debug Log** is enabled.
- **GPU-Accelerated RapidOCR Support** (`src/genshin_voice_over/recognition/backends/rapidocr_engine.py`):
  - Automatically preloads pip-installed CUDA/cuDNN DLLs (`onnxruntime.preload_dlls`) when `GPU Acceleration` is enabled and caps ORT CPU helper threads (~3× faster dialogue OCR, dropping CPU usage to ~6–8%).

### Fixed
- **ElevenLabs / Fast-Stream EOF Hang** (`src/genshin_voice_over/app/player.py`): Replaced `pcm_queue.put_nowait(None)` with blocking `_put_pcm(None)` so fast streams filling `pcm_queue` never drop the EOF sentinel and stall inserting `200 ms` silence underruns.
- **Gemini Vision Visual Grounding** (`src/genshin_voice_over/app/character_caster.py`): Upgraded Vision frames to `1280px` (JPEG 85), added mandatory `visual_notes` + `speaker_visible` reasoning fields, explicit Traveler/Paimon ignore rules, and off-camera creature hallucination guards.
- **Paimon Routing & Speaker-Gate Hardening** (`src/genshin_voice_over/app/voice_router.py`, `recognition/dialogue_gate.py`, `app/textproc.py`, `tts/backends/elevenlabs_engine.py`):
  - Widened `char/*` fuzzy matching (up to 2 edits + edge noise) and stopped persisting duplicate noisy keys (`&Paimon`, `Paimon-`, `Paimon!`) or `"???"` placeholders into `voice-map.json`.
  - Blocked lowercase/sentence-like gold dialogue fragments from hijacking `SPEAKER_NAME`, recovered merged `"Paimon <Sentence>"` prefixes, suppressed short lowercase UI prompts (`"obtain rewards"`), stripped leading delta punctuation, and added retry + local disk cache for ElevenLabs `/v1/voices` discovery.

---

## [0.5.2] - 2026-12-06

### Added
- **Hot-Swappable Multi-LoRA Support for Qwen3-TTS 1.7B** (`scripts/qwen_tts_server.py`, `scripts/train_qwen_lora.py`):
  - Auto-discovers all `*.lora.pt` adapters in `voices/chatterbox/` and `voices/chatterbox/characters/` before CUDA graph capture, storing adapter weights in pinned CPU RAM (**0 MB extra VRAM**) and hot-swapping them in-place into fixed GPU buffers (`~4.5 ms` on speaker switch, `0.01 ms` toggle to `0.0` for base voices, **zero CUDA graph recapture**).
  - Added reusable `scripts/train_qwen_lora.py` LoRA trainer (`r=16, alpha=32`, 231 linear layers across `talker.model` + `code_predictor.model`, `8×` EOS loss weighting, fixed upstream Qwen3-TTS double-label-shift bug in `code_predictor`, 80% ICL / 20% x-vector training mix).
  - Added trailing-silence EOS safety guard in `qwen_tts_server.py` and `/health` reporting of all loaded `lora_voices`.
- **ElevenLabs Cloud Streaming TTS Backend (`tts_backend="elevenlabs"`)** (`src/genshin_voice_over/tts/backends/elevenlabs_engine.py`, `app/voice_router.py`, `gui/window.py`, `gui/voice_profiles_dialog.py`):
  - Streams raw 24 kHz mono signed-16-bit PCM directly into `MiniAudioPlayer` using **`eleven_v4_turbo`** by default (`~150–220 ms` warm TTFA, `0.5×` credit cost; overridable via `ELEVENLABS_MODEL`), closing the HTTPS stream immediately on click-through.
  - Auto-discovers custom/cloned voices on the user's ElevenLabs account (e.g. an Instant Voice Clone named `Paimon` → `char/paimon`) so `SpeakerVoiceRouter` routes named characters automatically while casting all other NPCs across 20 curated premade voices with gender/age/archetype metadata.
  - Wired into CLI (`--tts elevenlabs`), GUI TTS Backend dropdown (live switching via Stop → change backend → Start), Character Voices Manager preview, and unit tests (`tests/test_elevenlabs_engine.py`).
- **Onboarding Guide** (`INSTRUCTIONS.md`, `.env.example`):
  - Added step-by-step Windows setup instructions covering quick start (`edge` / `kokoro`), isolated RTX CUDA setup for `qwen` (with `transformers==5.15.1` pin and voice/LoRA pack layout), `elevenlabs` setup, and optional Gemini Vision casting.

---

## [0.5.0] - 2026-12-05

### Added
- **Qwen3-TTS 1.7B Local GPU Backend (`tts_backend="qwen"`)** (`scripts/qwen_tts_server.py`, `src/genshin_voice_over/tts/backends/qwen_engine.py`):
  - Runs inside an isolated Python 3.12 CUDA environment (`~/.genshin-quest-voice-over/qwen-tts-venv`) on `127.0.0.1:8124` using `faster-qwen3-tts` (static KV cache + PyTorch CUDA Graph capture for both talker and 15-step subtalker — **~5× speedup** over eager `qwen-tts` on Windows without Triton).
  - Delivers **`~300–550 ms` TTFA** idle (`~800–1,000 ms` under 4K Genshin load) at **~0.33× RTF** (~4.5 GB VRAM) with zero playback underruns (8-frame streaming chunks + 1.15 s post-trim Chunk-0 runway buffer).
  - Reuses the shared 22-voice human NPC pack, `characters/<name>.wav` exact named-character matching, and AI Visual Casting profiles.
  - **Automatic ICL Voice Cloning**: placing a `<voice>.txt` transcript alongside `<voice>.wav` (e.g. `characters/paimon.txt`) automatically switches that voice from fast x-vector cloning to full In-Context Learning (ICL) mode, with `char/*` clips pre-warmed on sidecar startup.
  - Wired into CLI (`--tts qwen`), GUI TTS Backend dropdown, and Character Voices Manager live preview.
- **True BF16 Token-Level Streaming for Chatterbox-Turbo** (`scripts/chatterbox_server.py`, `src/genshin_voice_over/tts/backends/chatterbox_engine.py`):
  - Runs T3 natively in `bfloat16` on CUDA with a pre-allocated GPU token buffer (eliminating `O(N²)` `torch.cat`, `tqdm`, and PerthNet watermark overhead).
  - Added `POST /synthesize-stream` with sliding-window S3Gen decoding (`_CHUNK_SCHEDULE = (38, 24, 34, 44)`, 10-token left context, 3-token lookahead, 20 ms squared-cosine crossfade) and per-token cancellation on line skip — cutting Chatterbox TTFA by **~6–10×** (from `3.5–8.6 s` down to `~500–850 ms`) with zero seam clicks or underruns.
- **Continuous Raw PCM Streaming in `MiniAudioPlayer`** (`src/genshin_voice_over/app/player.py`):
  - Added `format="pcm"` streaming support via a streaming RIFF/WAVE header fed into `miniaudio.stream_any`, preserving continuous anti-aliased resampler state across every chunk boundary.
  - Increased `_BUFFER_MAX_CHUNKS` from `64` → `192` (~4.4 s) and added `DEBUG` telemetry on buffer underruns.

### Changed & Fixed
- **Bounded Fuzzy Speaker-Name Deduplication** (`src/genshin_voice_over/app/voice_router.py`):
  - Added Levenshtein edit-distance matching (`<= 1` for 5–9 char names, `<= 2` for `>= 10` char names; exact-only for `< 5` chars) against `char/*` clips and saved NPCs — catching glowing-banner OCR typos like `Raimon` → `Paimon` and `OMonsieur Os`/`YMonsieur Os`/`Monsieur O's` → `Monsieur Os` without re-calling Gemini Vision or polluting `voice-map.json`.
- **Typewriter Tracking & OCR Noise Hardening** (`src/genshin_voice_over/app/textproc.py`, `src/genshin_voice_over/app/config.py`):
  - Lowered `_SENTENCE_AHEAD_MIN_CHARS` from `55` → `32` and `DEFAULT_DEBOUNCE_MS` from `220` → `160`, while enforcing a `>= 750 ms` floor on incomplete mid-sentence lines.
  - Added a transient partial-drop guard so a 1-frame line drop of an already-spoken paragraph never wipes `_last_text` or triggers a replay.
  - Prevented Sentence-Ahead splits before lowercase continuations (fixing inline quoted exclamations like `"..., mwahaha!" nonsense`) and raised post-punctuation extension threshold to `+6` chars (filtering drifting particle speckles like `to0...` → `too.o6`).
- **Tests**: Added unit & regression tests in `tests/test_qwen_engine.py`, `tests/test_chatterbox_engine.py`, `tests/test_player_interrupt.py`, and `tests/test_textproc.py`.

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
