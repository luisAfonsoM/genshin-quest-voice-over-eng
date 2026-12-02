# Phase 3: Local Zero-Cost AI Neural TTS (Kokoro-82M)

> **Status:** Implemented and verified locally with Kokoro v1.0 ONNX (`kokoro-onnx 0.6.1`).

## Why Kokoro-82M (`kokoro-onnx`)

- **$0 cost & 100% offline:** Eliminates network latency, Microsoft Edge TTS 403 breakages, and privacy concerns of sending captured screen text over the internet.
- **Reuses existing stack:** `kokoro-onnx>=0.6.1` runs on the project's existing `onnxruntime` + `numpy` dependencies (no multi-GB PyTorch installation required).
- **Hardware fit:** Runs far faster than real-time on an AMD Ryzen 7 9800X3D (leaving the RTX 5070 Ti 16 GB completely free for 4K Genshin Impact, with optional GPU execution if desired).
- **Expressive voice roster + blending:** Ships ~20 high-quality English male & female voices (`af_heart`, `af_bella`, `af_nicole`, `af_sarah`, `af_sky`, `bf_emma`, `bf_isabella`, `am_adam`, `am_michael`, `am_fenrir`, `am_echo`, `bm_george`, `bm_lewis`, `bm_daniel`, etc.) and supports mathematical blending of speaker embeddings (e.g. `af_bella:0.6+bf_emma:0.4`) so large casts of World Quest NPCs stay distinct.

## Planned Architecture

### Dependency Isolation (`pyproject.toml`)
```toml
[project.optional-dependencies]
tts-kokoro = [
    "kokoro-onnx>=0.6.1",
]
```

### Model Management
- Default directory: `~/.genshin-quest-voice-over/models/kokoro/`
  - `kokoro-v1.0.onnx` (~310 MB)
  - `voices-v1.0.bin` (~27 MB)
- Models are **never committed to git**; an explicit CLI/GUI download helper fetches them once from official `kokoro-onnx` GitHub Releases with integrity checks.

### `KokoroTTSEngine` (`src/genshin_voice_over/tts/backends/kokoro_engine.py`)
- Implements `TextToSpeech` ABC (`initialize`, `synthesize`, `synthesize_stream`, `release`, `available_voices`, `supports_streaming=True`).
- `synthesize_stream()` splits long paragraphs on sentence boundaries and yields 24 kHz WAV/PCM chunks incrementally for <200 ms first-audio latency.
- Supports voice-blend specs (`"voiceA:wA+voiceB:wB"`) parsed into weighted speaker style embeddings.

### Player & Router Integration
- Update `MiniAudioPlayer.play_stream()` to detect `chunk.format` (`mp3` → `FileFormat.MP3`, `wav` → `FileFormat.WAV`, `pcm` → direct PCM bypass without decoding).
- Add `CURATED_KOKORO_EN_VOICES` to `SpeakerVoiceRouter` with male/female tags so Phase 2's gender inference works identically with Kokoro.
- Wire `"kokoro"` into CLI `--tts`, `AppConfig`, `_build_tts()`, and the GUI **TTS Backend** dropdown (updating voice presets dynamically).

---

## Optional High-Expressiveness GPU Tier: Chatterbox-Turbo Sidecar

For PCs with an NVIDIA GPU (≥ 4 GB VRAM, e.g. RTX 5070 Ti 16 GB), **`chatterbox`** is wired as an optional zero-cost local backend while keeping **Kokoro-82M** intact for CPU-only / lower-spec PCs.

- **Isolated Python 3.11 Sidecar (`scripts/chatterbox_server.py`):**
  - Runs inside `~/.genshin-quest-voice-over/chatterbox-venv` (PyTorch `cu128` + `chatterbox-tts==0.1.7`), avoiding `numpy<2` conflicts with the main Python 3.12 environment.
  - Binds strictly to `127.0.0.1:8123` and auto-launches transparently when `ChatterboxTTSEngine.initialize()` runs (cleaned up via `atexit` on GUI exit).
  - Caches speaker conditionals in memory so switching between NPCs takes <0.1 ms, with ~830 ms per-sentence latency and ~3.0 GB peak VRAM on an RTX 5070 Ti.
- **Custom Reference Voice Clips:**
  - Stored in `~/.genshin-quest-voice-over/voices/chatterbox/*.wav` (6–15 s clips).
  - Files prefixed with `female_` or `male_` are automatically gender-tagged for `SpeakerVoiceRouter` and the GUI **Manage Voices...** dialog.
  - Users can drop any 6–15 s `.wav` clip into that folder to cast custom voices immediately.
  - **Open-License Real Human NPC Voice Pack:** Run `uv run python scripts/build_human_voice_pack.py --archive-synthetic` to populate `~/.genshin-quest-voice-over/voices/chatterbox/` with 19 studio-recorded human voices streamed from open-license Hugging Face datasets (**Expresso** CC-BY-NC 4.0 + **LibriTTS-R** CC-BY 4.0) covering `young` / `adult` / `elder` and `bright` / `warm` / `noble` / `soldier` / `scholar` / `gruff` / `calm`, while keeping dedicated `child` reference clips.
  - **Exact Named-Character Clips (`characters/`):** Place any 6–15 s `.wav` clip named after a character inside `~/.genshin-quest-voice-over/voices/chatterbox/characters/` (e.g., `paimon.wav`, `katheryne.wav`). `SpeakerVoiceRouter` automatically matches that character to `char/<name>` and excludes `char/*` clips from the generic NPC pool. Users who want private local character clips (e.g., Paimon) can source clean English lines from community datasets such as `simon3000/genshin-voice` on Hugging Face; voice files live outside the repository (and `*.wav`/`*.ogg`/`*.mp3` are gitignored) so copyrighted game audio is never committed to GitHub.
