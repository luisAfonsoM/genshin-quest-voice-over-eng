# Genshin Quest Voice-Over Expansion

This folder documents the multi-phase expansion of `genshin-quest-voice-over` focused on smooth English World Quest voice-over, reliable OCR & interruptible playback, persistent gender-aware character casting, and zero-cost local AI neural TTS.

## Goals

- **Smooth, natural dialogue delivery:** Eliminate 4K OCR aliasing, fix glued English words across OCR boxes, wait briefly for typewriter text animation to finish before speaking, and immediately interrupt the current voice line when the player advances dialogue.
- **Persistent, gender-aware character casting:** Automatically infer character gender for English and Chinese NPCs (using curated rosters, honorific/title cues, and an offline first-name classifier), assign a consistent voice per speaker, save profiles across sessions, and provide a GUI manager to inspect, preview, and override any character's voice.
- **Zero-cost local AI neural voices:** Add an offline **Kokoro-82M (`kokoro-onnx`)** TTS backend reusing the repo's existing `onnxruntime` + `numpy` stack, with voice blending for large NPC casts.
- **Zero regressions:** Keep all existing Chinese dialogue-gate corpus tests (`tests/test_dialogue_gate.py`), `ruff`, and `pyrefly` checks green.

## Phase Roadmap

| Phase | Scope | Status | Document |
|---|---|---|---|
| **Phase 0** | Expansion documentation hub under `docs/voiceover-expansion/` | Implemented | [architecture.md](architecture.md) |
| **Phase 1** | 4K `INTER_AREA` downscaling, CJK-aware OCR box joining, English UI noise rules, typewriter debounce, async interruptible audio playback | Implemented | [ocr-and-playback.md](ocr-and-playback.md) |
| **Phase 2** | English gender inference (`speaker_gender.py` + `gender-guesser`), per-backend `voice-map.json` v2, and GUI Character Voices Manager | Implemented | [character-profiles.md](character-profiles.md) |
| **Phase 3** | Local neural AI TTS via **Kokoro-82M (`kokoro-onnx`)** with streaming & voice blending | Implemented | [ai-tts-backends.md](ai-tts-backends.md) |

## Hardware & Runtime Baseline

- **OS:** Windows x64 (Python 3.12 via `uv`)
- **Primary live test target:** 4K (`3840x2160`) Genshin Impact (Borderless / Windowed, English text)
- **Cost target:** $0 (free Edge TTS + offline local Kokoro-82M ONNX)
