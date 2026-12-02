# Expansion Architecture

## End-to-End Pipeline

```mermaid
flowchart LR
    A["Screen Capture<br/>DXCam / MSS"] --> B["Preprocess<br/>Dialogue Band Crop + INTER_AREA Downscale + CLAHE"]
    B --> C["OCR & Dialogue Gate<br/>RapidOCR + CJK-Aware Join"]
    C --> D["TextTracker<br/>UI Noise Filter + 350ms Typewriter Debounce"]
    D --> E["Gender Inference<br/>Override -> Roster -> Title -> Name Classifier"]
    E --> F["SpeakerVoiceRouter<br/>Per-Backend voice-map.json v2"]
    F --> G["SpeechDispatcher Thread<br/>Interrupt Old Line + Synthesize New"]
    G --> H["TTS Engine<br/>Edge TTS / Local Kokoro-82M"]
    H --> I["AudioPlayer<br/>Interruptible MiniAudio Stream"]
    F <--> J["GUI Character Voices Manager"]
```

## Concurrency & Interruption Model

Previously, `VoiceOverApp._run_loop()` called `player.play_stream()` synchronously on the capture thread, blocking OCR until a full sentence finished speaking.

With the expansion:

1. **Capture / OCR Thread (`_run_loop`)** stays non-blocking at the target FPS (`fps=4`).
   - When the screen is unchanged (`_frame_skipped()` returns `True`), it still calls `TextTracker.flush()` so any buffered typewriter sentence emits as soon as `debounce_ms` elapses.
   - When a new `PlayRequest` is ready, it submits it to `_SpeechDispatcher.submit(text, voice, interrupt=...)`.
2. **Speech Worker Thread (`_SpeechDispatcher`)** holds a single "latest pending request" slot protected by a `threading.Condition`:
   - Submitting a new `"full"` dialogue line increments a generation counter, overwrites any unstarted pending line, and calls `player.interrupt()` immediately.
   - The active `MiniAudioPlayer.play_stream()` exits within tens of milliseconds, and the worker immediately begins synthesizing and streaming the new line.
   - Clean shutdown (`stop()`) cancels active playback and joins the worker thread cleanly.

## Persistent Data Schemas

All user state lives under `~/.genshin-quest-voice-over/`:

### `voice-map.json` (Version 2, backward-compatible with Version 1)

Separates per-speaker voice assignments by TTS backend (`edge`, `kokoro`, etc.) so switching backends never discards saved castings.

```json
{
  "version": 2,
  "backends": {
    "edge": {
      "Musina": "en-US-AriaNeural",
      "Katheryne": "en-GB-SoniaNeural"
    },
    "kokoro": {
      "Musina": "af_bella",
      "Katheryne": "bf_emma"
    }
  }
}
```

Version 1 files (`{"version": 1, "mapping": {...}}`) are automatically migrated on read into the `"edge"` namespace.

### `speaker-genders.json` (Version 1)

Stores manual user gender overrides set from the GUI Character Voices Manager (or hand-edited):

```json
{
  "version": 1,
  "genders": {
    "Musina": "female",
    "Dainsleif": "male"
  }
}
```

### `config.json` (Version 1)

Additive fields (gracefully defaulted when missing):
- `debounce_ms` (`int`, default `350`): milliseconds a growing line must stay unchanged before speaking (`0` disables debounce).
- `speaker_voice` (`bool`, default `true`): enables per-speaker voice assignment (now exposed in the GUI).
