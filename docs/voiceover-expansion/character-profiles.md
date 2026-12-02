# Phase 2: English Gender Inference & Character Voice Profile Manager

## Layered Gender Inference Pipeline (`speaker_gender.py`)

When an NPC speaker name (and optional `speaker_title`) is extracted by the dialogue gate, `infer_gender(speaker, overrides, title=...)` evaluates layers in strict priority order:

1. **User Overrides (`~/.genshin-quest-voice-over/speaker-genders.json`)**
   - Always wins. Editable directly via the GUI Character Voices Manager.
2. **Curated Genshin Roster (Chinese + English, case-insensitive)**
   - Covers playable characters and recurring NPCs (`Paimon`, `Katheryne`, `Jean`, `Furina`, `Nahida`, `Navia`, `Neuvillette`, `Zhongli`, `Diluc`, `Venti`, `Dainsleif`, `Lumine`, `Aether`, etc.).
3. **Honorific & Title Cues (`speaker` + `speaker_title`)**
   - Female cues: `Lady`, `Madame`, `Madam`, `Miss`, `Ms`, `Mrs`, `Sister`, `Aunt`, `Auntie`, `Granny`, `Grandma`, `Queen`, `Princess`, `Duchess`, `Matriarch`, `Maiden`, `Priestess`, `Witch`.
   - Male cues: `Sir`, `Lord`, `Mr`, `Mister`, `Brother`, `Uncle`, `Grandpa`, `King`, `Prince`, `Duke`, `Father`, `Patriarch`, `Baron`, `Count`, `Master`.
   - Matched on whole words (case-insensitive) to avoid substring false positives.
4. **Offline First-Name Classifier (`gender-guesser`) & CJK Character Heuristics**
   - For Latin names, strips honorifics/punctuation and queries `gender_guesser.detector.Detector(case_sensitive=False)` on the first token (e.g., `"Arthur"` → `MALE`, `"Elena"` → `FEMALE`, `"Musina"` → checked directly; ambiguous `"andy"` / `"unknown"` returns `None`).
   - For CJK names, preserves the existing `_FEMALE_CHARS` / `_MALE_CHARS` heuristic.
5. **Fallback (`None`)**
   - Unclassified fantasy names fall back to deterministic SHA-256 selection across the full locale voice pool, and the user can fix their gender/voice permanently in one click via the GUI.

## Persistent Profile Storage (`voice_map_store.py`, `voice_router.py`)

- `voice-map.json` upgrades to **version 2** with per-backend namespaces (`backends["edge"]`, `backends["kokoro"]`), transparently migrating version 1 files into `"edge"`.
- `SpeakerVoiceRouter` exposes profile management helpers:
  - `list_assignments()`
  - `set_assignment(speaker, voice)`
  - `remove_assignment(speaker)`
  - `clear_assignments()`
- `speaker_gender.py` adds atomic `save_gender_overrides(overrides)` matching the temp-file + `os.replace` pattern used by `config_store.py` and `voice_map_store.py`.

## GUI Character Voices Manager (`gui/voice_profiles_dialog.py`)

Opened from the main GUI via **Manage Voices...** in the **Voice** panel:

- **Search bar:** Filter recorded NPCs by name in real time.
- **Per-character row:**
  - Character name + inferred traits badge (`gemini-vision: female · adult · soldier`, etc.)
  - **Gender** dropdown (`Auto`, `Female`, `Male`) — updates `speaker-genders.json` immediately
  - **Voice** dropdown (choices from the active TTS backend's pool) — updates `voice-map.json` immediately
  - **Preview (▶)** button — synthesizes and plays a short sample line in a background thread using the selected voice (supports `edge`, `kokoro`, and `chatterbox`)
  - **Delete (✕)** button — removes the character's saved mapping and cached profile (letting it re-cast fresh next time)
- **Add Character** bar — pre-cast a character name + gender + voice before starting a quest.
- **Clear All** button (with confirmation dialog).

## Optional AI Visual Casting (`character_caster.py`)

When **AI Visual Casting** (`vision_casting=True`) is enabled and `GEMINI_API_KEY` is configured (in `os.environ`, `~/.genshin-quest-voice-over/.env`, or repo `.env`):

1. On the **first** line from an unknown NPC, the full captured frame (downscaled to ≤768px JPEG) + speaker name + NPC title + dialogue line is sent once to **Gemini Flash** (`gemini-flash-lite-latest` by default, configurable via `GEMINI_VISION_MODEL`, authenticated via `x-goog-api-key` header).
2. Gemini returns `{gender, age_group, archetype, confidence}` (`child` / `young` / `adult` / `elder`, plus vocal archetype).
3. The profile is cached permanently in `~/.genshin-quest-voice-over/character-profiles.json` so subsequent lines incur **0 ms** and **0 API calls**.
4. `SpeakerVoiceRouter` scores candidate voices by `gender → age_group → archetype → unused slot`, matching children to dedicated child voices (e.g. `female_child_ana`, `male_child_puck`) and elders to mature voices (e.g. `male_elder_roger`, `female_elder_alice`).
5. Without `GEMINI_API_KEY`, the app stays 100% offline and falls back to curated child/elder/archetype text heuristics.
