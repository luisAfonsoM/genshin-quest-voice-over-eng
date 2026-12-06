"""GUI Character Voices Manager dialog.

Lets users inspect every recorded NPC in ``voice-map.json``, adjust inferred or
overridden gender (``speaker-genders.json``), reassign voices, preview audio,
add characters ahead of time, or clear saved mappings.
"""

from __future__ import annotations

import logging
import threading
from tkinter import messagebox
from typing import Any

import customtkinter as ctk

from genshin_voice_over.app.character_caster import (
    CharacterProfile,
    load_character_profiles,
    save_character_profiles,
)
from genshin_voice_over.app.player import MiniAudioPlayer, WinsoundPlayer
from genshin_voice_over.app.speaker_gender import (
    SpeakerGender,
    infer_gender,
    load_gender_overrides,
    save_gender_overrides,
)
from genshin_voice_over.app.voice_map_store import load_voice_map, save_voice_map
from genshin_voice_over.app.voice_router import (
    CURATED_ELEVENLABS_EN_VOICES,
    CURATED_EN_VOICES,
    CURATED_KOKORO_EN_VOICES,
    CURATED_ZH_VOICES,
    SpeakerVoiceRouter,
    curated_voices_for_language,
)
from genshin_voice_over.tts import (
    ChatterboxTTSEngine,
    EdgeTTSEngine,
    ElevenLabsTTSEngine,
    KokoroTTSEngine,
    QwenTTSEngine,
    TextToSpeech,
    TTSConfig,
)
from genshin_voice_over.tts.backends.chatterbox_engine import (
    get_chatterbox_voices_dir,
    infer_chatterbox_voice_gender,
)
from genshin_voice_over.tts.backends.kokoro_engine import get_default_kokoro_model_dir

logger = logging.getLogger(__name__)

_GENDER_OPTIONS: list[str] = ["Auto", "Female", "Male"]
_VOICE_GENDER_LOOKUP: dict[str, SpeakerGender] = {
    entry.voice: entry.gender
    for entry in (*CURATED_EN_VOICES, *CURATED_ZH_VOICES, *CURATED_KOKORO_EN_VOICES, *CURATED_ELEVENLABS_EN_VOICES)
}


def _voice_gender(voice: str) -> SpeakerGender | None:
    return _VOICE_GENDER_LOOKUP.get(voice) or infer_chatterbox_voice_gender(voice)


class VoiceProfilesDialog(ctk.CTkToplevel):
    """Modal window for viewing, previewing, and editing saved character voice profiles."""

    def __init__(
        self,
        master: Any,
        *,
        backend: str,
        default_voice: str,
        model_path: str | None = None,
    ) -> None:
        super().__init__(master)
        self._backend = backend
        self._default_voice = default_voice
        self._model_path = model_path
        self._voice_choices = curated_voices_for_language(default_voice, backend=backend)
        self._mapping: dict[str, str] = load_voice_map(backend=backend) or {}
        self._overrides: dict[str, SpeakerGender] = load_gender_overrides()
        self._profiles: dict[str, CharacterProfile] = load_character_profiles()
        self._preview_lock = threading.Lock()
        self._preview_player: MiniAudioPlayer | WinsoundPlayer | None = None

        self._font_main = ctk.CTkFont(family="Microsoft YaHei", size=10)
        self._font_bold = ctk.CTkFont(family="Microsoft YaHei", size=10, weight="bold")
        self._font_small = ctk.CTkFont(family="Microsoft YaHei", size=9)

        self.title(f"Character Voices ({backend})")
        self.geometry("760x560")
        self.minsize(680, 440)
        self.transient(master)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self._render_rows()

    def _build_ui(self) -> None:
        container = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)
        container.pack(fill="both", expand=True, padx=16, pady=14)
        container.grid_columnconfigure(0, weight=1)
        container.grid_rowconfigure(2, weight=1)

        # Row 0: Search + actions bar
        top_bar = ctk.CTkFrame(container, fg_color="transparent", corner_radius=0)
        top_bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        top_bar.grid_columnconfigure(0, weight=1)

        self._search_var = ctk.StringVar(value="")
        self._search_var.trace_add("write", lambda *_args: self._render_rows())
        search = ctk.CTkEntry(
            top_bar,
            textvariable=self._search_var,
            placeholder_text="Filter characters by name...",
            font=self._font_main,
        )
        search.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        refresh_btn = ctk.CTkButton(
            top_bar,
            text="Refresh",
            command=self._on_refresh,
            width=82,
            height=30,
            fg_color="#2A2C36",
            hover_color="#343744",
            text_color="#D3BC8E",
            font=self._font_main,
        )
        refresh_btn.grid(row=0, column=1, padx=(0, 8))

        clear_btn = ctk.CTkButton(
            top_bar,
            text="Clear All",
            command=self._on_clear_all,
            width=86,
            height=30,
            fg_color="#8F3E3E",
            hover_color="#A84E4E",
            text_color="#ECE5D8",
            font=self._font_main,
        )
        clear_btn.grid(row=0, column=2)

        # Row 1: Add character bar
        add_panel = ctk.CTkFrame(
            container, fg_color="#2A2C36", border_width=1, border_color="#D3BC8E", corner_radius=10
        )
        add_panel.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        add_panel.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(add_panel, text="Add Character", font=self._font_bold, text_color="#D3BC8E").grid(
            row=0, column=0, padx=(12, 8), pady=10, sticky="w"
        )
        self._new_name_var = ctk.StringVar(value="")
        name_entry = ctk.CTkEntry(
            add_panel,
            textvariable=self._new_name_var,
            placeholder_text="Character name (e.g. Katheryne)",
            font=self._font_main,
        )
        name_entry.grid(row=0, column=1, padx=(0, 8), pady=10, sticky="ew")

        self._new_gender_var = ctk.StringVar(value="Auto")
        gender_menu = ctk.CTkOptionMenu(
            add_panel,
            values=_GENDER_OPTIONS,
            variable=self._new_gender_var,
            width=88,
            font=self._font_main,
        )
        gender_menu.grid(row=0, column=2, padx=(0, 8), pady=10)

        self._new_voice_var = ctk.StringVar(value="Auto")
        voice_menu = ctk.CTkComboBox(
            add_panel,
            values=["Auto", *self._voice_choices],
            variable=self._new_voice_var,
            width=200,
            font=self._font_main,
        )
        voice_menu.grid(row=0, column=3, padx=(0, 8), pady=10)

        add_btn = ctk.CTkButton(
            add_panel,
            text="Add",
            command=self._on_add_character,
            width=72,
            height=30,
            fg_color="#C9A76F",
            hover_color="#D3BC8E",
            text_color="#332D20",
            font=self._font_bold,
        )
        add_btn.grid(row=0, column=4, padx=(0, 12), pady=10)

        # Row 2: Scrollable list of recorded characters
        self._list_frame = ctk.CTkScrollableFrame(
            container,
            fg_color="#14161C",
            border_width=1,
            border_color="#343744",
            corner_radius=10,
        )
        self._list_frame.grid(row=2, column=0, sticky="nsew")
        self._list_frame.grid_columnconfigure(0, weight=1)

        # Row 3: Status line
        self._status_var = ctk.StringVar(value="")
        ctk.CTkLabel(
            container,
            textvariable=self._status_var,
            font=self._font_small,
            text_color="#A8A293",
            anchor="w",
        ).grid(row=3, column=0, sticky="ew", pady=(8, 0))

    def _gender_label_for(self, speaker: str) -> str:
        override = self._overrides.get(speaker)
        if override is SpeakerGender.FEMALE:
            return "Female"
        if override is SpeakerGender.MALE:
            return "Male"
        return "Auto"

    def _inferred_hint_for(self, speaker: str) -> str:
        profile = self._profiles.get(speaker)
        parts: list[str] = []
        if speaker in self._overrides:
            parts.append(f"override: {self._overrides[speaker].value}")
        elif profile is not None and profile.gender is not None:
            parts.append(f"{profile.source}: {profile.gender.value}")
        else:
            inferred = infer_gender(speaker)
            parts.append(f"auto: {inferred.value}" if inferred is not None else "auto: unknown")
        if profile is not None:
            if profile.age_group is not None:
                parts.append(profile.age_group.value)
            if profile.archetype is not None:
                parts.append(profile.archetype.value)
        return " · ".join(parts)

    def _render_rows(self) -> None:
        for child in self._list_frame.winfo_children():
            child.destroy()

        query = self._search_var.get().strip().lower()
        speakers = sorted(self._mapping.keys(), key=str.lower)
        if query:
            speakers = [name for name in speakers if query in name.lower()]

        if not speakers:
            msg = (
                "No matching characters found."
                if query
                else "No recorded characters yet. Play a quest or add one above."
            )
            ctk.CTkLabel(self._list_frame, text=msg, font=self._font_main, text_color="#8A8F9E").grid(
                row=0, column=0, pady=24
            )
            self._status_var.set(f"{len(self._mapping)} saved character profile(s) for '{self._backend}'.")
            return

        for row_idx, speaker in enumerate(speakers):
            voice = self._mapping[speaker]
            row = ctk.CTkFrame(self._list_frame, fg_color="#222530", corner_radius=8)
            row.grid(row=row_idx, column=0, sticky="ew", padx=6, pady=4)
            row.grid_columnconfigure(0, weight=1)

            name_box = ctk.CTkFrame(row, fg_color="transparent", corner_radius=0)
            name_box.grid(row=0, column=0, sticky="w", padx=10, pady=6)
            ctk.CTkLabel(name_box, text=speaker, font=self._font_bold, anchor="w").pack(anchor="w")
            ctk.CTkLabel(
                name_box,
                text=self._inferred_hint_for(speaker),
                font=self._font_small,
                text_color="#A8A293",
                anchor="w",
            ).pack(anchor="w")

            gender_var = ctk.StringVar(value=self._gender_label_for(speaker))
            gender_menu = ctk.CTkOptionMenu(
                row,
                values=_GENDER_OPTIONS,
                variable=gender_var,
                width=86,
                font=self._font_main,
                command=lambda choice, s=speaker: self._on_gender_change(s, choice),
            )
            gender_menu.grid(row=0, column=1, padx=(4, 6), pady=6)

            choices = list(self._voice_choices)
            if voice not in choices:
                choices.insert(0, voice)
            voice_var = ctk.StringVar(value=voice)
            voice_box = ctk.CTkComboBox(
                row,
                values=choices,
                variable=voice_var,
                width=215,
                font=self._font_main,
                command=lambda choice, s=speaker: self._on_voice_change(s, choice),
            )
            voice_box.bind("<Return>", lambda _e, s=speaker, v=voice_var: self._on_voice_change(s, v.get()))
            voice_box.bind("<FocusOut>", lambda _e, s=speaker, v=voice_var: self._on_voice_change(s, v.get()))
            voice_box.grid(row=0, column=2, padx=(0, 6), pady=6)

            preview_btn = ctk.CTkButton(
                row,
                text="▶",
                width=34,
                height=28,
                fg_color="#2A2C36",
                hover_color="#343744",
                text_color="#D3BC8E",
                font=self._font_main,
                command=lambda s=speaker, v=voice_var: self._on_preview(s, v.get()),
            )
            preview_btn.grid(row=0, column=3, padx=(0, 6), pady=6)

            del_btn = ctk.CTkButton(
                row,
                text="✕",
                width=34,
                height=28,
                fg_color="#8F3E3E",
                hover_color="#A84E4E",
                text_color="#ECE5D8",
                font=self._font_main,
                command=lambda s=speaker: self._on_delete(s),
            )
            del_btn.grid(row=0, column=4, padx=(0, 10), pady=6)

        self._status_var.set(f"Showing {len(speakers)} of {len(self._mapping)} saved profile(s) for '{self._backend}'.")

    def _pick_gender_matched_voice(self, speaker: str, target_gender: SpeakerGender) -> str | None:
        candidates = [v for v in self._voice_choices if not v.startswith("char/") and _voice_gender(v) is target_gender]
        if not candidates:
            return None
        used = set(self._mapping.values())
        idx = SpeakerVoiceRouter._stable_index(speaker, len(candidates))
        for offset in range(len(candidates)):
            cand = candidates[(idx + offset) % len(candidates)]
            if cand not in used:
                return cand
        return candidates[idx]

    def _on_gender_change(self, speaker: str, choice: str) -> None:
        if choice == "Auto":
            self._overrides.pop(speaker, None)
            save_gender_overrides(self._overrides)
            self._status_var.set(f"Cleared gender override for {speaker}.")
            self._render_rows()
            return

        target = SpeakerGender.FEMALE if choice == "Female" else SpeakerGender.MALE
        self._overrides[speaker] = target
        save_gender_overrides(self._overrides)

        current_voice = self._mapping.get(speaker, "")
        if _voice_gender(current_voice) is not target:
            matched = self._pick_gender_matched_voice(speaker, target)
            if matched is not None:
                self._mapping[speaker] = matched
                save_voice_map(self._mapping, backend=self._backend)
                self._status_var.set(f"Updated {speaker} -> {target.value} ({matched}).")
                self._render_rows()
                return

        self._status_var.set(f"Updated {speaker} gender -> {target.value}.")
        self._render_rows()

    def _on_voice_change(self, speaker: str, voice: str) -> None:
        cleaned = voice.strip()
        if not cleaned or self._mapping.get(speaker) == cleaned:
            return
        self._mapping[speaker] = cleaned
        save_voice_map(self._mapping, backend=self._backend)
        self._status_var.set(f"Saved {speaker} -> {cleaned}.")

    def _on_add_character(self) -> None:
        speaker = self._new_name_var.get().strip()
        if not speaker:
            self._status_var.set("Enter a character name first.")
            return

        gender_choice = self._new_gender_var.get()
        if gender_choice == "Female":
            self._overrides[speaker] = SpeakerGender.FEMALE
            save_gender_overrides(self._overrides)
        elif gender_choice == "Male":
            self._overrides[speaker] = SpeakerGender.MALE
            save_gender_overrides(self._overrides)

        voice_choice = self._new_voice_var.get().strip()
        if not voice_choice or voice_choice == "Auto":
            inferred = infer_gender(speaker, self._overrides)
            chosen = self._pick_gender_matched_voice(speaker, inferred) if inferred is not None else None
            if chosen is None:
                router = SpeakerVoiceRouter(self._default_voice, enabled=True, backend=self._backend)
                chosen = router.resolve(speaker).voice
            voice_choice = chosen

        self._mapping[speaker] = voice_choice
        save_voice_map(self._mapping, backend=self._backend)
        self._new_name_var.set("")
        self._new_gender_var.set("Auto")
        self._new_voice_var.set("Auto")
        self._status_var.set(f"Added {speaker} -> {voice_choice}.")
        self._render_rows()

    def _on_delete(self, speaker: str) -> None:
        self._mapping.pop(speaker, None)
        save_voice_map(self._mapping, backend=self._backend)
        if speaker in self._overrides:
            self._overrides.pop(speaker, None)
            save_gender_overrides(self._overrides)
        if speaker in self._profiles:
            self._profiles.pop(speaker, None)
            save_character_profiles(self._profiles)
        self._status_var.set(f"Removed {speaker} (will re-cast next time they speak).")
        self._render_rows()

    def _on_refresh(self) -> None:
        self._mapping = load_voice_map(backend=self._backend) or {}
        self._overrides = load_gender_overrides()
        self._profiles = load_character_profiles()
        self._render_rows()

    def _on_clear_all(self) -> None:
        if not self._mapping:
            return
        if not messagebox.askyesno(
            "Clear All Voices",
            f"Clear all {len(self._mapping)} saved character voice assignments for '{self._backend}'?",
            parent=self,
        ):
            return
        self._mapping.clear()
        save_voice_map(self._mapping, backend=self._backend)
        self._status_var.set(f"Cleared all saved voices for '{self._backend}'.")
        self._render_rows()

    def _on_preview(self, speaker: str, voice: str) -> None:
        voice_id = voice.strip()
        if not voice_id:
            return
        if self._backend not in ("edge", "kokoro", "chatterbox", "qwen", "elevenlabs"):
            self._status_var.set(f"Preview is not supported for backend '{self._backend}'.")
            return
        self._status_var.set(f"Previewing {speaker} with {voice_id} ({self._backend})...")
        threading.Thread(
            target=self._run_preview,
            args=(speaker, voice_id),
            name="voice-preview",
            daemon=True,
        ).start()

    def _run_preview(self, speaker: str, voice_id: str) -> None:
        with self._preview_lock:
            if self._preview_player is not None:
                self._preview_player.interrupt()

        tts: TextToSpeech
        if self._backend == "kokoro":
            tts = KokoroTTSEngine()
            tts_cfg = TTSConfig(
                voice=voice_id,
                offline=True,
                model_path=self._model_path or str(get_default_kokoro_model_dir()),
            )
        elif self._backend == "chatterbox":
            tts = ChatterboxTTSEngine()
            tts_cfg = TTSConfig(
                voice=voice_id,
                offline=True,
                model_path=self._model_path or str(get_chatterbox_voices_dir()),
            )
        elif self._backend == "qwen":
            tts = QwenTTSEngine()
            tts_cfg = TTSConfig(
                voice=voice_id,
                offline=True,
                model_path=self._model_path or str(get_chatterbox_voices_dir()),
            )
        elif self._backend == "elevenlabs":
            tts = ElevenLabsTTSEngine()
            tts_cfg = TTSConfig(voice=voice_id, offline=False)
        else:
            tts = EdgeTTSEngine()
            tts_cfg = TTSConfig(voice=voice_id)

        player: MiniAudioPlayer | WinsoundPlayer | None = None
        try:
            tts.initialize(tts_cfg)
            try:
                p: MiniAudioPlayer | WinsoundPlayer = MiniAudioPlayer()
                p.initialize()
                player = p
            except RuntimeError:
                p = WinsoundPlayer()
                p.initialize()
                player = p
            with self._preview_lock:
                self._preview_player = player
            sample = f"Hello, I am {speaker}. Nice to meet you, Traveler."
            if player.supports_streaming:
                player.play_stream(tts.synthesize_stream(sample, voice_id))
            else:
                player.play(tts.synthesize(sample, voice_id))
            self._set_status_async(f"Finished previewing {voice_id}.")
        except Exception as exc:  # noqa: BLE001 - surface preview failure cleanly in status bar
            logger.warning("Voice preview failed for %s: %s", voice_id, exc)
            self._set_status_async(f"Preview failed: {exc}")
        finally:
            tts.release()
            if player is not None:
                with self._preview_lock:
                    if self._preview_player is player:
                        self._preview_player = None
                player.release()

    def _set_status_async(self, text: str) -> None:
        try:
            self.after(0, lambda: self._status_var.set(text))
        except Exception:  # noqa: BLE001 - dialog already closed
            return

    def _on_close(self) -> None:
        with self._preview_lock:
            if self._preview_player is not None:
                self._preview_player.interrupt()
        self.destroy()
