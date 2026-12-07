"""Character profile inference (gender, age group, archetype) via text heuristics and optional Gemini Vision.

Runs **at most once per newly encountered NPC** and caches the resulting profile in
``~/.genshin-quest-voice-over/character-profiles.json`` so subsequent lines have zero
network or vision overhead.

Offline-first design:
- Without ``GEMINI_API_KEY``, uses curated Genshin character knowledge, honorific/title
  cues, and ``gender-guesser`` (works 100% offline on any PC).
- With ``GEMINI_API_KEY`` configured (environment variable, ``~/.genshin-quest-voice-over/.env``,
  or project ``.env``), sends a compact 768px JPEG of the full game frame + speaker name,
  title, and dialogue line to Gemini Flash once to visually determine whether the speaker
  is a child, young adult, adult, or elder, plus their voice archetype.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import re
import threading
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from genshin_voice_over.app.speaker_gender import SpeakerGender, infer_gender
from genshin_voice_over.common import get_app_dir

logger = logging.getLogger(__name__)

PROFILE_FILE_NAME = "character-profiles.json"
PROFILE_FILE_VERSION = 1
DEFAULT_GEMINI_VISION_MODEL = "gemini-flash-lite-latest"

_TEMP_NAME_TEMPLATE = "{name}.{pid}.{token}.tmp"
_PROFILE_LOCK = threading.Lock()
_SPEAKER_KEY_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")


def canonical_speaker_key(name: str) -> str:
    """Normalize a speaker name ignoring spaces, case, and punctuation (``'Monsieur Os'`` == ``'MonsieurOs'``)."""
    return _SPEAKER_KEY_RE.sub("", name.strip().lower())


_GEMINI_TIMEOUT_SECONDS = 8.0
_VISION_MAX_SIDE = 1280
_VISION_MIN_CONFIDENCE = 0.55


class AgeGroup(Enum):
    """Broad vocal age bracket used to select appropriate voice pitch/timbre."""

    CHILD = "child"
    YOUNG = "young"
    ADULT = "adult"
    ELDER = "elder"


class VoiceArchetype(Enum):
    """Broad speaking archetype used to match character personality to voice clips."""

    NEUTRAL = "neutral"
    BRIGHT = "bright"
    WARM = "warm"
    NOBLE = "noble"
    SOLDIER = "soldier"
    SCHOLAR = "scholar"
    GRUFF = "gruff"
    CALM = "calm"
    # Non-human / fantasy archetypes (matched before generic human pools)
    BEAST = "beast"
    DWARF = "dwarf"
    SPRITE = "sprite"
    AUTOMATON = "automaton"
    OMINOUS = "ominous"


FANTASY_ARCHETYPES: frozenset[VoiceArchetype] = frozenset(
    {
        VoiceArchetype.BEAST,
        VoiceArchetype.DWARF,
        VoiceArchetype.SPRITE,
        VoiceArchetype.AUTOMATON,
        VoiceArchetype.OMINOUS,
    }
)


@dataclass(frozen=True)
class CharacterProfile:
    """Inferred or persisted vocal profile for an NPC/character."""

    gender: SpeakerGender | None = None
    age_group: AgeGroup | None = None
    archetype: VoiceArchetype | None = None
    confidence: float = 0.0
    source: str = "heuristic"

    def to_dict(self) -> dict[str, Any]:
        return {
            "gender": self.gender.value if self.gender is not None else None,
            "age_group": self.age_group.value if self.age_group is not None else None,
            "archetype": self.archetype.value if self.archetype is not None else None,
            "confidence": round(float(self.confidence), 3),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CharacterProfile:
        gender = _parse_enum(SpeakerGender, data.get("gender"))
        age_group = _parse_enum(AgeGroup, data.get("age_group"))
        archetype = _parse_enum(VoiceArchetype, data.get("archetype"))
        raw_conf = data.get("confidence", 0.0)
        confidence = float(raw_conf) if isinstance(raw_conf, (int, float)) else 0.0
        source = str(data.get("source") or "heuristic")
        return cls(
            gender=gender,
            age_group=age_group,
            archetype=archetype,
            confidence=confidence,
            source=source,
        )


def _parse_enum(enum_cls: type[Any], value: Any) -> Any:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return enum_cls(value.strip().lower())
    except ValueError:
        return None


# Curated age / archetype overrides for iconic Genshin characters
_CURATED_CHILD_LOWER: frozenset[str] = frozenset(
    {
        "paimon",
        "klee",
        "qiqi",
        "diona",
        "sayu",
        "yaoyao",
        "nahida",
        "sigewinne",
        "kachina",
        "timmie",
        "flora",
        "teucer",
        "little meng",
        "little lulu",
        "little fei",
        "派蒙",
        "可莉",
        "七七",
        "迪奥娜",
        "早柚",
        "瑶瑶",
        "纳西妲",
        "希格雯",
        "卡齐娜",
    }
)

_CURATED_ELDER_LOWER: frozenset[str] = frozenset(
    {
        "madame ping",
        "granny ruoxin",
        "pulcinella",
        "pierro",
        "萍姥姥",
    }
)

_CHILD_CUE_RE = re.compile(r"\b(?:little|kid|child|boy|girl|youngster|kiddo)\b", re.IGNORECASE)
_ELDER_CUE_RE = re.compile(
    r"\b(?:granny|grandma|grandpa|grandmother|grandfather|elder|old\s+man|old\s+woman|madame)\b",
    re.IGNORECASE,
)
_SOLDIER_CUE_RE = re.compile(
    r"\b(?:captain|sergeant|lieutenant|general|knight|guard|millelith|soldier|officer|commander|skirmisher|druzhna)\b",
    re.IGNORECASE,
)
_NOBLE_CUE_RE = re.compile(
    r"\b(?:lady|lord|duke|duchess|baron|count|princess|prince|queen|king|your\s+grace|archon)\b",
    re.IGNORECASE,
)
_SCHOLAR_CUE_RE = re.compile(
    r"\b(?:professor|researcher|scholar|sage|archivist|doctor|librarian|alchemist|scribe)\b",
    re.IGNORECASE,
)
_BEAST_CUE_RE = re.compile(
    r"\b(?:bear|grizzly|wolf|lion|tiger|dragon|vishap|saurian|boar|beast|hound|fox|cat|dog|owl|crow|bird)\b",
    re.IGNORECASE,
)
_DWARF_CUE_RE = re.compile(
    r"\b(?:dwarf|dwarven|domovoy|gnome|kobold|goblin|miner\s+folk)\b",
    re.IGNORECASE,
)
_SPRITE_CUE_RE = re.compile(
    r"\b(?:aranara|melusine|pari|seelie|sprite|fairy|pixie|imp|wisp|critter|slime|fungi|mushroom)\b",
    re.IGNORECASE,
)
_AUTOMATON_CUE_RE = re.compile(
    r"\b(?:meka|automaton|clockwork|robot|construct|golem|unit\s+\d+|karkata|seymour|ruin\s+guard|machine)\b",
    re.IGNORECASE,
)
_OMINOUS_CUE_RE = re.compile(
    r"\b(?:abyss|lector|herald|specter|phantom|wraith|shadow|ancient\s+voice|ominous|demon|curse|evil\s+spirit)\b",
    re.IGNORECASE,
)

_VISION_PROMPT = """You are casting a voice actor for an unvoiced RPG dialogue line in Genshin Impact.
Look CAREFULLY at the game screenshot to identify the character who is CURRENTLY SPEAKING.

Speaker Name: {speaker}
Speaker Title: {title}
Dialogue Line: {dialogue}

Rules for identifying the speaking character:
- IGNORE the Traveler (blonde anime protagonist in white/gold outfit) and Paimon (small floating white-haired fairy with a dark starry cape), UNLESS Speaker Name is literally Paimon or Traveler.
- Identify the OTHER character on screen who is speaking, and FIRST describe their exact visual appearance in `visual_notes` (species, hair color/style, crown/outfit/armor, gender presentation, apparent age).
- Do NOT guess gender or species from an unusual/foreign name alone if the character is visible on screen!
- If the speaking character is NOT clearly visible on screen (e.g. a scenery shot, empty room, or off-camera voice), set `speaker_visible` to false and lower `confidence` (<= 0.45).
- Choose a non-human archetype ONLY when the visible speaker CLEARLY IS that creature (never for humanoid anime/elf characters):
  - "beast": ONLY actual animals or monsters (bears, dragons, wolves, Saurians, cats, dogs, birds) — NEVER humanoid characters.
  - "dwarf": ONLY stout bearded/folk dwarfs or Domovoy miners (NOT small anime girls or elf princesses).
  - "sprite": tiny non-human magical spirits (Aranara, Melusines, Pari, floating critters).
  - "automaton": visible robots, clockwork meka, mechanical constructs.
  - "ominous": dark ancient spirits, Abyssal monsters, ghostly/sinister disembodied entities.
- For humanoid/anime/elf characters (including small royal/pointed-ear characters), choose the best human archetype ("noble", "bright", "warm", "calm", "scholar", "soldier", "gruff", "neutral") plus accurate `gender` and `age_group` ("child", "young", "adult", "elder").
- Pay attention to gendered pronouns or titles in name/dialogue ("he/his/Mr." -> male, "she/her/Ms./Princess" -> female).

Return ONLY a single valid JSON object with these exact keys in this order:
{{
  "visual_notes": "1 short sentence describing the speaking character visible in the screenshot (or 'Speaker not clearly visible')",
  "speaker_visible": true,
  "gender": "female" | "male" | "unknown",
  "age_group": "child" | "young" | "adult" | "elder",
  "archetype": "bright" | "warm" | "noble" | "soldier" | "scholar" | "gruff" | "calm" | "neutral" | "beast" | "dwarf" | "sprite" | "automaton" | "ominous",
  "confidence": 0.0 to 1.0
}}
"""


def _read_dotenv_value(path: Path, key: str) -> str:
    if not path.is_file():
        return ""
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key:
                return v.strip().strip("\"'")
    except OSError:
        return ""
    return ""


def load_env_setting(name: str, default: str = "") -> str:
    """Resolve a setting from ``os.environ``, ``~/.genshin-quest-voice-over/.env``, or repo ``.env``."""
    direct = os.environ.get(name, "").strip()
    if direct:
        return direct
    repo_root = Path(__file__).resolve().parents[3]
    for candidate in (get_app_dir() / ".env", repo_root / ".env", Path.cwd() / ".env"):
        val = _read_dotenv_value(candidate, name)
        if val:
            return val
    return default


def has_gemini_api_key() -> bool:
    """Return True if a non-empty ``GEMINI_API_KEY`` is available."""
    return bool(load_env_setting("GEMINI_API_KEY"))


def get_character_profiles_path() -> Path:
    """Return ``~/.genshin-quest-voice-over/character-profiles.json``."""
    return get_app_dir() / PROFILE_FILE_NAME


def load_character_profiles() -> dict[str, CharacterProfile]:
    """Load persisted character profiles; returns empty dict when missing/corrupted."""
    path = get_character_profiles_path()
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Failed to read character profiles %s: %s", path, exc)
        return {}

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("Character profiles file corrupted (%s), ignoring.", exc)
        return {}

    if not isinstance(data, dict):
        return {}
    version = data.get("version")
    if not isinstance(version, int) or version > PROFILE_FILE_VERSION:
        return {}
    raw_profiles = data.get("profiles")
    if not isinstance(raw_profiles, dict):
        return {}

    profiles: dict[str, CharacterProfile] = {}
    for speaker, entry in raw_profiles.items():
        if isinstance(speaker, str) and speaker and isinstance(entry, dict):
            profiles[speaker] = CharacterProfile.from_dict(entry)
    return profiles


def save_character_profiles(profiles: dict[str, CharacterProfile]) -> bool:
    """Atomically save character profiles to ``character-profiles.json``."""
    path = get_character_profiles_path()
    temp_path = path.with_name(_TEMP_NAME_TEMPLATE.format(name=path.name, pid=os.getpid(), token=uuid.uuid4().hex))
    payload = {
        "version": PROFILE_FILE_VERSION,
        "profiles": {speaker: profile.to_dict() for speaker, profile in profiles.items() if speaker},
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp_path, path)
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("Failed to save character profiles to %s: %s", path, exc)
        with contextlib.suppress(OSError):
            temp_path.unlink(missing_ok=True)
        return False
    return True


def infer_profile_from_text(
    speaker: str,
    *,
    title: str = "",
    dialogue: str = "",
    gender_overrides: dict[str, SpeakerGender] | None = None,
) -> CharacterProfile:
    """Fast offline character profile inference from speaker name, title, and dialogue."""
    clean_name = speaker.strip("「」『』（）《》【】“”\"' ")
    lower = clean_name.lower()
    gender = infer_gender(clean_name, gender_overrides, title=title)

    age_group: AgeGroup | None = None
    archetype: VoiceArchetype | None = None
    combined_meta = f"{clean_name} {title}".strip()

    if lower in _CURATED_CHILD_LOWER or _CHILD_CUE_RE.search(combined_meta):
        age_group = AgeGroup.CHILD
        archetype = VoiceArchetype.BRIGHT
    elif lower in _CURATED_ELDER_LOWER or _ELDER_CUE_RE.search(combined_meta):
        age_group = AgeGroup.ELDER
        archetype = VoiceArchetype.WARM

    if archetype is None:
        if _AUTOMATON_CUE_RE.search(combined_meta):
            archetype = VoiceArchetype.AUTOMATON
        elif _BEAST_CUE_RE.search(combined_meta):
            archetype = VoiceArchetype.BEAST
        elif _DWARF_CUE_RE.search(combined_meta):
            archetype = VoiceArchetype.DWARF
        elif _SPRITE_CUE_RE.search(combined_meta):
            archetype = VoiceArchetype.SPRITE
        elif _OMINOUS_CUE_RE.search(combined_meta):
            archetype = VoiceArchetype.OMINOUS
        elif _SOLDIER_CUE_RE.search(combined_meta):
            archetype = VoiceArchetype.SOLDIER
        elif _NOBLE_CUE_RE.search(combined_meta) or _NOBLE_CUE_RE.search(dialogue):
            archetype = VoiceArchetype.NOBLE
        elif _SCHOLAR_CUE_RE.search(combined_meta):
            archetype = VoiceArchetype.SCHOLAR

    return CharacterProfile(
        gender=gender,
        age_group=age_group,
        archetype=archetype,
        confidence=0.8 if (age_group is not None or archetype is not None) else (0.6 if gender is not None else 0.0),
        source="curated" if (lower in _CURATED_CHILD_LOWER or lower in _CURATED_ELDER_LOWER) else "heuristic",
    )


def _encode_frame_jpeg_b64(frame: Any) -> str | None:
    """Downscale a BGR numpy frame to <=768px and JPEG-encode as base64."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None

    h, w = frame.shape[:2]
    long_side = max(h, w)
    img = frame
    if long_side > _VISION_MAX_SIDE:
        scale = _VISION_MAX_SIDE / long_side
        img = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)

    ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return None
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            return obj[0]
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


def classify_with_gemini_vision(
    frame: Any,
    speaker: str,
    *,
    title: str = "",
    dialogue: str = "",
) -> CharacterProfile | None:
    """Classify speaker traits using Google AI Studio's Gemini Flash vision REST API.

    Passes the API key via the ``x-goog-api-key`` header (never in the URL) so
    errors never leak credentials into logs.
    """
    api_key = load_env_setting("GEMINI_API_KEY")
    if not api_key:
        return None

    image_b64 = _encode_frame_jpeg_b64(frame)
    if not image_b64:
        return None

    model = load_env_setting("GEMINI_VISION_MODEL", DEFAULT_GEMINI_VISION_MODEL)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    prompt = _VISION_PROMPT.format(
        speaker=speaker or "(unknown)",
        title=title or "(none)",
        dialogue=(dialogue[:240] if dialogue else "(none)"),
    )
    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": image_b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
            "User-Agent": "genshin-quest-voice-over",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=_GEMINI_TIMEOUT_SECONDS) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        logger.warning("Gemini Vision HTTP %d for speaker '%s'; falling back to heuristics.", exc.code, speaker)
        return None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        logger.warning("Gemini Vision request failed for speaker '%s': %s", speaker, exc)
        return None

    try:
        text_out = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError):
        logger.warning("Unexpected Gemini Vision response structure for speaker '%s'.", speaker)
        return None

    parsed = _extract_json_object(str(text_out))
    if parsed is None:
        logger.warning("Could not parse JSON from Gemini Vision response for '%s'.", speaker)
        return None

    raw_conf = parsed.get("confidence", 0.0)
    confidence = float(raw_conf) if isinstance(raw_conf, (int, float)) else 0.0
    speaker_visible = parsed.get("speaker_visible", True)
    visual_notes = str(parsed.get("visual_notes") or "").strip()
    archetype = _parse_enum(VoiceArchetype, parsed.get("archetype"))

    # Guard against hallucinated creature voices when the speaker wasn't actually visible on screen
    if speaker_visible is False:
        confidence = min(confidence, 0.45)
        if archetype in FANTASY_ARCHETYPES:
            archetype = None

    if visual_notes:
        logger.info(
            "Gemini Vision notes for '%s' (visible=%s, conf=%.2f): %s",
            speaker,
            speaker_visible,
            confidence,
            visual_notes[:180],
        )
    return CharacterProfile(
        gender=_parse_enum(SpeakerGender, parsed.get("gender")),
        age_group=_parse_enum(AgeGroup, parsed.get("age_group")),
        archetype=archetype,
        confidence=confidence,
        source="gemini-vision",
    )


def cast_character(
    speaker: str,
    *,
    title: str = "",
    dialogue: str = "",
    frame: Any = None,
    gender_overrides: dict[str, SpeakerGender] | None = None,
    allow_vision: bool = True,
) -> CharacterProfile:
    """Resolve and cache a character's vocal profile (once per new speaker).

    Checks persisted ``character-profiles.json`` first; if absent, combines offline
    heuristics with optional Gemini Vision classification and persists the result.
    """
    if not speaker:
        return CharacterProfile()

    with _PROFILE_LOCK:
        profiles = load_character_profiles()
        cached = profiles.get(speaker)
        if cached is None:
            canon = canonical_speaker_key(speaker)
            if canon:
                for existing_name, existing_prof in profiles.items():
                    if canonical_speaker_key(existing_name) == canon:
                        cached = existing_prof
                        break
        if cached is not None:
            # Always honor any newer user gender override
            override_gender = infer_gender(speaker, gender_overrides, title=title) if gender_overrides else None
            if (
                override_gender is not None
                and gender_overrides
                and (speaker in gender_overrides or speaker.lower() in {k.lower() for k in gender_overrides})
            ):
                return CharacterProfile(
                    gender=override_gender,
                    age_group=cached.age_group,
                    archetype=cached.archetype,
                    confidence=1.0,
                    source="override",
                )
            return cached

    heuristic = infer_profile_from_text(
        speaker,
        title=title,
        dialogue=dialogue,
        gender_overrides=gender_overrides,
    )

    result = heuristic
    if allow_vision and frame is not None and heuristic.source != "curated" and has_gemini_api_key():
        vision = classify_with_gemini_vision(frame, speaker, title=title, dialogue=dialogue)
        if vision is not None and vision.confidence >= _VISION_MIN_CONFIDENCE:
            # User gender override always wins; otherwise trust Gemini Vision when confident
            has_user_override = bool(
                gender_overrides
                and (speaker in gender_overrides or speaker.lower() in {k.lower() for k in gender_overrides})
            )
            final_gender = heuristic.gender if has_user_override else (vision.gender or heuristic.gender)
            result = CharacterProfile(
                gender=final_gender,
                age_group=vision.age_group or heuristic.age_group,
                archetype=vision.archetype or heuristic.archetype,
                confidence=vision.confidence,
                source="gemini-vision",
            )
            logger.info(
                "Gemini Vision cast '%s': gender=%s age=%s archetype=%s (conf=%.2f)",
                speaker,
                result.gender.value if result.gender else "unknown",
                result.age_group.value if result.age_group else "unknown",
                result.archetype.value if result.archetype else "neutral",
                result.confidence,
            )

    with _PROFILE_LOCK:
        merged = load_character_profiles()
        merged[speaker] = result
        save_character_profiles(merged)

    return result
