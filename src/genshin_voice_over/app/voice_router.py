"""按说话人分配 TTS 音色。

把 OCR 识别出的说话人名字解析为具体音色标识，供 TTS 合成时临时覆盖全局
默认音色，使不同 NPC 尽量用不同声音朗读。

设计要点：
- **稳定哈希**：用 ``hashlib.sha256`` 而非内置 ``hash()``。后者受
  ``PYTHONHASHSEED`` 随机化影响，同一名字在不同进程会得到不同结果，会让
  持久化映射表失去意义。
- **碰撞顺延**：哈希定位的音色若已被其他说话人占用，则在池中循环找第一个
  空闲音色；池全部分配完时回到哈希位接受碰撞。
- **持久化**：新增的分配写入独立映射文件（见 ``voice_map_store``），使同一
  NPC 跨会话保持同一音色；写入失败仅告警，内存映射继续生效。
- **默认音色不参与分配**：玩家/旁白（无名字标签）用全局默认音色，NPC 不会
  被分到与主角相同的声音。
- **性别相符优先**：能推断出说话人性别时，只在同性别的音色子池中挑选（见
  ``speaker_gender``）；推断不出则退回全部音色，行为与不加性别约束时一致。
  子池耗尽时**留在同性别内接受碰撞**——让两位女角色共用一个女声，也好过
  给女角色配上男声。

本模块只做策略与状态管理，不做网络 IO；持久化委托给 ``voice_map_store``，
性别推断委托给 ``speaker_gender``。
"""

from __future__ import annotations

import hashlib
import logging
import threading
from dataclasses import dataclass
from typing import Any

from genshin_voice_over.app.character_caster import (
    FANTASY_ARCHETYPES,
    AgeGroup,
    CharacterProfile,
    VoiceArchetype,
    canonical_speaker_key,
    cast_character,
)
from genshin_voice_over.app.speaker_gender import SpeakerGender, load_gender_overrides
from genshin_voice_over.app.voice_map_store import DEFAULT_VOICE_MAP_BACKEND, load_voice_map, save_voice_map

logger = logging.getLogger(__name__)

# 音色映射「读取 → 合并 → 写回」的进程内互斥锁。
# Web 端每个 /api/voice 请求都会新建一个路由器并各自持有一份映射快照，并发
# 请求若各自直接写回，后写的会整体覆盖先写的分配。加锁并在锁内重读快照可避免
# 丢失更新。仅保护本进程内并发——跨进程（CLI 与 GUI 同时运行）仍可能相互覆盖，
# 但那只会让某个说话人重新分配一次，不影响合成结果。
_MAP_LOCK = threading.Lock()


def _edit_distance_within(a: str, b: str, max_dist: int) -> bool:
    """Return True if Levenshtein edit distance between ``a`` and ``b`` is ``<= max_dist``."""
    if max_dist <= 0:
        return a == b
    if abs(len(a) - len(b)) > max_dist:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr.append(val)
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return False
        prev = curr
    return prev[-1] <= max_dist


def _max_fuzzy_speaker_distance(key: str) -> int:
    """Allowed edit distance for OCR-glitched speaker names (0 for short <5-char names)."""
    if len(key) < 5:
        return 0
    if len(key) < 10:
        return 1
    return 2


def _max_fuzzy_character_distance(slug: str) -> int:
    """Slightly wider fuzzy tolerance for exact named-character clips (e.g. ``char/paimon``).

    Catches 2-char OCR glitches on glowing gold banners (``Pairnon``, ``Ralmon``,
    ``Paim0n``, ``Palmn``) without risking cross-speaker collisions in the small ``char/*`` map.
    """
    if len(slug) < 4:
        return 0
    if len(slug) < 6:
        return 1
    return 2


_SPEAKER_NOISE_EDGE_CHARS = " \t\r\n&!-:;,.~*_|/\\'`\"•·▪▸►"


@dataclass(frozen=True)
class CuratedVoice:
    """内置精选音色条目。

    Attributes:
        voice: 音色标识。
        gender: 该音色的性别，用于为说话人挑选性别相符的音色。
        age_group: 音色适合的年龄段（child / young / adult / elder）。
        archetypes: 音色适合的角色气质标签（noble / soldier / bright / scholar 等）。
    """

    voice: str
    gender: SpeakerGender
    age_group: AgeGroup = AgeGroup.ADULT
    archetypes: tuple[VoiceArchetype, ...] = ()


# 内置精选的中文音色池。
#
# 本清单于 2026-09 实际拉取 Edge TTS 音色列表校验过：当时整个中文语系只有
# 14 个音色（zh-CN 标准 6 个、zh-CN 方言 2 个、zh-HK 3 个、zh-TW 3 个），
# 远少于早期估计；许多曾在文档中出现过的名字（Xiaohan / Xiaomeng / Yunfan 等）
# 实际并不存在。构造时还会再与运行时 available_voices 取交集，双保险。
#
# 收录范围：zh-CN 标准普通话音色 + zh-TW 台湾国语音色（同为普通话，仅轻微口音，
# 纳入以扩充池容量并改善性别比例）。刻意排除两类——zh-CN 方言音色
# （liaoning-Xiaobei / shaanxi-Xiaoni）会让 NPC 听起来像地方角色；zh-HK 音色
# 是粤语，与普通话不通，无法用于对白朗读。
CURATED_ZH_VOICES: tuple[CuratedVoice, ...] = (
    # zh-CN 标准普通话
    CuratedVoice("zh-CN-XiaoyiNeural", SpeakerGender.FEMALE),  # 活泼
    CuratedVoice("zh-CN-YunxiNeural", SpeakerGender.MALE),  # 明快
    CuratedVoice("zh-CN-YunyangNeural", SpeakerGender.MALE),  # 沉稳
    CuratedVoice("zh-CN-YunjianNeural", SpeakerGender.MALE),  # 浑厚
    CuratedVoice("zh-CN-YunxiaNeural", SpeakerGender.MALE),  # 少年
    # zh-TW 台湾国语
    CuratedVoice("zh-TW-HsiaoChenNeural", SpeakerGender.FEMALE),  # 温和
    CuratedVoice("zh-TW-HsiaoYuNeural", SpeakerGender.FEMALE),  # 明亮
    CuratedVoice("zh-TW-YunJheNeural", SpeakerGender.MALE),  # 沉稳
)

# Curated English Edge TTS voice pool (en-US & en-GB), verified against live Edge TTS.
CURATED_EN_VOICES: tuple[CuratedVoice, ...] = (
    # en-US
    CuratedVoice("en-US-JennyNeural", SpeakerGender.FEMALE, AgeGroup.YOUNG, (VoiceArchetype.WARM, VoiceArchetype.CALM)),
    CuratedVoice("en-US-AriaNeural", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.NOBLE, VoiceArchetype.CALM)),
    CuratedVoice("en-US-AvaNeural", SpeakerGender.FEMALE, AgeGroup.YOUNG, (VoiceArchetype.BRIGHT, VoiceArchetype.WARM)),
    CuratedVoice(
        "en-US-EmmaNeural", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.WARM, VoiceArchetype.SCHOLAR)
    ),
    CuratedVoice("en-US-MichelleNeural", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.SOLDIER,)),
    CuratedVoice("en-US-AnaNeural", SpeakerGender.FEMALE, AgeGroup.CHILD, (VoiceArchetype.BRIGHT,)),
    CuratedVoice("en-US-GuyNeural", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.WARM, VoiceArchetype.CALM)),
    CuratedVoice("en-US-AndrewNeural", SpeakerGender.MALE, AgeGroup.YOUNG, (VoiceArchetype.WARM,)),
    CuratedVoice(
        "en-US-BrianNeural", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.CALM, VoiceArchetype.SCHOLAR)
    ),
    CuratedVoice(
        "en-US-ChristopherNeural", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.SOLDIER, VoiceArchetype.NOBLE)
    ),
    CuratedVoice(
        "en-US-EricNeural", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.GRUFF, VoiceArchetype.SOLDIER)
    ),
    CuratedVoice("en-US-RogerNeural", SpeakerGender.MALE, AgeGroup.ELDER, (VoiceArchetype.GRUFF, VoiceArchetype.WARM)),
    CuratedVoice("en-US-SteffanNeural", SpeakerGender.MALE, AgeGroup.YOUNG, (VoiceArchetype.BRIGHT,)),
    # en-GB
    CuratedVoice(
        "en-GB-SoniaNeural", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.NOBLE, VoiceArchetype.SCHOLAR)
    ),
    CuratedVoice(
        "en-GB-LibbyNeural", SpeakerGender.FEMALE, AgeGroup.YOUNG, (VoiceArchetype.BRIGHT, VoiceArchetype.WARM)
    ),
    CuratedVoice("en-GB-MaisieNeural", SpeakerGender.FEMALE, AgeGroup.CHILD, (VoiceArchetype.BRIGHT,)),
    CuratedVoice(
        "en-GB-RyanNeural", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.NOBLE, VoiceArchetype.SOLDIER)
    ),
    CuratedVoice(
        "en-GB-ThomasNeural", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.SCHOLAR, VoiceArchetype.CALM)
    ),
)

# Curated Kokoro-82M English voice pool (verified against voices-v1.0.bin: 15 female, 12 male).
CURATED_KOKORO_EN_VOICES: tuple[CuratedVoice, ...] = (
    # American English Female
    CuratedVoice("af_heart", SpeakerGender.FEMALE, AgeGroup.YOUNG, (VoiceArchetype.WARM, VoiceArchetype.BRIGHT)),
    CuratedVoice("af_bella", SpeakerGender.FEMALE, AgeGroup.YOUNG, (VoiceArchetype.WARM, VoiceArchetype.CALM)),
    CuratedVoice("af_aoede", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.NOBLE, VoiceArchetype.SOLDIER)),
    CuratedVoice("af_kore", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.SOLDIER,)),
    CuratedVoice("af_nicole", SpeakerGender.FEMALE, AgeGroup.CHILD, (VoiceArchetype.BRIGHT, VoiceArchetype.CALM)),
    CuratedVoice("af_nova", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.CALM, VoiceArchetype.SCHOLAR)),
    CuratedVoice("af_sarah", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.WARM,)),
    CuratedVoice("af_sky", SpeakerGender.FEMALE, AgeGroup.CHILD, (VoiceArchetype.BRIGHT,)),
    CuratedVoice("af_jessica", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.SOLDIER, VoiceArchetype.NOBLE)),
    CuratedVoice("af_river", SpeakerGender.FEMALE, AgeGroup.YOUNG, (VoiceArchetype.CALM,)),
    CuratedVoice("af_alloy", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.NEUTRAL,)),
    # British English Female
    CuratedVoice("bf_emma", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.NOBLE, VoiceArchetype.SCHOLAR)),
    CuratedVoice("bf_isabella", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.NOBLE, VoiceArchetype.WARM)),
    CuratedVoice("bf_alice", SpeakerGender.FEMALE, AgeGroup.ELDER, (VoiceArchetype.WARM, VoiceArchetype.SCHOLAR)),
    CuratedVoice("bf_lily", SpeakerGender.FEMALE, AgeGroup.YOUNG, (VoiceArchetype.BRIGHT,)),
    # American English Male
    CuratedVoice("am_adam", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.SOLDIER, VoiceArchetype.GRUFF)),
    CuratedVoice("am_michael", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.WARM, VoiceArchetype.CALM)),
    CuratedVoice("am_fenrir", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.GRUFF, VoiceArchetype.SOLDIER)),
    CuratedVoice("am_liam", SpeakerGender.MALE, AgeGroup.YOUNG, (VoiceArchetype.BRIGHT, VoiceArchetype.WARM)),
    CuratedVoice("am_echo", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.CALM,)),
    CuratedVoice("am_eric", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.WARM,)),
    CuratedVoice("am_onyx", SpeakerGender.MALE, AgeGroup.ELDER, (VoiceArchetype.GRUFF, VoiceArchetype.NOBLE)),
    CuratedVoice("am_puck", SpeakerGender.MALE, AgeGroup.CHILD, (VoiceArchetype.BRIGHT,)),
    # British English Male
    CuratedVoice("bm_george", SpeakerGender.MALE, AgeGroup.ELDER, (VoiceArchetype.SCHOLAR, VoiceArchetype.NOBLE)),
    CuratedVoice("bm_daniel", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.NOBLE, VoiceArchetype.SCHOLAR)),
    CuratedVoice("bm_fable", SpeakerGender.MALE, AgeGroup.YOUNG, (VoiceArchetype.BRIGHT,)),
    CuratedVoice("bm_lewis", SpeakerGender.MALE, AgeGroup.ELDER, (VoiceArchetype.CALM, VoiceArchetype.SCHOLAR)),
)

# Curated ElevenLabs premade English voice pool with gender, age, and archetype metadata.
# Custom cloned voices on the user's account (e.g. char/paimon) are discovered automatically
# at runtime and kept out of the generic NPC pool so exact character routing works cleanly.
CURATED_ELEVENLABS_EN_VOICES: tuple[CuratedVoice, ...] = (
    # Female
    CuratedVoice("el_jessica", SpeakerGender.FEMALE, AgeGroup.CHILD, (VoiceArchetype.BRIGHT, VoiceArchetype.WARM)),
    CuratedVoice("el_laura", SpeakerGender.FEMALE, AgeGroup.YOUNG, (VoiceArchetype.BRIGHT,)),
    CuratedVoice("el_sarah", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.CALM, VoiceArchetype.WARM)),
    CuratedVoice("el_bella", SpeakerGender.FEMALE, AgeGroup.YOUNG, (VoiceArchetype.WARM, VoiceArchetype.BRIGHT)),
    CuratedVoice("el_alice", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.SCHOLAR, VoiceArchetype.NOBLE)),
    CuratedVoice("el_matilda", SpeakerGender.FEMALE, AgeGroup.ADULT, (VoiceArchetype.SCHOLAR, VoiceArchetype.CALM)),
    CuratedVoice("el_lily", SpeakerGender.FEMALE, AgeGroup.ELDER, (VoiceArchetype.NOBLE, VoiceArchetype.WARM)),
    # Male
    CuratedVoice("el_liam", SpeakerGender.MALE, AgeGroup.CHILD, (VoiceArchetype.BRIGHT,)),
    CuratedVoice("el_will", SpeakerGender.MALE, AgeGroup.YOUNG, (VoiceArchetype.WARM, VoiceArchetype.CALM)),
    CuratedVoice("el_harry", SpeakerGender.MALE, AgeGroup.YOUNG, (VoiceArchetype.SOLDIER, VoiceArchetype.GRUFF)),
    CuratedVoice("el_charlie", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.SOLDIER, VoiceArchetype.WARM)),
    CuratedVoice("el_callum", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.GRUFF,)),
    CuratedVoice("el_adam", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.SOLDIER, VoiceArchetype.GRUFF)),
    CuratedVoice("el_eric", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.WARM, VoiceArchetype.CALM)),
    CuratedVoice("el_chris", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.WARM,)),
    CuratedVoice("el_roger", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.CALM,)),
    CuratedVoice("el_daniel", SpeakerGender.MALE, AgeGroup.ADULT, (VoiceArchetype.SCHOLAR, VoiceArchetype.NOBLE)),
    CuratedVoice("el_george", SpeakerGender.MALE, AgeGroup.ELDER, (VoiceArchetype.WARM, VoiceArchetype.SCHOLAR)),
    CuratedVoice("el_brian", SpeakerGender.MALE, AgeGroup.ELDER, (VoiceArchetype.CALM, VoiceArchetype.NOBLE)),
    CuratedVoice("el_bill", SpeakerGender.MALE, AgeGroup.ELDER, (VoiceArchetype.CALM, VoiceArchetype.WARM)),
)


def normalize_character_slug(name: str) -> str:
    """Normalize a speaker name or filename stem into a space-insensitive lookup key."""
    return canonical_speaker_key(name)


def _is_placeholder_speaker(speaker: str) -> bool:
    """Return True for non-identifying mystery/symbol placeholders such as ``'???'`` or ``'...'``."""
    canon = canonical_speaker_key(speaker)
    return not canon or canon == "unknown"


def _infer_chatterbox_voice_meta(voice_name: str) -> tuple[AgeGroup, tuple[VoiceArchetype, ...]]:
    """Infer age group and archetypes from a Chatterbox reference ``.wav`` filename."""
    lower = voice_name.lower()
    if any(tok in lower for tok in ("child", "kid", "ana", "maisie", "puck", "sky")):
        age = AgeGroup.CHILD
    elif any(tok in lower for tok in ("elder", "old", "roger", "alice", "granny", "grandpa", "george")):
        age = AgeGroup.ELDER
    elif any(tok in lower for tok in ("young", "heart", "bella", "lily", "liam")):
        age = AgeGroup.YOUNG
    else:
        age = AgeGroup.ADULT

    archetypes: list[VoiceArchetype] = []
    if any(tok in lower for tok in ("noble", "emma", "isabella", "aoede", "sonia", "refined")):
        archetypes.append(VoiceArchetype.NOBLE)
    if any(tok in lower for tok in ("soldier", "fenrir", "adam", "aoede", "guard", "knight", "firm")):
        archetypes.append(VoiceArchetype.SOLDIER)
    if any(tok in lower for tok in ("gruff", "fenrir", "roger", "onyx", "deep")):
        archetypes.append(VoiceArchetype.GRUFF)
    if any(tok in lower for tok in ("scholar", "george", "daniel", "lewis", "alice", "clear")):
        archetypes.append(VoiceArchetype.SCHOLAR)
    if any(tok in lower for tok in ("bright", "sky", "child", "ana", "maisie", "puck", "happy", "lively")):
        archetypes.append(VoiceArchetype.BRIGHT)
    if any(tok in lower for tok in ("warm", "heart", "bella", "michael", "elder", "gentle")):
        archetypes.append(VoiceArchetype.WARM)
    if any(tok in lower for tok in ("calm", "lewis", "daniel", "soft")):
        archetypes.append(VoiceArchetype.CALM)
    # Non-human / fantasy archetypes
    if any(tok in lower for tok in ("beast", "bear", "dragon")):
        archetypes.append(VoiceArchetype.BEAST)
    if any(tok in lower for tok in ("dwarf", "domovoy", "gnome")):
        archetypes.append(VoiceArchetype.DWARF)
    if any(tok in lower for tok in ("sprite", "critter", "fairy", "aranara", "melusine")):
        archetypes.append(VoiceArchetype.SPRITE)
    if any(tok in lower for tok in ("automaton", "meka", "robot", "construct")):
        archetypes.append(VoiceArchetype.AUTOMATON)
    if any(tok in lower for tok in ("ominous", "abyss", "wraith", "spirit")):
        archetypes.append(VoiceArchetype.OMINOUS)
    return age, tuple(archetypes)


_CURATED_POOLS_BY_LANG: dict[str, tuple[CuratedVoice, ...]] = {
    "zh": CURATED_ZH_VOICES,
    "en": CURATED_EN_VOICES,
}


def _voice_language_prefix(voice: str) -> str:
    """Extract the lowercase language prefix from an Edge TTS voice name (e.g. 'en-US-JennyNeural' -> 'en')."""
    head, sep, _ = voice.strip().partition("-")
    return head.lower() if sep and head else ""


def curated_voices_for_language(default_voice: str, *, backend: str = DEFAULT_VOICE_MAP_BACKEND) -> list[str]:
    """Return all curated voices (including ``default_voice``) for the active backend and language.

    Used by the GUI Voice Profiles Manager to populate dropdown options without
    requiring a live network/model load first.
    """
    if backend == "kokoro":
        voices = [entry.voice for entry in CURATED_KOKORO_EN_VOICES]
        if default_voice and default_voice not in voices and "_" in default_voice:
            voices.insert(0, default_voice)
        return voices

    if backend == "elevenlabs":
        voices = [entry.voice for entry in CURATED_ELEVENLABS_EN_VOICES]
        if "el_river" not in voices:
            voices.append("el_river")
        if "char/paimon" not in voices:
            voices.append("char/paimon")
        if default_voice and default_voice not in voices and (default_voice.startswith(("el_", "char/"))):
            voices.insert(0, default_voice)
        return voices

    if backend in ("chatterbox", "qwen"):
        from genshin_voice_over.tts.backends.chatterbox_engine import (
            DEFAULT_CHATTERBOX_VOICE,
            list_all_local_chatterbox_voices,
        )

        voices = list_all_local_chatterbox_voices()
        if not voices:
            voices = [DEFAULT_CHATTERBOX_VOICE]
        if default_voice and default_voice not in voices and "-" not in default_voice:
            voices.insert(0, default_voice)
        return voices

    lang = _voice_language_prefix(default_voice)
    curated = _CURATED_POOLS_BY_LANG.get(lang, CURATED_EN_VOICES)
    voices = [entry.voice for entry in curated]
    if default_voice and default_voice not in voices:
        voices.insert(0, default_voice)
    return voices


@dataclass(frozen=True)
class VoiceAssignment:
    """一次音色解析的结果。

    Attributes:
        voice: 实际用于合成的音色标识。
        is_default: 是否回退到了全局默认音色（无说话人、音色池为空或功能关闭）。
        assigned_new: 本次是否为该说话人新分配了音色（用于决定是否持久化）。
    """

    voice: str
    is_default: bool = False
    assigned_new: bool = False


class SpeakerVoiceRouter:
    """把说话人名字解析为 TTS 音色。

    生命周期：构造（读取已有映射、计算音色池）→ resolve() 循环。

    Attributes:
        pool: 当前实际参与分配的音色池，已剔除全局默认音色。
    """

    def __init__(
        self,
        default_voice: str,
        available_voices: list[str] | None = None,
        *,
        enabled: bool = True,
        backend: str = DEFAULT_VOICE_MAP_BACKEND,
        vision_casting: bool = True,
    ) -> None:
        """构造路由器并计算可用音色池。"""
        self._default_voice = default_voice
        self._enabled = enabled
        self._backend = backend
        self._vision_casting = vision_casting
        self._character_voices: dict[str, str] = self._build_character_voices(available_voices, backend=backend)
        self._pool = self._build_pool(default_voice, available_voices, backend=backend)
        all_curated = (
            *CURATED_ZH_VOICES,
            *CURATED_EN_VOICES,
            *CURATED_KOKORO_EN_VOICES,
            *CURATED_ELEVENLABS_EN_VOICES,
        )
        self._genders: dict[str, SpeakerGender] = {entry.voice: entry.gender for entry in all_curated}
        self._ages: dict[str, AgeGroup] = {entry.voice: entry.age_group for entry in all_curated}
        self._archetypes: dict[str, tuple[VoiceArchetype, ...]] = {
            entry.voice: entry.archetypes for entry in all_curated
        }
        if backend in ("chatterbox", "qwen", "elevenlabs"):
            from genshin_voice_over.tts.backends.chatterbox_engine import infer_chatterbox_voice_gender

            for voice_name in self._pool:
                if backend == "elevenlabs" and not voice_name.startswith("fantasy/"):
                    continue
                stem = voice_name[len("fantasy/") :] if voice_name.startswith("fantasy/") else voice_name
                inferred_g = infer_chatterbox_voice_gender(stem)
                if inferred_g is not None:
                    self._genders[voice_name] = inferred_g
                age, archetypes = _infer_chatterbox_voice_meta(stem)
                self._ages[voice_name] = age
                self._archetypes[voice_name] = archetypes
        self._gender_overrides = load_gender_overrides()
        self._mapping: dict[str, str] = load_voice_map(backend=backend) or {}
        self._drop_stale_entries()
        logger.info(
            "Speaker voice router ready: enabled=%s, backend=%s, vision_casting=%s, default=%s, pool_size=%d, character_voices=%d, known_speakers=%d, gender_overrides=%d",
            enabled,
            backend,
            vision_casting,
            default_voice,
            len(self._pool),
            len(self._character_voices),
            len(self._mapping),
            len(self._gender_overrides),
        )

    @staticmethod
    def _build_character_voices(
        available_voices: list[str] | None,
        *,
        backend: str = DEFAULT_VOICE_MAP_BACKEND,
    ) -> dict[str, str]:
        """Extract exact named-character clips (``char/<name>``) into a normalized slug lookup."""
        if backend not in ("chatterbox", "qwen", "elevenlabs"):
            return {}
        if available_voices is not None:
            raw = [v for v in available_voices if v.startswith("char/")]
        elif backend == "elevenlabs":
            raw = []
        else:
            from genshin_voice_over.tts.backends.chatterbox_engine import list_local_chatterbox_character_voices

            raw = list_local_chatterbox_character_voices()
        mapping: dict[str, str] = {}
        for voice_id in raw:
            slug = normalize_character_slug(voice_id[5:])
            if slug:
                mapping[slug] = voice_id
        return mapping

    @property
    def pool(self) -> list[str]:
        """当前实际参与分配的音色池（已剔除全局默认音色）。"""
        return list(self._pool)

    @staticmethod
    def _build_pool(
        default_voice: str,
        available_voices: list[str] | None,
        *,
        backend: str = DEFAULT_VOICE_MAP_BACKEND,
    ) -> list[str]:
        """构造实际参与分配的音色池。

        取「内置精选 ∩ 运行时可用」，再剔除全局默认音色。与运行时列表取交集
        可保证音色一定有效（Edge 的音色清单会随版本变化）。

        Args:
            default_voice: 全局默认音色，不参与分配。
            available_voices: 引擎报告的可用音色；None 或空时跳过交集。
            backend: TTS 后端标识（"edge" / "kokoro" 等）。

        Returns:
            参与分配的音色列表，顺序与精选池一致。
        """
        if backend == "kokoro":
            candidates = [entry.voice for entry in CURATED_KOKORO_EN_VOICES if entry.voice != default_voice]
            if available_voices:
                available = set(available_voices)
                candidates = [v for v in candidates if v in available]
            if not candidates:
                logger.warning(
                    "No usable Kokoro voice in pool (default=%s, available=%d); speaker voice switching disabled.",
                    default_voice,
                    len(available_voices or []),
                )
            return candidates

        if backend == "elevenlabs":
            candidates = [entry.voice for entry in CURATED_ELEVENLABS_EN_VOICES if entry.voice != default_voice]
            if available_voices:
                available = set(available_voices)
                candidates = [v for v in candidates if v in available]
                fantasy_voices = [v for v in available_voices if v.startswith("fantasy/") and v != default_voice]
                candidates.extend(fantasy_voices)
            if not candidates:
                logger.warning(
                    "No usable ElevenLabs voice in pool (default=%s, available=%d); speaker voice switching disabled.",
                    default_voice,
                    len(available_voices or []),
                )
            return candidates

        if backend in ("chatterbox", "qwen"):
            from genshin_voice_over.tts.backends.chatterbox_engine import list_local_chatterbox_voices

            source = list(available_voices) if available_voices else list_local_chatterbox_voices()
            # Keep dedicated named-character clips (char/*) out of the generic NPC pool
            candidates = [v for v in source if v != default_voice and not v.startswith("char/")]
            if not candidates:
                logger.warning(
                    "No usable Chatterbox voice in pool (default=%s, available=%d); speaker voice switching disabled.",
                    default_voice,
                    len(source),
                )
            return candidates

        lang = _voice_language_prefix(default_voice)
        curated = _CURATED_POOLS_BY_LANG.get(lang)
        if curated is not None:
            candidates = [entry.voice for entry in curated if entry.voice != default_voice]
            if available_voices:
                available = set(available_voices)
                candidates = [v for v in candidates if v in available]
        elif lang and available_voices:
            prefix = f"{lang}-"
            candidates = [v for v in available_voices if v.lower().startswith(prefix) and v != default_voice]
        else:
            candidates = [entry.voice for entry in CURATED_ZH_VOICES if entry.voice != default_voice]
            if available_voices:
                available = set(available_voices)
                candidates = [v for v in candidates if v in available]
        if not candidates:
            logger.warning(
                "No usable voice in pool (default=%s, available=%d); speaker voice switching disabled.",
                default_voice,
                len(available_voices or []),
            )
        return candidates

    def _drop_stale_entries(self) -> None:
        """丢弃映射值已不在当前音色池中的条目。

        音色池会随默认音色设置与 Edge 版本变化而改变，沿用失效音色会导致合成
        失败，故在启动时统一清理，让这些说话人重新分配。
        """
        valid_voices = set(self._pool) | set(self._character_voices.values())
        stale = [
            speaker
            for speaker, voice in self._mapping.items()
            if voice not in valid_voices or _is_placeholder_speaker(speaker)
        ]
        for speaker in stale:
            logger.debug("Dropping stale voice mapping for speaker %s", speaker)
            self._mapping.pop(speaker, None)

    @staticmethod
    def _stable_index(speaker: str, size: int) -> int:
        """按说话人名字计算稳定的音色池下标。

        使用 ``hashlib.sha256`` 而非内置 ``hash()``：后者受 ``PYTHONHASHSEED``
        随机化影响，同一字符串在不同进程会得到不同结果，会使持久化映射失效。
        说话人常含「」等中文标点，故显式按 UTF-8 编码。

        Args:
            speaker: 说话人名字。
            size: 音色池长度，须为正整数。

        Returns:
            音色池下标。
        """
        digest = hashlib.sha256(speaker.encode("utf-8")).digest()
        return int.from_bytes(digest, "big") % size

    def resolve(
        self,
        speaker: str,
        *,
        title: str = "",
        dialogue: str = "",
        frame: Any = None,
    ) -> VoiceAssignment:
        """解析说话人应使用的音色。

        Args:
            speaker: 说话人名字，可含「」等符号；空串表示未识别到说话人。
            title: 可选的说话人头衔（用于辅助性别与气质推断）。
            dialogue: 可选的当前对白正文（供首次角色视觉/文本定型使用）。
            frame: 可选的当前完整游戏画面帧（供首次遇见新 NPC 时可选 Gemini Vision 定型）。

        Returns:
            音色解析结果。无说话人、音色池为空或功能关闭时返回默认音色。
        """
        if (
            not self._enabled
            or not speaker
            or _is_placeholder_speaker(speaker)
            or (not self._pool and not self._character_voices)
        ):
            return VoiceAssignment(voice=self._default_voice, is_default=True)

        # Exact named-character clip (e.g. voices/chatterbox/characters/paimon.wav -> char/paimon)
        # takes priority automatically and skips Gemini Vision casting.
        char_slug = normalize_character_slug(speaker)
        exact_voice = self._character_voices.get(char_slug)
        if exact_voice is None and char_slug:
            max_dist = _max_fuzzy_character_distance(char_slug)
            if max_dist > 0:
                for known_slug, known_voice in self._character_voices.items():
                    if _edit_distance_within(char_slug, known_slug, max_dist) or (
                        len(known_slug) >= 5 and len(char_slug) <= len(known_slug) + 2 and known_slug in char_slug
                    ):
                        return VoiceAssignment(voice=known_voice)
        if exact_voice is not None:
            # Reuse any already-saved canonical entry (e.g. "Paimon") so OCR punctuation noise
            # like "&Paimon", "Paimon-", or "Paimon!" never creates duplicate entries in voice-map.json.
            already_mapped = any(
                canonical_speaker_key(existing) == char_slug and voice == exact_voice
                for existing, voice in self._mapping.items()
            )
            if not already_mapped:
                clean_name = speaker.strip(_SPEAKER_NOISE_EDGE_CHARS) or speaker
                with _MAP_LOCK:
                    merged = load_voice_map(backend=self._backend) or {}
                    merged.update(self._mapping)
                    merged[clean_name] = exact_voice
                    self._mapping = merged
                    save_voice_map(merged, backend=self._backend)
                logger.info("Matched exact character voice %s for speaker %s", exact_voice, clean_name)
                return VoiceAssignment(voice=exact_voice, assigned_new=True)
            return VoiceAssignment(voice=exact_voice)

        cached = self._mapping.get(speaker)
        if cached is None:
            canon = canonical_speaker_key(speaker)
            if canon:
                # 1) Exact canonical match (handles dropped spaces / case flicker)
                for existing_name, existing_voice in self._mapping.items():
                    if canonical_speaker_key(existing_name) == canon:
                        cached = existing_voice
                        break
                # 2) Bounded fuzzy match (handles 1-char OCR typos like Raimon / OMonsieur Os)
                if cached is None:
                    max_dist = _max_fuzzy_speaker_distance(canon)
                    if max_dist > 0:
                        for existing_name, existing_voice in self._mapping.items():
                            existing_canon = canonical_speaker_key(existing_name)
                            if existing_canon and _edit_distance_within(canon, existing_canon, max_dist):
                                cached = existing_voice
                                break
        if cached is not None:
            return VoiceAssignment(voice=cached)

        if not self._pool:
            return VoiceAssignment(voice=self._default_voice, is_default=True)

        profile = cast_character(
            speaker,
            title=title,
            dialogue=dialogue,
            frame=frame,
            gender_overrides=self._gender_overrides,
            allow_vision=self._vision_casting,
        )
        with _MAP_LOCK:
            merged = load_voice_map(backend=self._backend) or {}
            merged.update(self._mapping)
            voice = self._assign(speaker, profile, merged)
            merged[speaker] = voice
            self._mapping = merged
            if not save_voice_map(merged, backend=self._backend):
                logger.debug("Voice map persistence unavailable; assignment kept in memory only.")
        logger.info(
            "Assigned voice %s to speaker %s (gender=%s, age=%s, archetype=%s, source=%s)",
            voice,
            speaker,
            profile.gender.value if profile.gender is not None else "unknown",
            profile.age_group.value if profile.age_group is not None else "unknown",
            profile.archetype.value if profile.archetype is not None else "neutral",
            profile.source,
        )
        return VoiceAssignment(voice=voice, assigned_new=True)

    def list_assignments(self) -> dict[str, str]:
        """Return a shallow copy of current speaker-to-voice assignments."""
        return dict(self._mapping)

    def set_assignment(self, speaker: str, voice: str) -> None:
        """Manually assign a voice to a speaker and persist immediately."""
        if not speaker or not voice:
            return
        with _MAP_LOCK:
            merged = load_voice_map(backend=self._backend) or {}
            merged.update(self._mapping)
            merged[speaker] = voice
            self._mapping = merged
            save_voice_map(merged, backend=self._backend)

    def remove_assignment(self, speaker: str) -> None:
        """Remove a speaker's saved voice assignment and persist immediately."""
        with _MAP_LOCK:
            merged = load_voice_map(backend=self._backend) or {}
            merged.update(self._mapping)
            merged.pop(speaker, None)
            self._mapping = merged
            save_voice_map(merged, backend=self._backend)

    def clear_assignments(self) -> None:
        """Clear all saved voice assignments for this backend."""
        with _MAP_LOCK:
            self._mapping = {}
            save_voice_map({}, backend=self._backend)

    def _pool_for(self, gender: SpeakerGender | None) -> list[str]:
        """取得某性别可用的音色子池。

        Args:
            gender: 目标性别；None 表示不限制性别。

        Returns:
            音色列表；同性别子池为空时退回全部音色，避免无从分配。
        """
        if gender is None:
            return self._pool
        subset = [voice for voice in self._pool if self._genders.get(voice) is gender]
        return subset or self._pool

    def _pick_from(self, speaker: str, candidates: list[str], mapping: dict[str, str]) -> str:
        size = len(candidates)
        start = self._stable_index(speaker, size)
        used = {voice for voice in mapping.values() if voice in set(candidates)}
        for offset in range(size):
            candidate = candidates[(start + offset) % size]
            if candidate not in used:
                return candidate
        return candidates[start]

    def _is_fantasy_voice(self, voice: str) -> bool:
        return any(arch in FANTASY_ARCHETYPES for arch in self._archetypes.get(voice, ()))

    def _assign(self, speaker: str, profile: CharacterProfile, mapping: dict[str, str]) -> str:
        """Select the best matching voice: fantasy archetype -> gender/age/archetype -> unused human slot."""
        # Tier 0: Non-human / fantasy archetypes (bear, dwarf, sprite, automaton, ominous)
        # take priority over generic human age pools so a short dwarf never gets cast as a human child.
        if profile.archetype in FANTASY_ARCHETYPES:
            fantasy_matches = [v for v in self._pool if profile.archetype in self._archetypes.get(v, ())]
            if fantasy_matches:
                if profile.gender is not None:
                    same_gender = [v for v in fantasy_matches if self._genders.get(v) is profile.gender]
                    if same_gender:
                        return self._pick_from(speaker, same_gender, mapping)
                return self._pick_from(speaker, fantasy_matches, mapping)

        gender_pool = self._pool_for(profile.gender)
        # Keep bespoke fantasy voices (bear/robot/dwarf) out of generic human NPC pools
        human_pool = [v for v in gender_pool if not self._is_fantasy_voice(v)] or gender_pool

        # Tier 1: Exact age_group (especially critical for CHILD / ELDER!) + archetype match
        if profile.age_group is not None:
            age_pool = [v for v in human_pool if self._ages.get(v) is profile.age_group]
            if age_pool:
                if profile.archetype is not None:
                    exact = [v for v in age_pool if profile.archetype in self._archetypes.get(v, ())]
                    if exact:
                        return self._pick_from(speaker, exact, mapping)
                return self._pick_from(speaker, age_pool, mapping)

        # Tier 2: Archetype match within human gender pool (preferring unused voices)
        if profile.archetype is not None:
            arch_pool = [v for v in human_pool if profile.archetype in self._archetypes.get(v, ())]
            if arch_pool:
                used = set(mapping.values())
                if any(v not in used for v in arch_pool):
                    return self._pick_from(speaker, arch_pool, mapping)

        # Tier 3: Any unused gender-matched human voice (avoiding child voices for adults/elders)
        if profile.age_group in (AgeGroup.ADULT, AgeGroup.ELDER):
            non_child = [v for v in human_pool if self._ages.get(v) is not AgeGroup.CHILD]
            if non_child:
                return self._pick_from(speaker, non_child, mapping)

        return self._pick_from(speaker, human_pool, mapping)
