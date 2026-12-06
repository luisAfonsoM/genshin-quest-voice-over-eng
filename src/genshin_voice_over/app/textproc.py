"""文本处理逻辑：清洗、去重与变化检测。

负责将 OCR 识别出的原始文本转换为可播放的对话文本，
过滤空行/无意义符号，并维护上一句状态以检测文本是否发生变化。
"""

from __future__ import annotations

import re
import string
import time
from dataclasses import dataclass
from difflib import SequenceMatcher

# 需要过滤的无意义字符集合：空白与 UI 装饰符（保留连字符 - 与破折号 — 以维持英文停顿与复合词）
_NOISE_RE = re.compile(r"[\s\u3000·•▪▸►◉○●_]+")

# 英文 OCR 标点空格修补：
# 1. 逗号/分号/感叹号/问号后紧跟英文字母时补回缺失空格（如 "civilization,the" -> "civilization, the"）
# 2. 句号/逗号/问号/感叹号/分号前的多余空格清除（如 "with me ?" -> "with me?"，不破坏省略号 "..."）
_MISSING_SPACE_AFTER_PUNCT_RE = re.compile(r"([,;!?])([A-Za-z])")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,;!?:])")
_SPACE_BEFORE_SINGLE_DOT_RE = re.compile(r"\s+\.(?!\.)")
_LEADING_BULLET_DASH_RE = re.compile(r"^[\-–]\s+")
_LEADING_DELTA_PUNCT_RE = re.compile(r"^[.,;:]+\s+")
# Safe English OCR glue fixes: "Remuria'strue" -> "Remuria's true", 'the"Symphony"' -> 'the "Symphony"',
# and stray glowing-pixel speckles at line end ("depths..*" -> "depths...", "fate.*" -> "fate.").
_POSSESSIVE_GLUE_RE = re.compile(r"([A-Za-z]'s)([a-z]{2,})")
_OPEN_QUOTE_GLUE_RE = re.compile(r'([a-z])(")([A-Z])')
_TRAILING_ELLIPSIS_SPECKLE_RE = re.compile(r"\.\.\s*[*~]+$")
_TRAILING_PUNCT_SPECKLE_RE = re.compile(r"([.!?…])\s*[*~]+$")

# 常见英文/数字字母，用于判断是否为纯符号文本
_ALNUM_RE = re.compile(r"[a-zA-Z0-9\u4e00-\u9fff]")

# 判定新文本与上一句累积文本为同一句的相似度阈值
_SIMILARITY_THRESHOLD = 0.9

# Sentence-ending punctuation: complete dialogue lines emit after debounce_ms,
# while incomplete mid-sentence / mid-wrap lines wait 2x debounce_ms so Genshin's
# typewriter pauses do not split a paragraph into choppy chunks.
_TERMINAL_PUNCT_CHARS = frozenset(".!?。！？…—\"”')]")

# Sentence-ahead typewriter streaming thresholds:
# Once a completed sentence (>= 32 chars -> ~2+ seconds of audio, ample runway to
# stream & pre-synthesize Sentence 2 in the background) has appeared stably across
# consecutive frames and the typewriter has moved >= 4 chars into the next unfinished
# sentence, emit the locked sentence immediately.
_SENTENCE_AHEAD_MIN_CHARS = 32
_SENTENCE_AHEAD_TAIL_MIN_CHARS = 4
_SENTENCE_BOUNDARY_RE = re.compile(r"(?:(?:\.{3}|…)|[.!?。！？])[\"”')\]」』]*\s+")
_ABBREV_END_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|Prof|Sr|Jr|Lv|No|vs|etc)\.$", re.IGNORECASE)

# 句末标点集合：字幕逐字追加时常因帧间抖动在末尾多出/丢失这些标点，
# 去标点后再比对可避免把同一句误判为新句而整句重播。
# ASCII 标点统一由 string.punctuation 生成：手写枚举必然漏字符，此前就漏掉了
# " # $ % & * + - / < = > @ [ \ ] ^ _ ` { | } 共 21 个，于是 "OK@" ↔ "OK" 之类
# 仍被判为不同句而重播；re.escape 保证 ] ^ - \ 等在字符类内也被正确转义。
# 全角标点、书名号、全角空格与普通空格在 ASCII 集合中无对应，需单独列出。
_ASCII_PUNCT_CLASS = re.escape(string.punctuation)
_EXTRA_PUNCT_CLASS = "。！？…，、；：（）【】\u3000 "
_TRAILING_PUNCT_RE = re.compile(rf"[{_ASCII_PUNCT_CLASS}{_EXTRA_PUNCT_CLASS}]+$")
_LEADING_PUNCT_RE = re.compile(rf"^[{_ASCII_PUNCT_CLASS}{_EXTRA_PUNCT_CLASS}]+")

# 游戏专属 UI 噪声规则：手柄按键提示、性能数据、UID、纯符号选项前缀等。
# 每条规则命中即整行丢弃（这些文本不应被朗读）。
_UI_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # 手柄按键提示：X 播放中 / A 确认 / B 返回 / 等
    re.compile(r"^[ABXYLR]\s*[一-龥A-Za-z]{0,4}$"),
    # 右上角性能数据：fps / GPU / ms / 帧率 等纯指标
    re.compile(r"^\d+\s*(fps|ms|gpu|cpu|frames?)$", re.IGNORECASE),
    re.compile(r"^(fps|gpu|cpu)\b", re.IGNORECASE),
    # UID 等账号信息
    re.compile(r"^uid[:：]?\s*\d{4,}$", re.IGNORECASE),
    # 角色等级标签（如血条上方的 Lv.90）：几何与颜色门控双双失效时的兜底。
    # 该标签呈暖调低饱和白（实测 H0 S18），会被颜色门控判为对白，且 cy=0.917 擦着
    # 纵向窗口上界通过；降级路径（取色失败）下几何与颜色都不生效，只能靠文本规则拦住。
    # 只取「Lv + 数字」这一极窄形态，不采用「短纯 ASCII 令牌」的宽规则——
    # 字幕本身可能出现 OK 这类纯 ASCII 短句，宽规则会误伤真对白。
    re.compile(r"^lv\.?\s*\d+$", re.IGNORECASE),
    # NPC 名字标签：必须被「」/《》/『』/（）/""成对包裹的短标签
    # （对话文本极少整句被此类符号包裹，故要求成对出现以不误伤普通短句）
    re.compile(r"^[" "「『（《][一-龥A-Za-z0-9]{1,8}[" "」』）》]$"),
    re.compile(r"^“[一-龥A-Za-z0-9]{1,8}”$"),
    # 纯符号选项前缀（如 ▸ 领取奖励 已被坐标过滤，这里兜底清理多余符号）
    re.compile(r"^[\s·•▪▸►◉○●\-—_]+$"),
    # English Genshin HUD labels that can occasionally leak into the dialogue band
    re.compile(r"^co[\s\-]?op\s+mode$", re.IGNORECASE),
    re.compile(r"^(auto|skip|history|hide\s+ui|playing|review)$", re.IGNORECASE),
)


def clean_text(text: str) -> str:
    """清洗 OCR 识别出的原始文本。

    去除首尾空白、连续空白压缩、过滤 UI 装饰符，并修补英文 OCR 常见的
    标点空格错位（同时保留连字符 ``-`` 与破折号 ``—`` 以维持自然语音停顿）。

    Args:
        text: OCR 输出的原始文本。

    Returns:
        清洗后的文本；若清洗后为空则返回空字符串。
    """
    cleaned = _NOISE_RE.sub(" ", text).strip()
    if not cleaned:
        return ""
    cleaned = _LEADING_BULLET_DASH_RE.sub("", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _SPACE_BEFORE_SINGLE_DOT_RE.sub(".", cleaned)
    cleaned = _MISSING_SPACE_AFTER_PUNCT_RE.sub(r"\1 \2", cleaned)
    cleaned = _POSSESSIVE_GLUE_RE.sub(r"\1 \2", cleaned)
    cleaned = _OPEN_QUOTE_GLUE_RE.sub(r"\1 \2\3", cleaned)
    cleaned = _TRAILING_ELLIPSIS_SPECKLE_RE.sub("...", cleaned)
    cleaned = _TRAILING_PUNCT_SPECKLE_RE.sub(r"\1", cleaned)
    return cleaned.strip()


def is_noise(text: str) -> bool:
    """判断文本是否为无意义的噪音内容。

    仅由符号/空白构成、不含任何中英文或数字的文本视为噪音。

    Args:
        text: 待判断的文本。

    Returns:
        True 表示是噪音，应被丢弃。
    """
    return not _ALNUM_RE.search(text)


def _strip_punct(text: str) -> str:
    """去除文本首尾标点与空白，用于对字幕抖动做容差比对。

    Args:
        text: 待处理的文本。

    Returns:
        去除首尾标点/空白后的文本；全部为标点时可能返回空串。
    """
    return _LEADING_PUNCT_RE.sub("", _TRAILING_PUNCT_RE.sub("", text)).strip()


def resolve_dialogue_text(roi_text: str, full_text: str, gated: bool) -> str:
    """解析本帧供朗读消费的候选文本。

    门控给出过权威判定（``gated`` 为 True）时，``roi_text`` 为空意味着「画面里
    确实没有对白」，必须原样返回空串而**不得**回退到全帧 ``text``：否则门控的
    结论被架空，菜单截图里的物品名、面板标签、UID 会绕过门控被朗读出来。

    门控未运行（缺 OpenCV 或输入非 numpy 数组而无法取色）时沿用旧的回退语义，
    保证降级路径与改动前完全一致。

    Args:
        roi_text: 门控聚焦后的对白正文，可能为空串。
        full_text: 全帧 OCR 文本，仅在门控未运行时作为兜底。
        gated: 门控是否对本帧给出过权威判定。

    Returns:
        待送入 :class:`TextTracker` 的候选文本；门控判定无对白时返回空串。
    """
    if roi_text:
        return roi_text
    return "" if gated else full_text


def filter_ui_noise(text: str) -> str | None:
    """过滤单条游戏 UI 噪声文本。

    针对《原神》截图中的手柄按键提示、性能数据、UID 等干扰文本，
    命中规则时返回 None 表示应丢弃，否则返回原文本。

    Args:
        text: 已清洗的单条文本。

    Returns:
        过滤后的文本；若为 UI 噪声则返回 None。
    """
    for pattern in _UI_NOISE_PATTERNS:
        if pattern.search(text):
            return None
    return text


@dataclass(frozen=True)
class PlayRequest:
    """一次语音播放请求。

    由 TextTracker 判定文本变化后产生，供主流程据此选择合成目标。

    Attributes:
        text: 待合成/播放的文本。kind="full" 时为完整新文本；kind="delta" 时为新增的后缀增量。
        kind: 播放类型，"full" 表示完整播放，"delta" 表示仅播放增量后缀。
        speaker: 说话人名字，由 OCR 从画面中提取，未识别到时为空串。仅作旁路信息
            （运行日志、对外接口），**不参与合成**——朗读内容始终是 text。
        speaker_title: 说话人头衔（由对话门控分离，可为空串），供性别推断参考。
    """

    text: str
    kind: str
    speaker: str = ""
    speaker_title: str = ""


def split_merged_speaker_prefix(
    text: str,
    speaker: str,
    *,
    known_speakers: tuple[str, ...] = ("Paimon",),
) -> tuple[str, str]:
    """Recover a speaker label that OCR merged onto the front of dialogue text.

    Handles frames where e.g. ``"Paimon Don't worry, we'll get you out!"`` is
    returned with an empty ``speaker``. Only splits when the next token begins
    with an uppercase letter or quote so Paimon's third-person lines like
    ``"Paimon thinks this is shiny!"`` are never altered.
    """
    if speaker or not text:
        return text, speaker
    stripped = text.strip()
    for name in known_speakers:
        prefix = f"{name} "
        if stripped.startswith(prefix) and len(stripped) > len(prefix):
            rest = stripped[len(prefix) :].lstrip()
            if rest and (rest[0].isupper() or rest[0] in "\"'“‘*—"):
                return rest, name
    return text, speaker


def _is_lowercase_ui_prompt(text: str) -> bool:
    """Return True for short all-lowercase ASCII UI hints without punctuation (e.g. ``'obtain rewards'``)."""
    stripped = text.strip()
    if not stripped or not stripped[0].isascii() or not stripped[0].islower():
        return False
    if stripped != stripped.lower():
        return False
    if any(ch in _TERMINAL_PUNCT_CHARS for ch in stripped):
        return False
    return len(stripped.split()) <= 3


class TextTracker:
    """维护已播放的累积文本状态，提供去重、变化检测与打字机防抖能力。

    用于避免对同一句对话重复合成播放，并在文字陆续出现时等待文本稳定或仅补播新增部分。
    """

    def __init__(self, debounce_ms: int = 0) -> None:
        """初始化跟踪器，已播放的累积文本与已记录的说话人均为空。

        Args:
            debounce_ms: 打字机稳定防抖时长（毫秒）。0 表示关闭防抖（立即触发）；
                大于 0 时会等待新句子在此时长内不再增长后再一次性放出完整句子。
        """
        self._debounce_seconds: float = max(0, debounce_ms) / 1000.0
        self._last_text: str = ""
        self._last_speaker: str = ""
        self._pending_text: str = ""
        self._pending_speaker: str = ""
        self._pending_title: str = ""
        self._pending_since: float = 0.0

    def _resolve_speaker(self, speaker: str, *, same_sentence: bool) -> str:
        """确定本次请求应携带的说话人，并同步跟踪器内部状态。"""
        if speaker:
            self._last_speaker = speaker
            return speaker
        if same_sentence:
            return self._last_speaker
        self._last_speaker = ""
        return ""

    @staticmethod
    def _is_similar(left: str, right: str) -> bool:
        """判断两段文本去首尾标点后是否高度相似（视为 OCR 帧间抖动）。"""
        left_stripped = _strip_punct(left)
        right_stripped = _strip_punct(right)
        return bool(
            left_stripped
            and right_stripped
            # autojunk=False is critical for >=200-char 3-line English lore paragraphs:
            # Python's default autojunk marks frequent English letters as junk, dropping
            # similarity from 0.99 to ~0.85 on just 2 punctuation flickers!
            and SequenceMatcher(None, left_stripped, right_stripped, autojunk=False).ratio() >= _SIMILARITY_THRESHOLD
        )

    @staticmethod
    def _is_fuzzy_growth(earlier: str, newer: str) -> bool:
        """Return True when ``newer`` extends ``earlier`` (tolerating 1–2 jittered trailing chars)."""
        if len(newer) <= len(earlier):
            return False
        if newer.startswith(earlier):
            return True
        if len(earlier) >= 8 and newer.startswith(earlier[:-2]):
            return True
        # Longer paragraphs with 1-2 mid-line OCR flickers while still typing out:
        if len(newer) >= len(earlier) + 3:
            head = newer[: len(earlier)]
            if (
                SequenceMatcher(None, _strip_punct(earlier), _strip_punct(head), autojunk=False).ratio()
                >= _SIMILARITY_THRESHOLD
            ):
                return True
        return False

    @staticmethod
    def _extract_fuzzy_delta(earlier: str, newer: str) -> str:
        """Extract the newly appended suffix when ``newer`` fuzzily extends ``earlier``.

        Handles exact prefixes in O(1) and aligns slightly jittered prefixes via
        ``SequenceMatcher`` snapped to a clean whitespace boundary so a 1-char OCR
        flicker in an earlier sentence never slices the next word in half.
        """
        if not earlier:
            return newer.strip()
        if newer.startswith(earlier):
            return _LEADING_DELTA_PUNCT_RE.sub("", newer[len(earlier) :].strip())
        search_window = newer[: min(len(newer), len(earlier) + 12)]
        blocks = SequenceMatcher(None, earlier, search_window, autojunk=False).get_matching_blocks()
        cut = len(earlier)
        for block in blocks:
            if block.size >= 3 and block.a + block.size >= len(earlier) - 4:
                cut = block.b + block.size + (len(earlier) - (block.a + block.size))
        cut = max(0, min(len(newer), cut))
        # If cut landed mid-word (alnum on both sides), snap to the nearest space
        if 0 < cut < len(newer) and newer[cut - 1].isalnum() and newer[cut].isalnum():
            prev_space = newer.rfind(" ", 0, cut)
            next_space = newer.find(" ", cut)
            if prev_space != -1 and (cut - prev_space) <= 6:
                cut = prev_space + 1
            elif next_space != -1 and (next_space - cut) <= 6:
                cut = next_space + 1
        delta = newer[cut:].strip()
        return _LEADING_DELTA_PUNCT_RE.sub("", delta)

    @staticmethod
    def _find_locked_sentence_prefix(text: str) -> tuple[str, str] | None:
        """Split ``text`` into ``(completed_prefix, unfinished_tail)`` at the last valid sentence boundary.

        Returns ``None`` if no completed sentence is followed by an unfinished tail of at
        least ``_SENTENCE_AHEAD_TAIL_MIN_CHARS`` characters.
        """
        best: tuple[str, str] | None = None
        for match in _SENTENCE_BOUNDARY_RE.finditer(text):
            prefix = text[: match.end()].strip()
            tail = text[match.end() :].strip()
            if not prefix or len(tail) < _SENTENCE_AHEAD_TAIL_MIN_CHARS:
                continue
            if _ABBREV_END_RE.search(prefix):
                continue
            # Never split a sentence before a lowercase continuation — handles both mid-sentence
            # dramatic ellipses ("searched... and if you could") and inline quoted exclamations
            # ('"I\'ll wait for you, mwahaha!" nonsense when you...').
            if tail[0].islower():
                continue
            # Ignore decimals like "3.5" (sentence regex requires whitespace, so mostly safe,
            # but guard single-char initials like "A. B.")
            if (
                len(prefix) >= 2
                and prefix[-1] == "."
                and prefix[-2].isupper()
                and (len(prefix) == 2 or prefix[-3] == " ")
            ):
                continue
            best = (prefix, tail)
        return best

    def _effective_debounce_seconds(self, text: str) -> float:
        """Use 1x debounce for punctuated complete lines, >=750ms (3.5x) when text looks mid-sentence."""
        if not text:
            return self._debounce_seconds
        if text[-1] in _TERMINAL_PUNCT_CHARS:
            return self._debounce_seconds
        return max(self._debounce_seconds * 3.5, 0.75)

    def _commit(self, cleaned: str, speaker: str, speaker_title: str) -> PlayRequest | None:
        """将已确认的文本与历史状态比对并产出播放请求。"""
        if cleaned == self._last_text:
            self._resolve_speaker(speaker, same_sentence=True)
            return None

        if self._last_text and cleaned.startswith(self._last_text):
            delta = cleaned[len(self._last_text) :].strip()
            if not delta or is_noise(delta):
                self._last_text = cleaned
                return None
            self._last_text = cleaned
            return PlayRequest(
                text=delta,
                kind="delta",
                speaker=self._resolve_speaker(speaker, same_sentence=True),
                speaker_title=speaker_title,
            )

        # Fuzzy extension of an already-spoken line (1-2 OCR char flickers earlier in the paragraph):
        # emit only the new suffix as a delta rather than interrupting & re-speaking the whole paragraph.
        if self._last_text and self._is_fuzzy_growth(self._last_text, cleaned):
            delta = self._extract_fuzzy_delta(self._last_text, cleaned)
            if delta and not is_noise(delta):
                self._last_text = cleaned
                return PlayRequest(
                    text=delta,
                    kind="delta",
                    speaker=self._resolve_speaker(speaker, same_sentence=True),
                    speaker_title=speaker_title,
                )

        if self._is_similar(self._last_text, cleaned):
            self._last_text = cleaned
            self._resolve_speaker(speaker, same_sentence=True)
            return None

        self._last_text = cleaned
        return PlayRequest(
            text=cleaned,
            kind="full",
            speaker=self._resolve_speaker(speaker, same_sentence=False),
            speaker_title=speaker_title,
        )

    def _try_sentence_ahead(
        self,
        prev_pending: str,
        cleaned: str,
        speaker: str,
        speaker_title: str,
        now_ts: float,
    ) -> PlayRequest | None:
        """Emit an already-stable completed sentence while the next sentence is still typing.

        Only fires when:
        1. ``cleaned`` is actively growing from ``prev_pending`` (typewriter in progress),
        2. ``cleaned`` has a completed sentence prefix followed by an unfinished tail (>= 4 chars),
        3. that completed prefix was already present in ``prev_pending`` (stable across 2 frames),
        4. the un-emitted portion of the completed prefix is >= ``_SENTENCE_AHEAD_MIN_CHARS``.
        """
        split = self._find_locked_sentence_prefix(cleaned)
        if split is None:
            return None
        prefix, tail = split
        # If the tail already ends with terminal punctuation, the whole line just finished —
        # let normal short debounce emit the entire text in one piece.
        if tail[-1] in _TERMINAL_PUNCT_CHARS:
            return None

        # Require the completed sentence prefix to have been visible on the previous frame
        # (prevents premature emission from a single-frame OCR glitch or instant click-skip).
        if not (prev_pending.startswith(prefix) or self._is_similar(prev_pending[: len(prefix)], prefix)):
            return None

        # Determine how much of `prefix` has not yet been spoken
        if self._last_text and (prefix.startswith(self._last_text) or self._is_fuzzy_growth(self._last_text, prefix)):
            unspoken = self._extract_fuzzy_delta(self._last_text, prefix)
            if len(unspoken) < _SENTENCE_AHEAD_MIN_CHARS or is_noise(unspoken):
                return None
            self._last_text = prefix
            self._pending_text = cleaned
            if speaker:
                self._pending_speaker = speaker
            if speaker_title:
                self._pending_title = speaker_title
            self._pending_since = now_ts
            return PlayRequest(
                text=unspoken,
                kind="delta",
                speaker=self._resolve_speaker(self._pending_speaker or speaker, same_sentence=True),
                speaker_title=self._pending_title or speaker_title,
            )

        if self._last_text and self._is_similar(self._last_text, prefix):
            return None

        if len(prefix) < _SENTENCE_AHEAD_MIN_CHARS or is_noise(prefix):
            return None

        self._last_text = prefix
        self._pending_text = cleaned
        if speaker:
            self._pending_speaker = speaker
        if speaker_title:
            self._pending_title = speaker_title
        self._pending_since = now_ts
        return PlayRequest(
            text=prefix,
            kind="full",
            speaker=self._resolve_speaker(self._pending_speaker or speaker, same_sentence=False),
            speaker_title=self._pending_title or speaker_title,
        )

    def _clear_pending(self) -> None:
        """清空待稳定缓冲。"""
        self._pending_text = ""
        self._pending_speaker = ""
        self._pending_title = ""
        self._pending_since = 0.0

    def _emit_pending(self) -> PlayRequest | None:
        """提交当前缓冲的文本并清空缓冲。"""
        text = self._pending_text
        speaker = self._pending_speaker
        title = self._pending_title
        self._clear_pending()
        if not text:
            return None
        return self._commit(text, speaker, title)

    def should_play(
        self,
        raw_text: str,
        speaker: str = "",
        *,
        speaker_title: str = "",
        now: float | None = None,
    ) -> PlayRequest | None:
        """判断给定原始文本是否应当播放，并给出播放目标。

        Args:
            raw_text: OCR 输出的原始文本。
            speaker: 本帧识别出的说话人，未识别到时为空串。
            speaker_title: 本帧识别出的说话人头衔，未识别到时为空串。
            now: 可选单调时钟时间戳（秒），用于单元测试注入；None 时使用 ``time.monotonic()``。

        Returns:
            需要播放的 PlayRequest；无需播放或仍在防抖等待时返回 None。
        """
        cleaned = clean_text(raw_text)
        if not cleaned or is_noise(cleaned):
            return None

        if filter_ui_noise(cleaned) is None:
            return None

        if not speaker and _is_lowercase_ui_prompt(cleaned):
            return None

        if self._debounce_seconds <= 0.0:
            return self._commit(cleaned, speaker, speaker_title)

        # 已播出的同一句（完全一致或帧间轻微抖动）：直接同步状态并清空残留缓冲。
        # 注意：若文本仍在增长（如长句末尾补出 "was 'Phobos.'"），即便整体相似度 >= 0.90
        # 也不得当作抖动吞掉，必须让它继续进入防抖并只补播新增后缀。
        # 若上一句已以句末标点结束，要求新增长度 >= 6 才视为真正追加（过滤末尾颗粒噪点如 "to0..." -> "too.o6"）。
        min_growth_chars = 6 if (self._last_text and self._last_text[-1] in _TERMINAL_PUNCT_CHARS) else 3
        is_extending_last = bool(
            self._last_text
            and len(cleaned) >= len(self._last_text) + min_growth_chars
            and self._is_fuzzy_growth(self._last_text, cleaned)
        )
        if cleaned == self._last_text or (not is_extending_last and self._is_similar(self._last_text, cleaned)):
            self._last_text = cleaned
            self._resolve_speaker(speaker, same_sentence=True)
            self._clear_pending()
            return None

        # Ignore transient partial OCR drops where a prefix/substring of the already-spoken
        # sentence briefly flickers (e.g. line 2 disappears for 1 frame); never emit it as a
        # brand-new [full] line that wipes _last_text and triggers a replay on the next frame.
        if (
            self._last_text
            and len(cleaned) < len(self._last_text)
            and (self._last_text.startswith(cleaned) or self._is_fuzzy_growth(cleaned, self._last_text))
        ):
            self._resolve_speaker(speaker, same_sentence=True)
            self._clear_pending()
            return None

        now_ts = time.monotonic() if now is None else now

        if not self._pending_text:
            self._pending_text = cleaned
            self._pending_speaker = speaker
            self._pending_title = speaker_title
            self._pending_since = now_ts
            return None

        if cleaned == self._pending_text:
            if speaker:
                self._pending_speaker = speaker
            if speaker_title:
                self._pending_title = speaker_title
            if now_ts - self._pending_since >= self._effective_debounce_seconds(self._pending_text):
                return self._emit_pending()
            return None

        # 打字机逐字追加（含末尾 1-2 字半渲染抖动）：若前一句已稳定结束且已开始打出下一句，
        # 提前放出已锁定的完整句子以消除 3-5s 等待；否则更新待播文本并重置稳定计时。
        if self._is_fuzzy_growth(self._pending_text, cleaned):
            prev_pending = self._pending_text
            early_req = self._try_sentence_ahead(prev_pending, cleaned, speaker, speaker_title, now_ts)
            if early_req is not None:
                return early_req
            self._pending_text = cleaned
            if speaker:
                self._pending_speaker = speaker
            if speaker_title:
                self._pending_title = speaker_title
            self._pending_since = now_ts
            return None

        # 轻微 OCR 抖动（长度未增长）：保留稳定计时避免防抖饥饿，若已达阈值立即提交
        if self._is_similar(self._pending_text, cleaned):
            if len(cleaned) >= len(self._pending_text):
                self._pending_text = cleaned
            if speaker:
                self._pending_speaker = speaker
            if speaker_title:
                self._pending_title = speaker_title
            if now_ts - self._pending_since >= self._effective_debounce_seconds(self._pending_text):
                return self._emit_pending()
            return None

        # 全新句子覆盖未稳定的旧缓冲
        self._pending_text = cleaned
        self._pending_speaker = speaker
        self._pending_title = speaker_title
        self._pending_since = now_ts
        return None

    def flush(self, now: float | None = None) -> PlayRequest | None:
        """检查防抖缓冲是否已稳定超时，若是则放出播放请求。

        在帧门控跳过 OCR（画面已静止）时由主循环调用，确保打字机停下后的
        完整句子能按时播出。

        Args:
            now: 可选单调时钟时间戳（秒）；None 时使用 ``time.monotonic()``。

        Returns:
            到达稳定时长时返回 PlayRequest；否则返回 None。
        """
        if not self._pending_text or self._debounce_seconds <= 0.0:
            return None
        now_ts = time.monotonic() if now is None else now
        if now_ts - self._pending_since >= self._effective_debounce_seconds(self._pending_text):
            return self._emit_pending()
        return None

    def reset(self) -> None:
        """清空已播放的累积文本、待稳定缓冲与已记录的说话人，用于重新开始跟踪。"""
        self._last_text = ""
        self._last_speaker = ""
        self._clear_pending()
