"""应用主流程：VoiceOverApp。

将屏幕捕获、OCR 识别、TTS 合成三大模块编排为完整数据管道，
以固定帧率循环执行 捕获 → 识别 → 文本处理 → 合成 → 播放。
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Any

import numpy as np

from genshin_voice_over.app.player import MiniAudioPlayer, WinsoundPlayer
from genshin_voice_over.app.textproc import (
    PlayRequest,
    TextTracker,
    resolve_dialogue_text,
    split_merged_speaker_prefix,
)
from genshin_voice_over.app.voice_router import SpeakerVoiceRouter
from genshin_voice_over.recognition.note_detector import is_readable_note_screen
from genshin_voice_over.recognition.preprocess import crop_dialogue_band

if TYPE_CHECKING:
    from genshin_voice_over.app.config import AppConfig
    from genshin_voice_over.app.player import AudioPlayer
    from genshin_voice_over.capture import ScreenCapture
    from genshin_voice_over.recognition import TextRecognizer
    from genshin_voice_over.tts import TextToSpeech, TTSResult

logger = logging.getLogger(__name__)

# 各后端对应的激活命令提示，便于依赖缺失时给出可操作指引
_CAPTURE_INSTALL_HINT = {
    "dxcam": "uv sync --extra capture",
    "mss": "uv sync --extra capture",
}
_OCR_INSTALL_HINT = {
    "paddle": "uv sync --extra ocr",
    "rapid": "uv sync --extra ocr-rapid",
}
_TTS_INSTALL_HINT = {
    "edge": "uv sync --extra tts-online",
    "kokoro": "uv sync --extra tts-kokoro",
    "chatterbox": "Set up ~/.genshin-quest-voice-over/chatterbox-venv (see docs/voiceover-expansion/ai-tts-backends.md)",
    "qwen": "Set up ~/.genshin-quest-voice-over/qwen-tts-venv with faster-qwen3-tts",
    "elevenlabs": "Add ELEVENLABS_API_KEY=... to your .env or environment variables",
    "vits": "uv sync --extra tts-offline",
}


def _build_capture(backend: str, config: AppConfig) -> ScreenCapture:
    """按后端标识构建并初始化屏幕捕获引擎。

    Args:
        backend: 捕获后端标识，"dxcam" 或 "mss"。
        config: 应用配置。

    Returns:
        已初始化的 ScreenCapture 实例。

    Raises:
        RuntimeError: 后端无效或初始化失败（依赖缺失）时抛出。
    """
    if backend == "dxcam":
        from genshin_voice_over.capture import DXCamCapture

        engine = DXCamCapture()
    elif backend == "mss":
        from genshin_voice_over.capture import MSSCapture

        engine = MSSCapture()
    else:
        raise RuntimeError(f"Unknown capture backend: {backend}")

    engine.initialize(config.to_capture_config())
    logger.info("Capture backend initialized: %s", backend)
    return engine


def _build_recognizer(backend: str, config: AppConfig) -> TextRecognizer:
    """按后端标识构建并初始化 OCR 识别引擎。

    Args:
        backend: OCR 后端标识，"paddle" 或 "rapid"。
        config: 应用配置。

    Returns:
        已初始化的 TextRecognizer 实例。

    Raises:
        RuntimeError: 后端无效或初始化失败（依赖缺失）时抛出。
    """
    if backend == "paddle":
        from genshin_voice_over.recognition import PaddleOCREngine

        engine = PaddleOCREngine()
    elif backend == "rapid":
        from genshin_voice_over.recognition import RapidOCREngine

        engine = RapidOCREngine()
    else:
        raise RuntimeError(f"Unknown OCR backend: {backend}")

    engine.initialize(config.to_recognition_config())
    logger.info("OCR backend initialized: %s (gpu_requested=%s)", backend, config.use_gpu)
    return engine


def _build_tts(backend: str, config: AppConfig) -> TextToSpeech:
    """按后端标识构建并初始化 TTS 合成引擎。

    Args:
        backend: TTS 后端标识，"edge"、"kokoro" 或 "vits"。
        config: 应用配置。

    Returns:
        已初始化的 TextToSpeech 实例。

    Raises:
        RuntimeError: 后端无效或初始化失败（依赖缺失）时抛出。
    """
    from genshin_voice_over.tts import TTSConfig

    if backend == "edge":
        from genshin_voice_over.tts import EdgeTTSEngine

        engine: TextToSpeech = EdgeTTSEngine()
        tts_cfg = TTSConfig(voice=config.voice)
    elif backend == "kokoro":
        from genshin_voice_over.tts import KokoroTTSEngine
        from genshin_voice_over.tts.backends.kokoro_engine import get_default_kokoro_model_dir

        engine = KokoroTTSEngine()
        model_path = config.tts_model_path or str(get_default_kokoro_model_dir())
        tts_cfg = TTSConfig(voice=config.voice, offline=True, model_path=model_path)
    elif backend == "chatterbox":
        from genshin_voice_over.tts import ChatterboxTTSEngine
        from genshin_voice_over.tts.backends.chatterbox_engine import get_chatterbox_voices_dir

        engine = ChatterboxTTSEngine()
        voices_dir = config.tts_model_path or str(get_chatterbox_voices_dir())
        tts_cfg = TTSConfig(voice=config.voice, offline=True, model_path=voices_dir)
    elif backend == "qwen":
        from genshin_voice_over.tts import QwenTTSEngine
        from genshin_voice_over.tts.backends.qwen_engine import get_qwen_voices_dir

        engine = QwenTTSEngine()
        voices_dir = config.tts_model_path or str(get_qwen_voices_dir())
        tts_cfg = TTSConfig(voice=config.voice, offline=True, model_path=voices_dir)
    elif backend == "elevenlabs":
        from genshin_voice_over.tts import ElevenLabsTTSEngine

        engine = ElevenLabsTTSEngine()
        tts_cfg = TTSConfig(voice=config.voice, offline=False, model_path=config.tts_model_path)
    elif backend == "vits":
        from genshin_voice_over.tts import VITSEngine

        engine = VITSEngine()
        tts_cfg = config.to_tts_config()
    else:
        raise RuntimeError(f"Unknown TTS backend: {backend}")

    engine.initialize(tts_cfg)
    logger.info("TTS backend initialized: %s", backend)
    return engine


def _try_init_primary_and_fallback(
    build_fn: Any, primary: str, fallback: str, hint_map: dict[str, str], label: str
) -> Any:
    """按首选→备选顺序尝试初始化引擎，依赖缺失时降级。

    Args:
        build_fn: 负责构建并初始化引擎的函数。
        primary: 首选后端标识。
        fallback: 备选后端标识。
        hint_map: 后端标识到安装提示的映射。
        label: 引擎名称，用于日志。

    Returns:
        成功初始化的引擎实例。

    Raises:
        RuntimeError: 首选与备选均初始化失败时抛出。
    """
    for backend in (primary, fallback):
        try:
            return build_fn(backend)
        except (RuntimeError, ImportError, ConnectionError, FileNotFoundError) as exc:
            logger.warning("Failed to init %s backend '%s': %s", label, backend, exc)
    raise RuntimeError(
        f"Failed to initialize {label}. Please install the required dependency: {hint_map.get(primary, '')}"
    )


class _SpeechDispatcher:
    """Two-stage asynchronous, interruptible speech synthesizer + player pipeline.

    Separates TTS synthesis (``speech-synthesizer`` thread) from audio playback
    (``speech-player`` thread):
    - Chunk 1 of a new sentence starts playing as soon as it finishes synthesizing.
    - While Sentence 1 is playing on the speakers, Sentence 2 (a ``delta`` follow-up
      from sentence-ahead streaming) is **pre-synthesized in the background** so it
      begins immediately after Sentence 1 finishes with zero dead-air gap.
    - Submitting a new ``full`` dialogue interrupts active playback immediately and
      discards any stale queued text or pre-rendered audio.
    """

    def __init__(
        self,
        tts: TextToSpeech,
        player: AudioPlayer,
        voice_router: SpeakerVoiceRouter | None,
    ) -> None:
        self._tts = tts
        self._player = player
        self._voice_router = voice_router
        self._cond = threading.Condition()
        self._text_queue: deque[tuple[PlayRequest, Any, int]] = deque()
        self._play_queue: deque[tuple[int, queue.Queue[TTSResult | None]]] = deque()
        self._active_chunk_q: queue.Queue[TTSResult | None] | None = None
        self._generation = 0
        self._stopped = False
        self._synth_thread = threading.Thread(target=self._synth_loop, name="speech-synthesizer", daemon=True)
        self._play_thread = threading.Thread(target=self._play_loop, name="speech-player", daemon=True)
        self._synth_thread.start()
        self._play_thread.start()

    def _drain_play_queues_locked(self) -> None:
        """Unblock any pending/active playback iterators (caller must hold ``self._cond``)."""
        while self._play_queue:
            _, chunk_q = self._play_queue.popleft()
            chunk_q.put(None)
        if self._active_chunk_q is not None:
            self._active_chunk_q.put(None)

    def submit(self, request: PlayRequest, frame: Any = None) -> None:
        """Queue a dialogue request for synthesis and playback.

        - ``full`` requests interrupt active playback immediately and replace any stale lines.
        - ``delta`` requests pre-synthesize in the background and play seamlessly behind the active line.
        """
        if request.kind == "full":
            with self._cond:
                if self._stopped:
                    return
                self._generation += 1
                gen = self._generation
                self._text_queue.clear()
                self._drain_play_queues_locked()
            # Interrupt old playback BEFORE enqueueing the new full line so the interrupt
            # cannot race with and cancel the new line's own play_stream() call.
            self._player.interrupt()
            with self._cond:
                if self._stopped or self._generation != gen:
                    return
                self._text_queue.append((request, frame, gen))
                self._cond.notify_all()
            return

        with self._cond:
            if self._stopped:
                return
            self._text_queue.append((request, frame, self._generation))
            self._cond.notify_all()

    def stop(self) -> None:
        """Cancel active playback and shut down both worker threads."""
        with self._cond:
            self._stopped = True
            self._generation += 1
            self._text_queue.clear()
            self._drain_play_queues_locked()
            self._cond.notify_all()
        self._player.interrupt()
        for thread in (self._synth_thread, self._play_thread):
            if thread.is_alive():
                thread.join(timeout=2.0)

    def _is_superseded(self, generation: int) -> bool:
        with self._cond:
            return self._stopped or self._generation != generation

    def _synth_loop(self) -> None:
        while True:
            with self._cond:
                while not self._text_queue and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    return
                request, frame, generation = self._text_queue.popleft()
            if self._is_superseded(generation):
                continue
            try:
                self._synthesize_into_queue(request, generation, frame=frame)
            except Exception as exc:  # noqa: BLE001 - isolate single-line synthesis failures
                logger.warning("Speech synthesis error: %s", exc)

    def _synthesize_into_queue(self, request: PlayRequest, generation: int, *, frame: Any = None) -> None:
        voice = (
            self._voice_router.resolve(
                request.speaker,
                title=request.speaker_title,
                dialogue=request.text,
                frame=frame,
            ).voice
            if self._voice_router is not None
            else None
        )
        if self._is_superseded(generation):
            return
        logger.info(
            "New dialogue [%s] speaker=%s voice=%s: %s",
            request.kind,
            request.speaker or "-",
            voice or "default",
            request.text,
        )

        chunk_q: queue.Queue[TTSResult | None] = queue.Queue()
        with self._cond:
            if self._stopped or self._generation != generation:
                return
            self._play_queue.append((generation, chunk_q))
            self._cond.notify_all()

        try:
            if self._tts.supports_streaming:
                try:
                    synth_start = time.perf_counter()
                    logged_first = False
                    for chunk in self._tts.synthesize_stream(request.text, voice):
                        if self._is_superseded(generation):
                            return
                        if not logged_first:
                            elapsed = (time.perf_counter() - synth_start) * 1000
                            logger.debug("Step [tts-stream] took %.1f ms", elapsed)
                            logged_first = True
                        chunk_q.put(chunk)
                    return
                except (RuntimeError, ValueError) as exc:
                    if self._is_superseded(generation):
                        return
                    logger.warning("Streaming synthesis failed, fallback to one-shot: %s", exc)

            if self._is_superseded(generation):
                return
            step_start = time.perf_counter()
            tts_result = self._tts.synthesize(request.text, voice)
            tts_elapsed = (time.perf_counter() - step_start) * 1000
            logger.debug("TTS result: %s", tts_result)
            logger.debug("Step [tts] took %.1f ms", tts_elapsed)
            if not self._is_superseded(generation):
                chunk_q.put(tts_result)
        finally:
            chunk_q.put(None)

    def _play_loop(self) -> None:
        while True:
            with self._cond:
                while not self._play_queue and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    return
                generation, chunk_q = self._play_queue.popleft()
                self._active_chunk_q = chunk_q
            try:
                if self._is_superseded(generation):
                    continue
                self._play_chunk_queue(generation, chunk_q)
            except Exception as exc:  # noqa: BLE001 - isolate single-line playback failures
                if not self._is_superseded(generation):
                    logger.warning("Speech playback error: %s", exc)
            finally:
                with self._cond:
                    if self._active_chunk_q is chunk_q:
                        self._active_chunk_q = None

    def _play_chunk_queue(self, generation: int, chunk_q: queue.Queue[TTSResult | None]) -> None:
        def _iter_chunks() -> Any:
            while True:
                chunk = chunk_q.get()
                if chunk is None or self._is_superseded(generation):
                    break
                yield chunk

        play_start = time.perf_counter()
        if self._player.supports_streaming:
            self._player.play_stream(_iter_chunks())
            play_elapsed = (time.perf_counter() - play_start) * 1000
            logger.debug("Step [play-stream] took %.1f ms", play_elapsed)
            return

        for chunk in _iter_chunks():
            if self._is_superseded(generation):
                break
            self._player.play(chunk)
        play_elapsed = (time.perf_counter() - play_start) * 1000
        logger.debug("Step [play] took %.1f ms", play_elapsed)


class VoiceOverApp:
    """原神任务语音助手应用主体。

    封装引擎初始化、捕获主循环、文本处理、合成与播放的完整生命周期。
    ``start()``/``stop()`` 供 CLI 调用，亦为后续托盘图标/全局快捷键预留扩展点。

    生命周期：__init__() → start() → stop()
    """

    def __init__(self, config: AppConfig) -> None:
        """初始化应用实例，尚未初始化任何引擎。

        Args:
            config: 应用运行配置。
        """
        self._config = config
        self._capture: ScreenCapture | None = None
        self._recognizer: TextRecognizer | None = None
        self._tts: TextToSpeech | None = None
        self._player: AudioPlayer | None = None
        self._tracker = TextTracker(debounce_ms=config.debounce_ms)
        # 按说话人分配音色的路由器；需等 TTS 初始化后取其可用音色清单才创建
        self._voice_router: SpeakerVoiceRouter | None = None
        self._dispatcher: _SpeechDispatcher | None = None
        self._stop_event = threading.Event()
        self._initialized = False
        # 上一次送入比对的对白带降采样副本，用于帧变化门控；None 表示尚无缓存（首帧）
        self._last_frame: np.ndarray | None = None
        # Binary mask of bright white subtitle & golden speaker pixels from the last OCR'd frame.
        # Lets us skip redundant RapidOCR runs when 3D background (grass/water/particles) moves
        # behind a static subtitle box, cutting CPU usage by ~80% with zero latency penalty.
        self._last_text_mask: np.ndarray | None = None
        self._last_text_mask_count: int = 0
        self._last_ocr_ts: float = 0.0
        # Consecutive dialogue=0 frames before resetting TextTracker (prevents 1-frame particle blinks
        # from wiping _last_text and replaying the exact same paragraph from the beginning).
        self._empty_dialogue_streak: int = 0
        self._empty_frames_before_reset: int = 3
        self._idle_after_empty_frames: int = 6
        self._idle_poll_interval: float = 0.4
        self._mask_force_refresh_seconds: float = 1.2

    def start(self) -> int:
        """初始化引擎并进入捕获主循环。

        Returns:
            退出码，0 表示正常退出，非 0 表示初始化失败。
        """
        try:
            if not self._initialize():
                return 1
            self._run_loop()
        except KeyboardInterrupt:
            logger.info("Received KeyboardInterrupt, stopping.")
        finally:
            self.release()
        return 0

    def stop(self) -> None:
        """置停止标志，通知主循环退出并释放资源。"""
        self._stop_event.set()
        if self._player is not None:
            self._player.interrupt()
        logger.info("Stop signal received.")

    def release(self) -> None:
        """按顺序释放所有引擎与播放器资源。"""
        if self._dispatcher is not None:
            self._dispatcher.stop()
            self._dispatcher = None
        if self._capture is not None:
            self._capture.release()
        if self._recognizer is not None:
            self._recognizer.release()
        if self._tts is not None:
            self._tts.release()
        if self._player is not None:
            self._player.release()
        self._initialized = False
        logger.info("Application resources released.")

    def _initialize(self) -> bool:
        """初始化捕获、OCR、TTS 与播放器。

        Returns:
            True 表示全部初始化成功。

        Raises:
            KeyboardInterrupt: 初始化过程中用户中断时抛出。
        """
        try:
            self._capture = _try_init_primary_and_fallback(
                lambda b: _build_capture(b, self._config),
                self._config.capture_backend,
                "mss" if self._config.capture_backend == "dxcam" else "dxcam",
                _CAPTURE_INSTALL_HINT,
                "capture",
            )
            self._recognizer = _try_init_primary_and_fallback(
                lambda b: _build_recognizer(b, self._config),
                self._config.ocr_backend,
                "rapid" if self._config.ocr_backend == "paddle" else "paddle",
                _OCR_INSTALL_HINT,
                "OCR",
            )
            tts_fallback = (
                "kokoro" if self._config.tts_backend in ("edge", "chatterbox", "qwen", "elevenlabs") else "edge"
            )
            self._tts = _try_init_primary_and_fallback(
                lambda b: _build_tts(b, self._config),
                self._config.tts_backend,
                tts_fallback,
                _TTS_INSTALL_HINT,
                "TTS",
            )
            # 优先初始化基于 miniaudio 的流式播放器（支持边合成边播放），
            # 依赖缺失时降级到 winsound 阻塞播放。
            try:
                player = MiniAudioPlayer()
                player.initialize()
            except RuntimeError as exc:
                logger.warning("MiniAudio player unavailable, fallback to winsound: %s", exc)
                player = WinsoundPlayer()
                player.initialize()
            self._player = player
        except KeyboardInterrupt:
            raise
        except (RuntimeError, ImportError, ValueError) as exc:
            # ValueError 用于捕获如 vits 缺 model_path 等配置校验错误，优雅退出
            logger.error("Initialization failed: %s", exc)
            return False

        # 音色路由器依赖 TTS 引擎报告的可用音色清单，故须在此之后创建
        tts = self._tts
        if tts is not None:
            self._voice_router = SpeakerVoiceRouter(
                self._config.voice,
                tts.available_voices,
                enabled=self._config.speaker_voice,
                backend=self._config.tts_backend,
                vision_casting=self._config.vision_casting,
            )
            if self._player is not None:
                self._dispatcher = _SpeechDispatcher(tts, self._player, self._voice_router)

        self._initialized = True
        # 输出当前优化工作模式：手动选区时自动停用带裁剪与带级门控，
        # 便于实机排查时快速确认各开关的实际生效状态
        mode = (
            "manual-region"
            if self._config.region is not None
            else ("full-frame" if self._config.full_frame else "band-optimized")
        )
        monitor = self._config.monitor
        logger.info(
            "All engines initialized. Capture fps=%d, region=%s, monitor=%s, mode=%s",
            self._config.fps,
            self._config.region,
            monitor.device_name or (f"index={monitor.index}" if not monitor.is_unspecified else "primary(default)"),
            mode,
        )
        return True

    def _run_loop(self) -> None:
        """按配置帧率循环执行捕获→识别→处理→播放（无对白时自动降频至 2.5 FPS 节省 CPU）。"""
        base_interval = 1.0 / self._config.fps if self._config.fps > 0 else 1.0
        next_time = time.perf_counter()

        while not self._stop_event.is_set():
            try:
                self._process_frame()
            except Exception as exc:  # noqa: BLE001 - 单帧异常隔离，不中断主循环
                logger.warning("Frame processing error: %s", exc)

            # Adaptive idle polling: drop to 2.5 FPS when exploring/fighting with no dialogue on screen,
            # and snap back to full FPS on the very first frame dialogue or a speaker nameplate appears.
            interval = (
                max(base_interval, self._idle_poll_interval)
                if self._empty_dialogue_streak >= self._idle_after_empty_frames
                else base_interval
            )
            next_time += interval
            sleep_for = next_time - time.perf_counter()
            if sleep_for > 0:
                self._stop_event.wait(timeout=sleep_for)
            else:
                next_time = time.perf_counter()

    def _extract_gating_band(self, image: Any) -> Any:
        """提取用于帧门控比对的底部对白带区域。

        字幕恒定出现在画面底部对白带内，仅对该区域做变化检测可避免上半屏
        游戏动画反复触发无效 OCR。以下情形返回捕获原帧（即整个比对范围）：

        - ``--full-frame``：关闭带级优化回退旧行为；
        - 手动指定 region（--region / --select-region）：用户选区本身就是
          预裁剪好的对白带，若再叠加自动裁剪会切掉选区上部，导致那里的
          字幕变化不被门控感知而漏读，因此直接对整个选区做变化检测。

        OCR 输入由识别后端依据同一配置决定是否裁剪（手动选区时同样不裁），
        两侧判定均源自 AppConfig 的派生字段，天然保持一致。

        Args:
            image: 捕获的当前帧图像（numpy 数组）。

        Returns:
            对白带区域或整帧图像；非 numpy 输入原样返回。
        """
        if self._config.full_frame or self._config.region is not None or not isinstance(image, np.ndarray):
            return image
        return crop_dialogue_band(image)

    @staticmethod
    def _extract_subtitle_mask(candidate: np.ndarray) -> np.ndarray | None:
        """Build a compact boolean mask of white subtitle + golden speaker pixels in the center band."""
        if candidate.ndim != 3 or candidate.shape[2] < 3 or candidate.dtype != np.uint8:
            return None
        h, w = candidate.shape[:2]
        if h < 16 or w < 32:
            return None
        # Focus horizontally on the subtitle/speaker span (10%..90%) to ignore side HUD icons
        x0 = w // 10
        x1 = w - x0
        roi = candidate[:, x0:x1, :3]
        b = roi[:, :, 0]
        g = roi[:, :, 1]
        r = roi[:, :, 2]
        white = (b >= 210) & (g >= 210) & (r >= 210)
        gold = (r >= 185) & (g >= 145) & (b <= 125)
        return white | gold

    def _frame_skipped(
        self,
        candidate: np.ndarray,
        candidate_mask: np.ndarray | None = None,
        *,
        now: float | None = None,
    ) -> bool:
        """Return True when the dialogue band is unchanged enough to skip RapidOCR safely.

        1. Exact pixel equality (`np.array_equal`) always skips immediately.
        2. When the 3D game background animates behind a static subtitle box, compares only
           the bright-white subtitle + golden speaker-nameplate mask (~0.15 ms) so static
           dialogue skips redundant OCR while any new character (+15-35 pixels) triggers
           immediately. Forces a safety refresh every ``_mask_force_refresh_seconds``.
        """
        last = self._last_frame
        if last is None or last.shape != candidate.shape:
            return False
        if np.array_equal(last, candidate):
            return True

        last_mask = self._last_text_mask
        if candidate_mask is None or last_mask is None or last_mask.shape != candidate_mask.shape:
            return False
        now_ts = time.monotonic() if now is None else now
        if (now_ts - self._last_ocr_ts) >= self._mask_force_refresh_seconds:
            return False

        mask_count = int(np.count_nonzero(candidate_mask))
        if abs(mask_count - self._last_text_mask_count) > 6:
            return False
        diff_pixels = int(np.count_nonzero(candidate_mask ^ last_mask))
        return diff_pixels <= 12

    def _process_frame(self) -> None:
        """执行单帧处理：捕获、识别、判断变化并合成播放。"""
        if self._capture is None or self._recognizer is None or self._tts is None or self._player is None:
            return

        # 各步骤计时：捕获 → 识别 → 文本处理 → 合成 → 播放
        step_start = time.perf_counter()

        result = self._capture.capture()
        capture_elapsed = (time.perf_counter() - step_start) * 1000
        logger.debug("Step [capture] took %.1f ms", capture_elapsed)

        # Skip full-screen readable note/lore paper overlays before running OCR
        if self._config.skip_notes and self._config.region is None and is_readable_note_screen(result.image):
            self._empty_dialogue_streak += 1
            if self._empty_dialogue_streak == self._empty_frames_before_reset:
                self._tracker.reset()
            logger.debug("Readable note/paper overlay detected via top-left icon; skipping OCR.")
            return

        # 帧门控：仅对决定字幕内容的底部对白带做变化检测（--full-frame 时退化为
        # 整帧旧行为）。游戏上半屏动画不再触发重识别，字幕静止期间 OCR 调用趋近于零；
        # 字幕出现的第一帧必然带来对白带像素变化，仍会被及时捕获（延迟不劣化）。
        # 计算降采样候选副本需 copy，避免后端复用缓冲导致比对失真；
        # 提交延迟到 recognize 成功之后，OCR 临时失败时不更新缓存以便下次重试。
        band = self._extract_gating_band(result.image)
        step = self._config.frame_similarity_step
        candidate_frame = band[::step, ::step].copy()
        candidate_mask = self._extract_subtitle_mask(candidate_frame)
        if self._frame_skipped(candidate_frame, candidate_mask):
            logger.debug("Dialogue band unchanged, skip OCR.")
            flushed = self._tracker.flush()
            if flushed is not None and self._dispatcher is not None:
                self._dispatcher.submit(flushed, frame=result.image)
            return

        step_start = time.perf_counter()
        recognition = self._recognizer.recognize(result.image)
        recognize_elapsed = (time.perf_counter() - step_start) * 1000
        logger.debug("Step [recognize] took %.1f ms", recognize_elapsed)
        # 仅在识别成功后提交缓存；识别抛出异常时保持未更新，相同帧可再次尝试识别
        self._last_frame = candidate_frame
        self._last_text_mask = candidate_mask
        self._last_text_mask_count = int(np.count_nonzero(candidate_mask)) if candidate_mask is not None else 0
        self._last_ocr_ts = time.monotonic()

        # 优先使用聚焦后的对白正文（已剔除右侧选项菜单/性能数据等 UI 噪声，且不含
        # 说话人名字与头衔——后两者已在识别阶段分离到 recognition.speaker /
        # speaker_title）。门控给出过判定时，roi_text 为空即代表「本帧无对白」，
        # 必须抑制而不回退全帧文本，否则菜单文本会被当对白朗读出来；
        # 门控未运行（缺 OpenCV / 非 ndarray 输入）时才沿用全帧文本兜底。
        dialogue_text = resolve_dialogue_text(recognition.roi_text, recognition.text, recognition.dialogue_gated)
        if recognition.dialogue_gated and not dialogue_text:
            if recognition.speaker:
                # Speaker nameplate is still visible (e.g. bright character cape/particles
                # briefly washed out subtitle contrast): keep tracker state intact!
                self._empty_dialogue_streak = 0
                logger.debug(
                    "Dialogue gate found no dialogue while speaker '%s' is still visible; keeping tracker state.",
                    recognition.speaker,
                )
            else:
                self._empty_dialogue_streak += 1
                if self._empty_dialogue_streak >= self._empty_frames_before_reset:
                    # Only clear tracker state after several consecutive empty frames (~0.5s)
                    # with no speaker nameplate, so particle flickers never cause phantom replays.
                    self._tracker.reset()
                    logger.debug(
                        "Dialogue gate found no dialogue for %d consecutive frames; text tracker state cleared.",
                        self._empty_dialogue_streak,
                    )
        else:
            if dialogue_text:
                self._empty_dialogue_streak = 0
            if not dialogue_text and recognition.text:
                logger.debug(
                    "Dialogue gate found no dialogue while %d text boxes exist; speech suppressed.",
                    len(recognition.boxes),
                )

        step_start = time.perf_counter()
        dialogue_text, speaker_name = split_merged_speaker_prefix(dialogue_text, recognition.speaker)
        # 说话人只旁路传递：朗读内容始终是 request.text，speaker 不进入 TTS
        request = self._tracker.should_play(
            dialogue_text,
            speaker_name,
            speaker_title=recognition.speaker_title,
        )
        track_elapsed = (time.perf_counter() - step_start) * 1000
        logger.debug("Step [track] took %.1f ms", track_elapsed)
        if request is None:
            logger.debug("No new dialogue, skip.")
            return

        if self._dispatcher is not None:
            self._dispatcher.submit(request, frame=result.image)
