"""音频播放抽象与基于 winsound 的实现。

MVP 阶段使用 Windows 内置的 ``winsound`` 播放音频，零第三方依赖。
通过抽象接口 ``AudioPlayer`` 屏蔽播放细节，便于后续接入 PyAudio 等专业播放库。
"""

from __future__ import annotations

import contextlib
import io
import itertools
import logging
import os
import queue
import struct
import tempfile
import threading
import time
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator
    from types import ModuleType

    from genshin_voice_over.tts import TTSResult

logger = logging.getLogger(__name__)

_STREAMING_WAV_DATA_SIZE = 0x7FFFF000


def _build_streaming_wav_header(sample_rate: int, nchannels: int = 1, sample_width: int = 2) -> bytes:
    """Build a 44-byte RIFF/WAVE header for an unbounded signed-16-bit PCM byte stream."""
    byte_rate = sample_rate * nchannels * sample_width
    block_align = nchannels * sample_width
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        _STREAMING_WAV_DATA_SIZE + 36,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        nchannels,
        sample_rate,
        byte_rate,
        block_align,
        sample_width * 8,
        b"data",
        _STREAMING_WAV_DATA_SIZE,
    )


def _decode_to_wav(audio_data: bytes, sample_rate: int = 44100, channels: int = 2) -> bytes:
    """用 miniaudio 将非 WAV 音频解码并封装为 WAV 字节。

    使用 ``miniaudio.decode`` 自动识别输入容器，可解码 MP3、OGG、FLAC 等格式。

    Args:
        audio_data: 待解码的音频字节。
        sample_rate: 目标采样率，miniaudio 会重采样到此值。
        channels: 目标声道数。

    Returns:
        可被 winsound 播放的 WAV 字节。

    Raises:
        RuntimeError: 依赖库 miniaudio 未安装时抛出。
    """
    try:
        import miniaudio  # pyrefly: ignore=missing-import  # 惰性导入，未安装时优雅降级
    except ImportError as exc:
        raise RuntimeError(
            "miniaudio is not installed. Run `uv sync --extra playback` to enable non-WAV playback."
        ) from exc

    decoded = miniaudio.decode(
        audio_data,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=channels,
        sample_rate=sample_rate,
    )
    pcm = decoded.samples.tobytes()

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        # 写入实际解码得到的声道数，确保 WAV 头与 PCM 负载一致
        wav_file.setnchannels(decoded.nchannels)
        wav_file.setsampwidth(decoded.sample_width)
        wav_file.setframerate(decoded.sample_rate)
        wav_file.writeframes(pcm)
    return buffer.getvalue()


class AudioPlayer(ABC):
    """音频播放抽象基类。

    所有播放器实现必须继承此类并实现 play/release 方法。
    生命周期：initialize() → play()/play_stream() 循环 → release()

    提供两种播放模式：
    - play: 一次性播放一段完整音频，阻塞到播完（降级路径）。
    - play_stream: 流式播放，边接收 chunk 边播放，与 TTS 合成并行（低延迟路径）。
    默认实现假定不支持流式，子类可通过覆写 supports_streaming/play_stream 开启。
    """

    @abstractmethod
    def play(self, result: TTSResult) -> None:
        """播放一段合成音频。

        Args:
            result: TTS 合成结果，包含音频数据与格式信息。
        """
        ...

    def play_stream(self, chunks: Iterator[TTSResult]) -> None:
        """流式播放合成音频片段。

        逐块从 ``chunks`` 读取音频数据并立即播放，与上游合成并行，降低感知延迟。
        默认实现不支持流式，抛出 NotImplementedError，调用方应据此降级为 play()。

        Args:
            chunks: TTS 流式合成结果迭代器。

        Raises:
            NotImplementedError: 该播放器不支持流式播放时抛出。
        """
        raise NotImplementedError("This player does not support streaming playback.")

    @property
    def supports_streaming(self) -> bool:
        """当前是否支持流式播放（play_stream）。

        默认返回 False，子类（如基于 miniaudio 的流式播放器）可覆写为 True。
        """
        return False

    def interrupt(self) -> None:
        """Request immediate cancellation of any active playback.

        Safe to call from another thread; subclasses with active audio output
        should stop playback promptly so the next dialogue line can start.
        """
        return None

    @abstractmethod
    def release(self) -> None:
        """释放播放器占用的资源。

        调用后如需再次使用，需要重新调用 initialize()。
        """
        ...

    @abstractmethod
    def initialize(self) -> bool:
        """初始化播放能力。

        Returns:
            True 表示初始化成功。

        Raises:
            RuntimeError: 初始化失败时抛出。
        """
        ...

    @property
    @abstractmethod
    def is_initialized(self) -> bool:
        """当前是否已初始化并处于可用状态。"""
        ...


class WinsoundPlayer(AudioPlayer):
    """基于 winsound 的音频播放实现。

    生命周期：initialize() → play() 循环 → release()。

    ``winsound.PlaySound`` 原生仅支持 WAV：
    - 对 ``format == "wav"`` 的音频直接写入临时文件并播放；
    - 对 MP3 等其他格式，优先用 ``miniaudio`` 解码为 WAV 后再播放；
    - 若 miniaudio 未安装，记录提示日志并跳过，不阻塞主循环。

    依赖库 ``winsound`` 仅在 initialize() 时惰性导入，
    非 Windows 平台未安装时抛出带明确提示的 RuntimeError。
    """

    def __init__(self) -> None:
        """初始化实例，尚未建立播放能力。"""
        self._winsound: ModuleType | None = None
        self._initialized = False

    def initialize(self) -> bool:
        """初始化 winsound 播放能力。

        Returns:
            True 表示初始化成功。

        Raises:
            RuntimeError: winsound 不可用（非 Windows 平台）时抛出。
        """
        try:
            import winsound  # 非 Windows 平台导入失败，winsound 为系统内置模块
        except ImportError as exc:
            raise RuntimeError("winsound is not available on this platform.") from exc

        self._winsound = winsound
        self._initialized = True
        logger.info("Winsound player initialized.")
        return True

    def play(self, result: TTSResult) -> None:
        """播放一段合成音频。

        Args:
            result: TTS 合成结果。

        Raises:
            RuntimeError: 播放器未初始化时抛出。
        """
        if not self._initialized or self._winsound is None:
            raise RuntimeError("Winsound player is not initialized.")
        if not result.audio_data:
            return

        audio_format = (result.format or "wav").lower()
        if audio_format == "wav":
            wav_data = result.audio_data
        else:
            # winsound 原生仅支持 WAV，先用 miniaudio 将音频解码为 WAV
            try:
                wav_data = _decode_to_wav(result.audio_data)
            except RuntimeError as exc:
                logger.info("Skip playback: %s", exc)
                return
            except Exception as exc:  # noqa: BLE001 - 解码失败不应中断主循环
                logger.warning("Failed to decode audio format '%s': %s", audio_format, exc)
                return

        # 用 mkstemp 独占创建临时文件，避免基于可预测路径的不安全写入
        fd, temp_path_str = tempfile.mkstemp(prefix="genshin_vo_", suffix=".wav")
        os.close(fd)
        temp_path = Path(temp_path_str)
        try:
            temp_path.write_bytes(wav_data)
            self._winsound.PlaySound(str(temp_path), self._winsound.SND_FILENAME)
        except Exception as exc:  # noqa: BLE001 - 播放失败不应中断主循环
            logger.warning("Failed to play audio: %s", exc)
        finally:
            temp_path.unlink(missing_ok=True)

    def interrupt(self) -> None:
        """Purge any currently playing winsound audio."""
        if self._winsound is not None:
            with contextlib.suppress(Exception):
                self._winsound.PlaySound(None, self._winsound.SND_PURGE)

    def release(self) -> None:
        """释放播放器占用的资源。"""
        self.interrupt()
        self._winsound = None
        self._initialized = False
        logger.info("Winsound player released.")

    @property
    def is_initialized(self) -> bool:
        """当前是否已初始化并处于可用状态。"""
        return self._initialized


class MiniAudioPlayer(AudioPlayer):
    """基于 miniaudio.PlaybackDevice 的流式播放实现。

    生命周期：initialize() → play()/play_stream() → release()。

    使用 miniaudio 的低延迟输出设备，通过回调生成器按需拉取 PCM 数据，
    与上游 TTS 流式合成并行，实现真正的边合成边播放，降低感知延迟。

    - play_stream(chunks): 流式播放，边解码 MP3/PCM chunk 边写入输出设备。
    - play(result): 兼容一次性播放，阻塞到播放结束（降级路径）。
    - supports_streaming: 恒为 True。

    依赖库 ``miniaudio`` 仅在 initialize() 时惰性导入，
    未安装时抛出带明确提示的 RuntimeError。
    """

    #: SIGNED16 采样格式下每样本字节数
    _SAMPLE_BYTES = 2
    #: PCM 缓冲队列容量（上限，防止原始 chunk 解码速度过快导致内存膨胀）
    _BUFFER_MAX_CHUNKS = 192
    #: 设备回调在缓冲暂时耗尽时，等待解码线程补充的最长时间（秒）。
    #: 解码通常能在数十毫秒内补充数据，优先等待而非立即插入静音，避免产生爆音。
    _BUFFER_WAIT_TIMEOUT = 0.1
    #: 缓冲不足且等待超时后回退输出的静音时长（秒），用于平滑网络/解码尖峰。
    _SILENCE_BRIDGE_SECONDS = 0.02
    #: done 等待的轮询间隔（秒），设备异常停止时用于超时退出，避免主循环挂死。
    _DONE_POLL_SECONDS = 0.5
    #: 播放结束后排空缓冲队列、等待解码线程退出的总截止时间（秒）。
    #: 超过该时限后放弃等待，防止解码线程异常时清理过程被无限阻塞。
    _CLEANUP_TIMEOUT_SECONDS = 5.0

    def __init__(self, nchannels: int = 2, sample_rate: int = 44100) -> None:
        """初始化实例，尚未建立播放能力。

        Args:
            nchannels: 输出声道数。
            sample_rate: 输出采样率（Hz）。
        """
        self._nchannels = nchannels
        self._sample_rate = sample_rate
        self._miniaudio: Any = None
        self._device: Any = None
        self._initialized = False
        self._cancel_lock = threading.Lock()
        self._active_cancel: threading.Event | None = None

    def interrupt(self) -> None:
        """Signal the active streaming playback to stop immediately."""
        with self._cancel_lock:
            if self._active_cancel is not None:
                self._active_cancel.set()
        if self._device is not None:
            with contextlib.suppress(Exception):
                self._device.stop()

    def initialize(self) -> bool:
        """初始化 miniaudio 输出设备。

        Returns:
            True 表示初始化成功。

        Raises:
            RuntimeError: 依赖库 miniaudio 未安装或初始化失败时抛出。
        """
        try:
            import miniaudio  # pyrefly: ignore=missing-import  # 惰性导入，未安装时优雅降级
        except ImportError as exc:
            raise RuntimeError(
                "miniaudio is not installed. Run `uv sync --extra playback` to enable streaming playback."
            ) from exc

        try:
            device = miniaudio.PlaybackDevice(
                output_format=miniaudio.SampleFormat.SIGNED16,
                nchannels=self._nchannels,
                sample_rate=self._sample_rate,
            )
        except Exception as exc:  # noqa: BLE001 - 设备初始化失败统一转为 RuntimeError
            raise RuntimeError(f"Failed to initialize miniaudio playback device: {exc}") from exc

        self._miniaudio = miniaudio
        self._device = device
        self._initialized = True
        logger.info("MiniAudio player initialized.")
        return True

    def play(self, result: TTSResult) -> None:
        """一次性播放一段合成音频，阻塞到播放结束。

        Args:
            result: TTS 合成结果。

        Raises:
            RuntimeError: 播放器未初始化时抛出。
        """
        if not self._initialized or self._device is None:
            raise RuntimeError("MiniAudio player is not initialized.")
        self.play_stream(iter([result]))

    def play_stream(self, chunks: Iterator[TTSResult]) -> None:
        """流式播放合成音频片段，边接收边播放。

        通过设备回调生成器按需从 ``chunks`` 拉取音频并解码播放，
        与上游 TTS 合成并行。方法阻塞到整个流播放完成。

        Args:
            chunks: TTS 流式合成结果迭代器。

        Raises:
            RuntimeError: 播放器未初始化时抛出。
        """
        if not self._initialized or self._device is None or self._miniaudio is None:
            raise RuntimeError("MiniAudio player is not initialized.")

        miniaudio = self._miniaudio
        device = self._device
        nchannels = self._nchannels
        sample_rate = self._sample_rate
        sample_bytes = self._SAMPLE_BYTES
        framesize = nchannels * sample_bytes
        done = threading.Event()
        cancel = threading.Event()
        with self._cancel_lock:
            self._active_cancel = cancel

        # 已解码的 PCM 缓冲队列：解码工作线程写入，设备回调线程消费。
        # 队列作为缓冲层吸收网络传输与 MP3 解码的抖动，保证设备回调始终有数据可播，
        # 避免因同步解码导致的播放停顿。每个元素为流式解码器产出的一段 PCM。
        pcm_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=self._BUFFER_MAX_CHUNKS)
        decode_error: list[BaseException | None] = []

        class _ChunkStreamSource(miniaudio.StreamableSource):
            """将 TTS 流式 chunk 字节暴露为 miniaudio 的连续字节流。

            miniaudio 的 MP3 解码器在逐块解码时会因块边界非帧对齐而丢失部分帧，
            导致音频变短、语速变快。通过本类把原始 chunk 字节连续地喂给同一个
            解码器，保持解码状态，从而避免丢帧。
            """

            def __init__(self, chunk_iter: Iterator[TTSResult], prefix: bytes = b"") -> None:
                self._buffer = prefix
                self._done = False
                self._iter = chunk_iter

            def _refill(self) -> None:
                while not self._buffer and not self._done and not cancel.is_set():
                    try:
                        chunk = next(self._iter)
                    except StopIteration:
                        self._done = True
                        break
                    if chunk.audio_data:
                        self._buffer += chunk.audio_data

            def read(self, num_bytes: int) -> bytes | memoryview:
                """返回最多 ``num_bytes`` 字节，字节不足时从 chunk 迭代器补充。"""
                if cancel.is_set():
                    return b""
                self._refill()
                if not self._buffer or cancel.is_set():
                    return b""
                segment = self._buffer[:num_bytes]
                self._buffer = self._buffer[num_bytes:]
                return segment

            def seek(self, _offset: int, _origin: Any) -> bool:
                """流式源不可 seek，返回 False。"""
                return False

        def _put_pcm(item: bytes | None) -> bool:
            while not cancel.is_set():
                try:
                    pcm_queue.put(item, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        # Sub-slice decoded PCM from per-chunk WAV/non-MP3 streams into ~100ms blocks
        # so interrupt() stays responsive mid-sentence and queue memory stays bounded.
        pcm_slice_bytes = max(framesize, (sample_rate // 10) * framesize)

        def _decode_worker() -> None:
            """后台解码线程：支持连续 MP3 流与分片 WAV/容器流，PCM 入队。"""
            try:
                chunk_iter = iter(chunks)
                first_chunk: TTSResult | None = None
                for candidate in chunk_iter:
                    if cancel.is_set():
                        return
                    if candidate.audio_data:
                        first_chunk = candidate
                        break
                if first_chunk is None or cancel.is_set():
                    return

                stream_format = (first_chunk.format or "mp3").lower()
                chained = itertools.chain([first_chunk], chunk_iter)

                if stream_format == "mp3":
                    source = _ChunkStreamSource(chained)
                    # 用同一个流式解码器处理所有 MP3 chunk，保持解码器内部状态，
                    # 避免逐块 miniaudio.decode 在块边界丢失帧导致音频变短。
                    decoder = miniaudio.stream_any(
                        source,
                        source_format=miniaudio.FileFormat.MP3,
                        output_format=miniaudio.SampleFormat.SIGNED16,
                        nchannels=nchannels,
                        sample_rate=sample_rate,
                    )
                    for pcm_arr in decoder:
                        if cancel.is_set():
                            break
                        pcm = pcm_arr.tobytes()
                        if not pcm:
                            continue
                        if not _put_pcm(pcm):
                            break
                elif stream_format == "pcm":
                    # Continuous raw mono SIGNED16 PCM stream (e.g. token-level streaming from
                    # Chatterbox-Turbo). Feeding a streaming WAV header into miniaudio.stream_any
                    # keeps the internal resampler state continuous across every chunk boundary.
                    pcm_sr = first_chunk.sample_rate or 24000
                    wav_header = _build_streaming_wav_header(pcm_sr, nchannels=1, sample_width=2)
                    source = _ChunkStreamSource(chained, prefix=wav_header)
                    decoder = miniaudio.stream_any(
                        source,
                        source_format=miniaudio.FileFormat.WAV,
                        output_format=miniaudio.SampleFormat.SIGNED16,
                        nchannels=nchannels,
                        sample_rate=sample_rate,
                    )
                    for pcm_arr in decoder:
                        if cancel.is_set():
                            break
                        pcm = pcm_arr.tobytes()
                        if not pcm:
                            continue
                        if not _put_pcm(pcm):
                            break
                else:
                    # Per-chunk self-contained audio (e.g. WAV sentences from Kokoro / VITS):
                    # decode each chunk cleanly to SIGNED16 stereo PCM at device sample_rate.
                    for chunk in chained:
                        if cancel.is_set():
                            break
                        if not chunk.audio_data:
                            continue
                        decoded = miniaudio.decode(
                            chunk.audio_data,
                            output_format=miniaudio.SampleFormat.SIGNED16,
                            nchannels=nchannels,
                            sample_rate=sample_rate,
                        )
                        pcm = decoded.samples.tobytes()
                        for offset in range(0, len(pcm), pcm_slice_bytes):
                            if cancel.is_set():
                                break
                            if not _put_pcm(pcm[offset : offset + pcm_slice_bytes]):
                                break
            except BaseException as exc:  # noqa: BLE001 - 跨线程传递异常
                if not cancel.is_set():
                    decode_error.append(exc)
            finally:
                # Block (polling cancel) until the EOF sentinel enters the queue; put_nowait()
                # silently dropped EOF whenever a fast backend (e.g. ElevenLabs) filled pcm_queue.
                _put_pcm(None)

        worker = threading.Thread(target=_decode_worker, daemon=True)
        worker.start()

        def _clear_active_cancel() -> None:
            with self._cancel_lock:
                if self._active_cancel is cancel:
                    self._active_cancel = None

        # 预取首个 PCM 块，让解码线程先跑起来、缓冲队列尽快填满，
        # 设备一启动就有数据可播，降低首帧延迟与初期停顿。
        # 等待过程按短超时轮询 cancel，确保外部 interrupt() 能立即退出。
        first: bytes | None = None
        while not cancel.is_set():
            try:
                first = pcm_queue.get(timeout=0.05)
                pcm_queue.task_done()
                break
            except queue.Empty:
                if not worker.is_alive():
                    break
        if cancel.is_set() or first is None:
            worker.join(timeout=1.0 if cancel.is_set() else 5.0)
            _clear_active_cancel()
            if not cancel.is_set() and decode_error:
                logger.warning("Decode worker ended with error before playback: %s", decode_error[0])
                raise RuntimeError(f"Decode worker ended with error: {decode_error[0]}") from decode_error[0]
            return

        # Hardware output buffer drain silence (~160 ms) yielded after the last PCM frame
        # so WASAPI/CoreAudio finishes physically playing the final syllable ("-ng", "-s")
        # before device.stop()/close() tears down the audio buffer.
        drain_bytes = int(sample_rate * 0.16) * framesize

        def _feed(initial: bytes) -> Generator[bytes, int, None]:
            """设备回调生成器：从缓冲队列累积整块已解码 PCM，按请求帧数切片播放。"""
            frames_required = yield b""  # 素数化占位
            need = max(frames_required, 1) * framesize
            pending = initial
            while not cancel.is_set():
                # 连续非阻塞取队列累积，直到 pending 满足请求帧数，或队列暂时无数据。
                while len(pending) < need and not cancel.is_set():
                    try:
                        pcm = pcm_queue.get_nowait()
                        pcm_queue.task_done()
                    except queue.Empty:
                        break
                    if pcm is None:
                        if pending and not cancel.is_set():
                            frames_required = yield pending
                        # Feed short silence to flush the hardware output buffer cleanly
                        remaining_drain = drain_bytes
                        while remaining_drain > 0 and not cancel.is_set():
                            step = max(frames_required, 1) * framesize
                            chunk_len = min(remaining_drain, step)
                            frames_required = yield b"\x00" * chunk_len
                            remaining_drain -= chunk_len
                        done.set()
                        return
                    pending += pcm
                if cancel.is_set():
                    break
                if len(pending) >= need:
                    segment = pending[:need]
                    pending = pending[need:]
                    frames_required = yield segment
                    need = max(frames_required, 1) * framesize
                    continue
                try:
                    pcm = pcm_queue.get(timeout=self._BUFFER_WAIT_TIMEOUT)
                    pcm_queue.task_done()
                except queue.Empty:
                    if cancel.is_set():
                        break
                    logger.debug(
                        "MiniAudio playback buffer underrun (inserted %.1f ms silence).",
                        (need / framesize) * 1000.0 / sample_rate,
                    )
                    frames_required = yield b"\x00" * need
                    need = max(frames_required, 1) * framesize
                    continue
                if pcm is None:
                    if pending and not cancel.is_set():
                        frames_required = yield pending
                    remaining_drain = drain_bytes
                    while remaining_drain > 0 and not cancel.is_set():
                        step = max(frames_required, 1) * framesize
                        chunk_len = min(remaining_drain, step)
                        frames_required = yield b"\x00" * chunk_len
                        remaining_drain -= chunk_len
                    done.set()
                    return
                if len(pcm) == 0:
                    continue
                pending += pcm
            done.set()

        generator = _feed(first)
        playback_failed = False  # 标记播放阶段是否已抛出异常，供 finally 决定是否传播解码错误
        try:
            next(generator)  # 素数化生成器，满足 PlaybackDevice.start 的契约
            if not cancel.is_set():
                device.start(generator)
                # Wait until _feed() has finished yielding both the final PCM and drain silence;
                # never break early just because worker finished decoding while audio is still playing!
                while not done.wait(timeout=0.05):
                    if cancel.is_set():
                        break
        except Exception as exc:  # noqa: BLE001 - 播放失败不吞掉异常，交由调用方降级
            if not cancel.is_set():
                logger.warning("Failed to stream playback: %s", exc)
                playback_failed = True
                raise RuntimeError(f"Failed to stream playback: {exc}") from exc
        finally:
            with contextlib.suppress(Exception):  # 停止设备失败可忽略
                device.stop()
            with contextlib.suppress(Exception):  # 关闭生成器异常可忽略，不替换原始异常
                generator.close()
            cleanup_timeout = 1.0 if cancel.is_set() else self._CLEANUP_TIMEOUT_SECONDS
            deadline = time.monotonic() + cleanup_timeout
            while worker.is_alive() and time.monotonic() < deadline:
                try:
                    pcm_queue.get(timeout=0.05)
                    pcm_queue.task_done()
                except queue.Empty:
                    continue
            worker.join(timeout=cleanup_timeout)
            _clear_active_cancel()
            if decode_error and not playback_failed and not cancel.is_set():
                logger.warning("Decode worker ended with error: %s", decode_error[0])
                raise RuntimeError(f"Decode worker ended with error: {decode_error[0]}") from decode_error[0]

    def release(self) -> None:
        """释放播放器占用的资源。"""
        if self._device is not None:
            try:
                self._device.stop()
                self._device.close()
            except Exception:  # noqa: BLE001 - 关闭失败可忽略
                pass
        self._device = None
        self._miniaudio = None
        self._initialized = False
        logger.info("MiniAudio player released.")

    @property
    def is_initialized(self) -> bool:
        """当前是否已初始化并处于可用状态。"""
        return self._initialized

    @property
    def supports_streaming(self) -> bool:
        """当前是否支持流式播放。MiniAudioPlayer 恒为 True。"""
        return True
