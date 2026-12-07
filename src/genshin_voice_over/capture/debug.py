"""捕获帧调试转储。

在开启 debug 日志时，将捕获到的最新一帧覆盖写入应用本地目录
（默认 ``~/.genshin-quest-voice-over/last_capture.png``），
用于排查选区偏差、字幕未捕获、OCR 输入异常等问题。

落盘为调试旁路：任何失败（缺少图像编码依赖、目录不可写等）都只记录
一次警告并自我禁用，绝不向上传播异常干扰捕获主循环。
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import TYPE_CHECKING, Any, Literal

from genshin_voice_over.common import get_app_dir

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

# 落盘文件名：固定名称 + 覆盖写，始终只保留最后一张截图
DEFAULT_DUMP_FILENAME = "last_capture.png"

# 临时文件后缀：先写临时文件再原子替换，避免外部图片查看器读到半截文件
_TEMP_SUFFIX = ".tmp"

# 调试转储最小间隔（秒）：避免高频捕获时反复编码大图占用 CPU 与磁盘写入
_DEFAULT_MIN_INTERVAL_SECONDS = 10.0
# Downscale 4K/1440p debug dumps before PNG encoding (~15x faster, still crisp for diagnostics)
_MAX_DUMP_SIDE = 1280


class FrameDumper:
    """调试帧转储器。

    将捕获帧异步覆盖写入应用目录下的固定文件，始终只保留最后一张。
    落盘额外受日志级别与节流间隔门控，并在后台线程编码写盘，不阻塞捕获主循环。

    生命周期：构造 → dump() 循环（可 0 次）→ 丢弃。
    """

    def __init__(
        self,
        enabled: bool = False,
        filename: str = DEFAULT_DUMP_FILENAME,
        min_interval_seconds: float = _DEFAULT_MIN_INTERVAL_SECONDS,
    ) -> None:
        """初始化转储器。

        Args:
            enabled: 是否启用转储；False 时 dump() 恒为空操作。
            filename: 落盘文件名，相对应用本地目录。
            min_interval_seconds: 两次写盘之间的最小节流间隔（秒）；0 表示不节流。
        """
        self._enabled = enabled
        self._filename = filename
        self._min_interval = max(0.0, float(min_interval_seconds))
        self._last_dump_ts: float = 0.0
        self._lock = threading.Lock()
        self._writing = False
        # 目录路径缓存；None 表示尚未创建（首次写盘时创建）
        self._directory: Path | None = None

    @property
    def enabled(self) -> bool:
        """当前是否仍处于启用状态（失败自禁用后为 False）。"""
        return self._enabled

    @property
    def output_path(self) -> Path:
        """落盘文件的完整路径；目录此时可能尚未创建。

        Returns:
            应用本地目录下的目标文件路径。
        """
        return get_app_dir() / self._filename

    def dump(self, image: Any, output_format: Literal["bgr", "rgb", "pil"] = "bgr") -> None:
        """异步转储一帧图像到应用本地目录，覆盖上一次写入的文件。

        节流且非阻塞：若距上次落盘不足 ``min_interval_seconds`` 或后台编码尚未完成，
        直接跳过本帧，确保捕获主循环延迟保持在毫秒级。
        """
        if not self._enabled or not logger.isEnabledFor(logging.DEBUG):
            return

        now = time.monotonic()
        with self._lock:
            if self._writing:
                return
            if (
                self._min_interval > 0.0
                and self._last_dump_ts > 0.0
                and (now - self._last_dump_ts) < self._min_interval
            ):
                return
            self._writing = True
            self._last_dump_ts = now

        # 拷贝待写帧以免捕获后端复用缓冲区；若对象不支持 copy 则透传
        snapshot = image.copy() if hasattr(image, "copy") else image
        worker = threading.Thread(
            target=self._write_frame,
            args=(snapshot, output_format),
            name="frame-dumper",
            daemon=True,
        )
        worker.start()

    def _write_frame(self, image: Any, output_format: Literal["bgr", "rgb", "pil"]) -> None:
        start = time.perf_counter()
        try:
            cv2 = self._import_cv2()
            frame = self._to_bgr(image, output_format)
            target = self._ensure_directory() / self._filename
            temp_path = target.with_name(target.name + _TEMP_SUFFIX)
            temp_path.write_bytes(self._encode(cv2, frame, target.suffix))
            os.replace(temp_path, target)
        except Exception as exc:  # noqa: BLE001 - 调试旁路失败不得影响捕获主流程
            self._disable(exc)
            return
        finally:
            with self._lock:
                self._writing = False

        elapsed = (time.perf_counter() - start) * 1000
        logger.debug("Dumped capture frame to %s (%.1f ms)", target, elapsed)

    def _import_cv2(self) -> Any:
        """惰性导入图像编码依赖 cv2。

        Returns:
            cv2 模块对象。

        Raises:
            RuntimeError: opencv 未安装时抛出，附带可操作的安装提示。
        """
        try:
            import cv2  # pyrefly: ignore=missing-import  # 惰性导入，避免未安装时启动失败
        except ImportError as exc:
            raise RuntimeError(
                "opencv is not installed. Run `uv sync` to install opencv-python-headless for frame dump."
            ) from exc
        return cv2

    @staticmethod
    def _encode(cv2: Any, frame: Any, extension: str) -> bytes:
        """将帧编码为图像字节流。

        采用 imencode + Python 写文件而非 cv2.imwrite：后者在部分 OpenCV 构建
        （如本仓库使用的 headless 版）中缺少文件写出器，且对非 ASCII 路径
        （中文用户名等）会静默失败，而内存编码 + stdlib 写盘两者均可规避。

        Args:
            cv2: cv2 模块对象。
            frame: BGR 通道顺序的图像数据。
            extension: 目标文件扩展名（含前导点，如 ".png"），决定编码格式。

        Returns:
            编码后的图像字节流。

        Raises:
            OSError: 编码器不支持该扩展名或编码失败时抛出。
        """
        img = frame
        if hasattr(frame, "shape") and len(frame.shape) >= 2:
            h, w = frame.shape[:2]
            long_side = max(h, w)
            if long_side > _MAX_DUMP_SIDE:
                scale = _MAX_DUMP_SIDE / long_side
                img = cv2.resize(
                    frame,
                    (max(1, round(w * scale)), max(1, round(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
        params: list[int] = []
        if extension.lower() == ".png":
            params = [int(cv2.IMWRITE_PNG_COMPRESSION), 1]
        success, buffer = cv2.imencode(extension, img, params) if params else cv2.imencode(extension, img)
        if not success:
            raise OSError(f"cv2.imencode failed for extension '{extension}'.")
        return buffer.tobytes()

    @staticmethod
    def _to_bgr(image: Any, output_format: str) -> Any:
        """转换为编码器期望的 BGR 通道顺序。

        Args:
            image: 捕获帧（numpy 数组）。
            output_format: 图像通道顺序，仅 "rgb" 需要反转。

        Returns:
            可直接交给 cv2.imencode 的图像数据。
        """
        if output_format != "rgb":
            return image
        # DXCam 以 RGB 输出时通道顺序与 cv2 期望的 BGR 相反，需反转通道维
        return image[:, :, ::-1]

    def _ensure_directory(self) -> Path:
        """确保应用本地目录存在，并缓存其路径。

        Returns:
            已确保存在的应用本地目录路径。

        Raises:
            OSError: 目录创建失败（权限不足、路径被占用等）时抛出。
        """
        if self._directory is None:
            directory = get_app_dir()
            directory.mkdir(parents=True, exist_ok=True)
            self._directory = directory
        return self._directory

    def _disable(self, exc: Exception) -> None:
        """记录一次警告并永久关闭转储。

        Args:
            exc: 触发关闭的异常，用于日志说明。
        """
        self._enabled = False
        logger.warning("Capture frame dump failed and has been disabled: %s", exc)
