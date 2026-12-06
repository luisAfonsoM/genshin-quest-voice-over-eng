"""TTS 语音合成后端实现包。

提供基于不同引擎（Edge TTS、VITS 等）的具体合成实现。
"""

from genshin_voice_over.tts.backends.chatterbox_engine import ChatterboxTTSEngine
from genshin_voice_over.tts.backends.edge_tts_engine import EdgeTTSEngine
from genshin_voice_over.tts.backends.elevenlabs_engine import ElevenLabsTTSEngine
from genshin_voice_over.tts.backends.kokoro_engine import KokoroTTSEngine
from genshin_voice_over.tts.backends.qwen_engine import QwenTTSEngine
from genshin_voice_over.tts.backends.vits_engine import VITSEngine

__all__ = [
    "ChatterboxTTSEngine",
    "EdgeTTSEngine",
    "ElevenLabsTTSEngine",
    "KokoroTTSEngine",
    "QwenTTSEngine",
    "VITSEngine",
]
