"""Unit tests for MiniAudioPlayer error propagation, interrupt cancellation, and _SpeechDispatcher."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

import pytest

from genshin_voice_over.app.pipeline import _SpeechDispatcher
from genshin_voice_over.app.player import AudioPlayer, MiniAudioPlayer
from genshin_voice_over.app.textproc import PlayRequest
from genshin_voice_over.tts.base import TextToSpeech, TTSConfig, TTSResult

if TYPE_CHECKING:
    from collections.abc import Iterator


def test_miniaudio_player_propagates_initial_error() -> None:
    pytest.importorskip("miniaudio")
    player = MiniAudioPlayer()
    player.initialize()
    try:

        def _broken_stream() -> Iterator[TTSResult]:
            raise RuntimeError("upstream 403 error")
            yield  # pragma: no cover

        with pytest.raises(RuntimeError, match="Decode worker ended with error"):
            player.play_stream(_broken_stream())
    finally:
        player.release()


def test_miniaudio_player_interrupt_unblocks_promptly() -> None:
    pytest.importorskip("miniaudio")
    player = MiniAudioPlayer()
    player.initialize()
    release_gate = threading.Event()
    try:

        def _hanging_stream() -> Iterator[TTSResult]:
            release_gate.wait(timeout=5.0)
            yield TTSResult(audio_data=b"", format="mp3", is_final=True)

        timer = threading.Timer(0.1, player.interrupt)
        timer.start()
        start = time.monotonic()
        # Should exit cleanly without raising once interrupted
        player.play_stream(_hanging_stream())
        elapsed = time.monotonic() - start
        timer.cancel()
        assert elapsed < 1.5, f"Interrupt took too long: {elapsed:.2f}s"
    finally:
        release_gate.set()
        player.release()


def test_miniaudio_player_streams_raw_pcm_chunks() -> None:
    pytest.importorskip("miniaudio")
    player = MiniAudioPlayer()
    player.initialize()
    try:
        # Stream two short 50 ms silent 24 kHz mono signed-16-bit PCM chunks
        chunk_bytes = b"\x00\x00" * 1200
        chunks = [
            TTSResult(audio_data=chunk_bytes, format="pcm", sample_rate=24000, text="Hello", is_final=False),
            TTSResult(audio_data=chunk_bytes, format="pcm", sample_rate=24000, text="Hello", is_final=True),
        ]
        player.play_stream(iter(chunks))
    finally:
        player.release()


def test_miniaudio_player_does_not_drop_eof_when_queue_is_full(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: fast streams (e.g. ElevenLabs) filling pcm_queue must never lose EOF sentinel."""
    pytest.importorskip("miniaudio")
    monkeypatch.setattr(MiniAudioPlayer, "_BUFFER_MAX_CHUNKS", 2)
    player = MiniAudioPlayer()
    player.initialize()
    try:
        # 5x 40 ms silent 24 kHz PCM chunks (200 ms total) — exceeds _BUFFER_MAX_CHUNKS=2
        chunk_bytes = b"\x00\x00" * 960
        chunks = [
            TTSResult(audio_data=chunk_bytes, format="pcm", sample_rate=24000, text="fast", is_final=(idx == 4))
            for idx in range(5)
        ]
        start = time.monotonic()
        player.play_stream(iter(chunks))
        elapsed = time.monotonic() - start
        assert elapsed < 2.0, f"Playback hung waiting for dropped EOF sentinel ({elapsed:.2f}s)"
    finally:
        player.release()


class _FakeTTS(TextToSpeech):
    def __init__(self) -> None:
        self._init = True

    def initialize(self, config: TTSConfig) -> bool:
        return True

    def synthesize(self, text: str, voice: str | None = None) -> TTSResult:
        return TTSResult(audio_data=text.encode(), format="wav", text=text, is_final=True)

    def synthesize_stream(self, text: str, voice: str | None = None) -> Iterator[TTSResult]:
        yield TTSResult(audio_data=text.encode(), format="wav", text=text, is_final=True)

    def release(self) -> None:
        self._init = False

    @property
    def is_initialized(self) -> bool:
        return self._init

    @property
    def supports_streaming(self) -> bool:
        return True

    @property
    def available_voices(self) -> list[str]:
        return ["en-US-JennyNeural"]


class _InterruptibleFakePlayer(AudioPlayer):
    def __init__(self) -> None:
        self.started: list[str] = []
        self.interrupted_count = 0
        self._cancel = threading.Event()
        self.first_started = threading.Event()
        self.second_done = threading.Event()

    def initialize(self) -> bool:
        return True

    @property
    def is_initialized(self) -> bool:
        return True

    @property
    def supports_streaming(self) -> bool:
        return True

    def interrupt(self) -> None:
        self.interrupted_count += 1
        self._cancel.set()

    def play(self, result: TTSResult) -> None:
        self.play_stream(iter([result]))

    def play_stream(self, chunks: Iterator[TTSResult]) -> None:
        self._cancel.clear()
        items = list(chunks)
        if not items:
            return
        label = items[0].text
        self.started.append(label)
        if label == "Line one":
            self.first_started.set()
            # Simulate long playback that waits until interrupted
            self._cancel.wait(timeout=3.0)
        elif label == "Line two":
            self.second_done.set()

    def release(self) -> None:
        self.interrupt()


def test_speech_dispatcher_interrupts_previous_full_line() -> None:
    tts = _FakeTTS()
    player = _InterruptibleFakePlayer()
    dispatcher = _SpeechDispatcher(tts, player, voice_router=None)
    try:
        dispatcher.submit(PlayRequest(text="Line one", kind="full", speaker="Musina"))
        assert player.first_started.wait(timeout=1.0), "First line did not start"

        dispatcher.submit(PlayRequest(text="Line two", kind="full", speaker="Musina"))
        assert player.second_done.wait(timeout=1.0), "Second line did not start after interrupting first"
        assert player.interrupted_count >= 1
        assert player.started == ["Line one", "Line two"]
    finally:
        dispatcher.stop()


def test_speech_dispatcher_queues_delta_without_interrupting_active_full_line() -> None:
    tts = _FakeTTS()
    played: list[str] = []
    first_started = threading.Event()
    release_first = threading.Event()
    second_done = threading.Event()

    class _QueueCheckingPlayer(AudioPlayer):
        def __init__(self) -> None:
            self.interrupted_count = 0

        def initialize(self) -> bool:
            return True

        @property
        def is_initialized(self) -> bool:
            return True

        @property
        def supports_streaming(self) -> bool:
            return True

        def interrupt(self) -> None:
            self.interrupted_count += 1
            release_first.set()

        def play(self, result: TTSResult) -> None:
            self.play_stream(iter([result]))

        def play_stream(self, chunks: Iterator[TTSResult]) -> None:
            release_first.clear()
            items = list(chunks)
            if not items:
                return
            label = items[0].text
            played.append(label)
            if label == "Sentence one.":
                first_started.set()
                release_first.wait(timeout=1.5)
            elif label == "Sentence two.":
                second_done.set()

        def release(self) -> None:
            self.interrupt()

    player = _QueueCheckingPlayer()
    dispatcher = _SpeechDispatcher(tts, player, voice_router=None)
    try:
        dispatcher.submit(PlayRequest(text="Sentence one.", kind="full", speaker="Monsieur Os"))
        assert first_started.wait(timeout=1.0)
        interrupts_before_delta = player.interrupted_count

        # Delta must NOT interrupt active Sentence one, and must play right after it finishes
        dispatcher.submit(PlayRequest(text="Sentence two.", kind="delta", speaker="Monsieur Os"))
        assert player.interrupted_count == interrupts_before_delta
        release_first.set()
        assert second_done.wait(timeout=1.5)
        assert played == ["Sentence one.", "Sentence two."]
        assert player.interrupted_count == interrupts_before_delta
    finally:
        dispatcher.stop()


def test_speech_dispatcher_presynthesizes_delta_while_previous_sentence_plays() -> None:
    synth_done_for_second = threading.Event()
    first_playing = threading.Event()
    release_first = threading.Event()
    second_played = threading.Event()
    played: list[str] = []

    class _TrackingTTS(_FakeTTS):
        def synthesize_stream(self, text: str, voice: str | None = None) -> Iterator[TTSResult]:
            yield TTSResult(audio_data=b"wav", format="wav", text=text, is_final=True)
            if text == "Sentence two.":
                synth_done_for_second.set()

    class _BlockingFirstPlayer(AudioPlayer):
        def initialize(self) -> bool:
            return True

        @property
        def is_initialized(self) -> bool:
            return True

        @property
        def supports_streaming(self) -> bool:
            return True

        def interrupt(self) -> None:
            release_first.set()

        def play(self, result: TTSResult) -> None:
            self.play_stream(iter([result]))

        def play_stream(self, chunks: Iterator[TTSResult]) -> None:
            release_first.clear()
            items = list(chunks)
            if not items:
                return
            label = items[0].text
            played.append(label)
            if label == "Sentence one.":
                first_playing.set()
                release_first.wait(timeout=2.0)
            elif label == "Sentence two.":
                second_played.set()

        def release(self) -> None:
            self.interrupt()

    dispatcher = _SpeechDispatcher(_TrackingTTS(), _BlockingFirstPlayer(), voice_router=None)
    try:
        dispatcher.submit(PlayRequest(text="Sentence one.", kind="full", speaker="Monsieur Os"))
        assert first_playing.wait(timeout=1.0)

        # Submit Sentence two while Sentence one is STILL playing: synthesis must complete in background!
        dispatcher.submit(PlayRequest(text="Sentence two.", kind="delta", speaker="Monsieur Os"))
        assert synth_done_for_second.wait(timeout=1.0), "Sentence two was not pre-synthesized during Sentence one"

        # Now let Sentence one finish -> Sentence two plays immediately from pre-synthesized buffer
        release_first.set()
        assert second_played.wait(timeout=1.0)
        assert played == ["Sentence one.", "Sentence two."]
    finally:
        dispatcher.stop()
