"""WhisperASR: the re-transcribing partial logic (stubbed) and the MLX fixture.

Whisper is not a streaming model, so partials are produced by re-transcribing
the growing turn buffer at most every 600 ms of pushed audio; the stubbed
tests pin that pacing and the per-turn reset without any model. The ``mlx``
test decodes ``book_tuesday.wav`` and skips with a clear message when the
``full`` profile has not been pulled.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from duplex.asr.normalize import normalize_en
from duplex.asr.whisper import WhisperASR
from duplex.core.protocols import ASRStream
from duplex.core.types import ASREvent
from duplex.models.host import ModelHost
from duplex.models.registry import registry_from_env
from duplex.testing.fixtures import drain, frames_from_pcm, silence_frames

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "audio"
BOOK_TUESDAY = FIXTURES_DIR / "book_tuesday.wav"
BOOK_TUESDAY_TEXT = FIXTURES_DIR / "book_tuesday.txt"
MAX_WER = 0.15
SAMPLE_RATE = 16000


class StubWhisperASR(WhisperASR):
    """WhisperASR with the model call stubbed; records the buffer lengths."""

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("host", ModelHost("stub-whisper", lambda: object()))
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.transcribed_lengths: list[int] = []

    def _transcribe_blocking(self, model: object, model_path: str, pcm: np.ndarray) -> str:
        self.transcribed_lengths.append(int(pcm.size))
        return f"stub {len(self.transcribed_lengths)}"


async def start_consumer(stream: object) -> tuple[asyncio.Task[None], list[ASREvent]]:
    received: list[ASREvent] = []

    async def consume() -> None:
        await drain(stream.events(), received)  # type: ignore[attr-defined]

    task = asyncio.create_task(consume())
    await asyncio.sleep(0)
    return task, received


class EventWatcher:
    """Consumes a stream and lets the test await a condition, never a sleep."""

    def __init__(self) -> None:
        self.events: list[ASREvent] = []
        self._condition = asyncio.Condition()

    async def consume(self, stream: ASRStream) -> None:
        async for event in stream.events():
            async with self._condition:
                self.events.append(event)
                self._condition.notify_all()

    async def wait_for(self, count: int, *, limit_s: float = 10.0) -> None:
        """Block until at least ``count`` events arrived; fail with the count."""
        condition = self._condition

        async with condition:
            try:
                await asyncio.wait_for(
                    condition.wait_for(lambda: len(self.events) >= count), timeout=limit_s
                )
            except TimeoutError:
                raise AssertionError(
                    f"waited {limit_s:.0f} s for {count} ASR events, got {len(self.events)}"
                ) from None


async def test_partials_re_transcribe_at_most_every_600ms() -> None:
    """Each partial re-transcribes at least 600 ms of new audio.

    Driven by the audio itself, never by sleeps: the test pushes exactly one
    600 ms cadence window, waits for that partial to arrive (an event, not a
    timer), pushes the next window, and waits again. The worker cannot start
    the second transcription before the second window is pushed, so the
    buffer lengths are deterministic at any machine load.
    """
    engine = StubWhisperASR()
    stream = engine.open("cadence")
    watcher = EventWatcher()
    task = asyncio.create_task(watcher.consume(stream))

    for frame in silence_frames(30, start_ns=0):  # the first 600 ms of audio
        await stream.push(frame)
    await watcher.wait_for(1)

    for frame in silence_frames(30, start_ns=600_000_000):  # the second 600 ms
        await stream.push(frame)
    await watcher.wait_for(2)

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)

    lengths = engine.transcribed_lengths
    assert lengths == [600 * SAMPLE_RATE // 1000, 1200 * SAMPLE_RATE // 1000]
    deltas = np.diff([0, *lengths])
    assert (deltas >= 600 * SAMPLE_RATE // 1000).all()
    partials = [event for event in watcher.events if event.kind == "partial"]
    assert len(partials) == 2
    assert all(event.turn_id == 0 for event in partials)


async def test_finalize_returns_one_final_and_resets() -> None:
    engine = StubWhisperASR()
    stream = engine.open("reset")
    task, received = await start_consumer(stream)

    frames = silence_frames(20, start_ns=0)
    for frame in frames:
        await stream.push(frame)
    first = await stream.finalize()
    assert first.kind == "final"
    assert first.text == "stub 1"
    assert first.turn_id == 0
    assert first.t_mono_ns == frames[-1].t_mono_ns

    later = silence_frames(20, start_ns=1_000_000_000)
    for frame in later:
        await stream.push(frame)
    second = await stream.finalize()
    assert second.turn_id == 1
    assert second.t_mono_ns == later[-1].t_mono_ns

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)
    finals = [event for event in received if event.kind == "final"]
    assert [event.turn_id for event in finals] == [0, 1]


async def test_finalize_without_audio_is_empty_and_calls_no_model() -> None:
    engine = StubWhisperASR()
    stream = engine.open("empty")
    task, received = await start_consumer(stream)
    final = await stream.finalize()
    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)
    assert final.text == ""
    assert received == [final]
    assert engine.transcribed_lengths == []


@pytest.mark.parametrize(("spoken_s", "final_s"), [(20, 20), (55, 45)])
async def test_a_long_turn_keeps_its_beginning(spoken_s: int, final_s: int) -> None:
    """The final covers up to 45 s of speech; partials look at the last 15 s."""
    engine = StubWhisperASR()
    stream = engine.open("long")
    watcher = EventWatcher()
    task = asyncio.create_task(watcher.consume(stream))
    for _ in range(spoken_s * 50):
        await stream.push(silence_frames(1, start_ns=0)[0])
    await watcher.wait_for(1)
    await stream.finalize()
    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)
    assert engine.transcribed_lengths == [15 * SAMPLE_RATE, final_s * SAMPLE_RATE]


async def test_push_rejects_frames_that_are_not_16k() -> None:
    engine = StubWhisperASR()
    stream = engine.open("s1")
    from duplex.core.types import AudioFrame

    with pytest.raises(ValueError, match="16 kHz"):
        await stream.push(
            AudioFrame(pcm=np.zeros(480, dtype=np.int16), sample_rate=24000, t_mono_ns=0)
        )


def whisper_model_available() -> bool:
    try:
        path = registry_from_env().model_path("whisper-turbo")
    except Exception:
        return False
    return (path / "weights.safetensors").is_file() and (path / "config.json").is_file()


def wer(reference: str, hypothesis: str) -> float:
    import jiwer

    return float(jiwer.wer(normalize_en(reference), normalize_en(hypothesis)))


@pytest.mark.mlx
async def test_book_tuesday_final_wer_at_most_015() -> None:
    if not whisper_model_available():
        pytest.skip("SKIPPED (model missing: whisper-turbo)")
    pcm, rate = sf.read(BOOK_TUESDAY, dtype="int16")
    assert rate == SAMPLE_RATE
    reference = BOOK_TUESDAY_TEXT.read_text(encoding="utf-8").strip()

    engine = WhisperASR()
    stream = engine.open("wer")
    task, _received = await start_consumer(stream)
    for frame in frames_from_pcm(pcm, SAMPLE_RATE):
        await stream.push(frame)
    final = await stream.finalize()
    print(f"\nwhisper final: {final.text!r} (wer {wer(reference, final.text):.3f})")

    await stream.aclose()
    await asyncio.wait_for(task, timeout=5.0)
    assert final.kind == "final"
    assert wer(reference, final.text) <= MAX_WER
    await engine.aclose()
