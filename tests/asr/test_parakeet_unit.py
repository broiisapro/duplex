"""ParakeetASR buffering, cadence and reset logic with a stub model (no MLX).

The stub engine replaces the one host-thread model call, so these tests run
on any platform and never touch the GPU lock.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable

import numpy as np
import pytest

from duplex.asr.parakeet import ParakeetASR
from duplex.core.types import ASREvent, AudioFrame
from duplex.models.host import ModelHost
from duplex.testing.fixtures import drain, frames_from_pcm, silence_frames


class StubParakeetASR(ParakeetASR):
    """ParakeetASR with the MLX call stubbed out and recorded.

    Clear ``gate`` to hold the model thread inside a decode until the test sets
    it again, or until the engine asks the decode to stop.
    """

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("host", ModelHost("stub-parakeet", lambda: object()))
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.decoded_batches: list[np.ndarray] = []
        self.stopped = 0
        self.gate = threading.Event()
        self.gate.set()

    def _transcribe_blocking(
        self, model: object, pcm: np.ndarray, stop: Callable[[], bool] | None = None
    ) -> str:
        self.decoded_batches.append(pcm.copy())
        text = f"decode {len(self.decoded_batches)}"
        deadline = time.monotonic() + 10.0
        while not self.gate.wait(0.001):
            if stop is not None and stop():
                self.stopped += 1
                return "stopped early"
            assert time.monotonic() < deadline, "the test never released the model thread"
        return text


async def start_consumer(stream: object) -> tuple[asyncio.Task[None], list[ASREvent]]:
    received: list[ASREvent] = []

    async def consume() -> None:
        await drain(stream.events(), received)  # type: ignore[attr-defined]

    task = asyncio.create_task(consume())
    await asyncio.sleep(0)
    return task, received


async def settle_until(predicate: Callable[[], bool], *, timeout_s: float = 10.0) -> None:
    """Wait until ``predicate()`` is true.

    The model runs on a real thread, so a number of event loop turns says
    nothing about whether it has finished.
    """
    deadline = time.monotonic() + timeout_s
    while not predicate():
        assert time.monotonic() < deadline, f"not true after {timeout_s} s"
        await asyncio.sleep(0.001)


def partials(events: list[ASREvent]) -> list[ASREvent]:
    return [event for event in events if event.kind == "partial"]


async def test_each_300ms_of_audio_gives_a_partial_of_the_whole_turn() -> None:
    engine = StubParakeetASR(lead_pad_ms=0, tail_pad_ms=0)
    stream = engine.open("s1")
    task, received = await start_consumer(stream)

    frames = silence_frames(30, start_ns=1_000)
    for frame in frames[:15]:
        await stream.push(frame)
    await settle_until(lambda: len(received) == 1)
    for frame in frames[15:]:
        await stream.push(frame)
    await settle_until(lambda: len(received) == 2)

    assert [len(batch) for batch in engine.decoded_batches] == [15 * 320, 30 * 320]
    assert [event.text for event in partials(received)] == ["decode 1", "decode 2"]
    assert [event.turn_id for event in received] == [0, 0]
    assert [event.t_mono_ns for event in received] == [frames[14].t_mono_ns, frames[29].t_mono_ns]

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


async def test_only_one_partial_is_decoded_at_a_time() -> None:
    engine = StubParakeetASR(lead_pad_ms=0, tail_pad_ms=0)
    engine.gate.clear()
    stream = engine.open("s1")
    task, received = await start_consumer(stream)

    frames = silence_frames(60)
    for frame in frames[:15]:
        await stream.push(frame)
    await settle_until(lambda: len(engine.decoded_batches) == 1)
    for frame in frames[15:]:  # three more are due while the first one runs
        await stream.push(frame)
        await asyncio.sleep(0)
    assert engine._host.stats().queue_depth == 0

    engine.gate.set()
    await settle_until(lambda: len(received) == 5)
    assert [len(batch) for batch in engine.decoded_batches] == [15 * 320, 60 * 320]
    # Still an event for each 300 ms: the latest text, until a decode has news.
    assert [event.text for event in received] == ["", "", "", "decode 1", "decode 2"]
    times = [event.t_mono_ns for event in received]
    assert times[:3] == [frames[index].t_mono_ns for index in (29, 44, 59)]
    assert times == sorted(times)

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


async def test_a_final_goes_before_another_callers_waiting_partial() -> None:
    engine = StubParakeetASR(lead_pad_ms=0, tail_pad_ms=0)
    engine.gate.clear()
    first, speaking, finishing = (engine.open(name) for name in ("s1", "s2", "s3"))
    for frame in silence_frames(15):
        await first.push(frame)
    await settle_until(lambda: len(engine.decoded_batches) == 1)
    for frame in silence_frames(15):
        await speaking.push(frame)
    await settle_until(lambda: engine._host.stats().queue_depth == 1)
    for frame in silence_frames(3):
        await finishing.push(frame)
    final = asyncio.create_task(finishing.finalize())
    await settle_until(lambda: engine._host.stats().queue_depth == 2)

    engine.gate.set()
    await final
    await settle_until(lambda: len(engine.decoded_batches) == 3)
    assert [len(batch) // 320 for batch in engine.decoded_batches] == [15, 3, 15]

    for stream in (first, speaking, finishing):
        await stream.aclose()


async def test_finalize_stops_the_partial_that_is_running() -> None:
    engine = StubParakeetASR()
    engine.gate.clear()
    stream = engine.open("s1")
    task, received = await start_consumer(stream)
    for frame in silence_frames(15):
        await stream.push(frame)
    await settle_until(lambda: len(engine.decoded_batches) == 1)

    finalizing = asyncio.create_task(stream.finalize())
    await settle_until(lambda: engine.stopped == 1)
    engine.gate.set()
    final = await finalizing

    assert final.text == "decode 2"
    await settle_until(lambda: len(received) == 1)
    assert received == [final], "the partial that was stopped must not be reported"

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


async def test_audio_pushed_during_the_final_belongs_to_the_next_turn() -> None:
    engine = StubParakeetASR(lead_pad_ms=0, tail_pad_ms=0)
    stream = engine.open("s1")
    task, received = await start_consumer(stream)
    first_turn, next_turn = silence_frames(5), silence_frames(8, start_ns=1_000_000_000)
    for frame in first_turn:
        await stream.push(frame)

    engine.gate.clear()
    finalizing = asyncio.create_task(stream.finalize())
    await settle_until(lambda: len(engine.decoded_batches) == 1)
    for frame in next_turn:
        await stream.push(frame)
    engine.gate.set()

    first, second = await finalizing, await stream.finalize()
    assert [len(batch) // 320 for batch in engine.decoded_batches] == [5, 8]
    assert (first.turn_id, first.t_mono_ns) == (0, first_turn[-1].t_mono_ns)
    assert (second.turn_id, second.t_mono_ns) == (1, next_turn[-1].t_mono_ns)
    await settle_until(lambda: received == [first, second])

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.parametrize(
    ("heard", "language"),
    [("We open at nine.", "en"), ("C'est pour mardi matin.", "fr"), ("Mm-hmm.", None)],
)
async def test_the_final_carries_the_language_of_its_words(heard: str, language: str) -> None:
    class Hears(StubParakeetASR):
        def _transcribe_blocking(self, *_: object) -> str:
            return heard

    engine = Hears()
    stream = engine.open("s1")
    task, received = await start_consumer(stream)
    for frame in silence_frames(15):
        await stream.push(frame)
    await settle_until(lambda: len(received) == 1)
    assert (await stream.finalize()).language == language
    assert received[0].language is None, "a partial is too short to tell"
    await stream.aclose()
    await task
    await engine.aclose()


async def test_finalize_without_audio_returns_an_empty_final() -> None:
    engine = StubParakeetASR()
    stream = engine.open("s1")
    task, received = await start_consumer(stream)

    final = await stream.finalize()
    await asyncio.sleep(0)

    assert final.kind == "final"
    assert final.text == ""
    assert final.turn_id == 0
    assert received == [final]
    assert engine.decoded_batches == [], "no audio means no model call"

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


class ShortWordASR(StubParakeetASR):
    """Hears a word only with exactly one second of silence behind it."""

    def _transcribe_blocking(
        self, model: object, pcm: np.ndarray, stop: Callable[[], bool] | None = None
    ) -> str:
        self.decoded_batches.append(pcm.copy())
        sounds = np.flatnonzero(np.abs(pcm) > 1000)
        return "At three." if sounds.size and len(pcm) - 1 - sounds[-1] == 16000 else ""


@pytest.mark.parametrize("silence_ms", [100, 1000, 1500])
async def test_a_short_word_is_heard_whatever_silence_follows_it(silence_ms: int) -> None:
    engine = ShortWordASR(tail_pad_ms=0)
    stream = engine.open("s1")
    word = np.full(16 * 400, 5000, dtype=np.int16)
    hiss = np.random.default_rng(0).integers(-20, 20, 16 * silence_ms, dtype=np.int16)
    for frame in frames_from_pcm(np.concatenate([hiss[:1600], word, hiss]), 16000):
        await stream.push(frame)
    final = await stream.finalize()
    assert (final.text, final.turn_id) == ("At three.", 0)
    await stream.aclose()
    await engine.aclose()


@pytest.mark.parametrize("level", [0, 5000])
async def test_an_empty_final_stays_empty_when_there_is_no_word(level: int) -> None:
    engine = ShortWordASR(partial_cadence_ms=60_000)
    stream = engine.open("s1")
    for frame in frames_from_pcm(np.full(16 * 400, level, dtype=np.int16), 16000):
        await stream.push(frame)
    assert (await stream.finalize()).text == ""
    assert len(engine.decoded_batches) == 1, "nothing to try again with"
    await stream.aclose()
    await engine.aclose()


async def test_finalize_decodes_the_turn_with_silence_on_both_sides() -> None:
    engine = StubParakeetASR(lead_pad_ms=200, tail_pad_ms=100)
    stream = engine.open("s1")
    task, _ = await start_consumer(stream)

    pcm = np.arange(1, 641, dtype=np.int16)
    frames = frames_from_pcm(pcm, 16000, start_ns=5_000)
    for frame in frames:
        await stream.push(frame)
    final = await stream.finalize()

    (batch,) = engine.decoded_batches
    assert batch.dtype == np.int16
    assert len(batch) == 200 * 16 + 640 + 100 * 16
    assert not batch[: 200 * 16].any()
    np.testing.assert_array_equal(batch[200 * 16 : 200 * 16 + 640], pcm)
    assert not batch[200 * 16 + 640 :].any()
    assert final.t_mono_ns == frames[-1].t_mono_ns, "padding must not move the final in time"

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


async def test_zero_padding_decodes_exactly_what_was_pushed() -> None:
    engine = StubParakeetASR(lead_pad_ms=0, tail_pad_ms=0)
    stream = engine.open("s1")
    task, _ = await start_consumer(stream)

    pcm = np.arange(1, 641, dtype=np.int16)
    for frame in frames_from_pcm(pcm, 16000):
        await stream.push(frame)
    await stream.finalize()

    np.testing.assert_array_equal(engine.decoded_batches[0], pcm)

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.parametrize("name", ["lead_pad_ms", "tail_pad_ms"])
def test_negative_padding_is_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="pad"):
        StubParakeetASR(**{name: -1})


def numbered_frame(number: int) -> AudioFrame:
    """20 ms in which every sample is ``number``, to see which part was decoded."""
    pcm = np.full(320, number, dtype=np.int16)
    return AudioFrame(pcm=pcm, sample_rate=16000, t_mono_ns=number * 20_000_000)


async def test_a_long_turn_keeps_its_beginning() -> None:
    """The final covers 20 s of speech; partials look at the last 15 s."""
    engine = StubParakeetASR(lead_pad_ms=0, tail_pad_ms=0)
    stream = engine.open("s1")
    task, _ = await start_consumer(stream)

    for number in range(1, 1001):
        await stream.push(numbered_frame(number))
    await settle_until(lambda: len(engine.decoded_batches) == 1)
    await stream.finalize()

    partial, final = engine.decoded_batches
    assert (partial[0], partial[-1], len(partial)) == (251, 1000, 15 * 16000)
    assert (final[0], final[-1], len(final)) == (1, 1000, 20 * 16000)

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


async def test_an_endless_turn_keeps_its_last_45_seconds_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine = StubParakeetASR(lead_pad_ms=0, tail_pad_ms=0)
    stream = engine.open("s1")
    task, _ = await start_consumer(stream)

    with caplog.at_level(logging.INFO, logger="duplex.asr.parakeet"):
        for number in range(1, 2751):  # 55 s
            await stream.push(numbered_frame(number))
        await stream.finalize()

    final = engine.decoded_batches[-1]
    assert (final[0], final[-1], len(final)) == (501, 2750, 45 * 16000)
    assert "longer than 45.0 s" in caplog.text

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


async def test_partials_after_finalize_carry_the_next_turn_id() -> None:
    engine = StubParakeetASR()
    stream = engine.open("s1")
    task, received = await start_consumer(stream)

    for frame in silence_frames(15, start_ns=0):
        await stream.push(frame)
    await settle_until(lambda: len(partials(received)) == 1)
    await stream.finalize()
    for frame in silence_frames(15, start_ns=1_000_000_000):
        await stream.push(frame)
    await settle_until(lambda: len(partials(received)) == 2)

    assert [event.turn_id for event in partials(received)] == [0, 1]

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


async def test_push_rejects_frames_that_are_not_16k() -> None:
    engine = StubParakeetASR()
    stream = engine.open("s1")
    with pytest.raises(ValueError, match="16 kHz"):
        await stream.push(
            AudioFrame(pcm=np.zeros(480, dtype=np.int16), sample_rate=24000, t_mono_ns=0)
        )


async def test_aclose_ends_the_event_iterator_and_is_idempotent() -> None:
    engine = StubParakeetASR()
    stream = engine.open("s1")
    task, _ = await start_consumer(stream)
    for frame in silence_frames(10, start_ns=0):
        await stream.push(frame)
    await stream.aclose()
    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


async def test_open_records_the_session_id() -> None:
    engine = StubParakeetASR()
    engine.open("session-42")
    assert engine.opens == ["session-42"]
