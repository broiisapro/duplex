"""ParakeetASR buffering, cadence and reset logic with a stub model (no MLX).

The stub engine replaces the three host-thread model calls, so these tests run
on any platform and never touch the GPU lock.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable

import numpy as np
import pytest

from duplex.asr.parakeet import ParakeetASR
from duplex.core.types import ASREvent, AudioFrame
from duplex.models.host import ModelHost
from duplex.testing.fixtures import drain, frames_from_pcm, silence_frames


class StubParakeetASR(ParakeetASR):
    """ParakeetASR with the MLX calls stubbed out and recorded."""

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("host", ModelHost("stub-parakeet", lambda: object()))
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.decoded_chunks: list[int] = []
        self.decoded_batches: list[np.ndarray] = []
        self.decoders_created = 0
        self.decoder_delay_s = 0.0

    def _new_decoder_blocking(self, model: object) -> object:
        time.sleep(self.decoder_delay_s)
        self.decoders_created += 1
        return object()

    def _decode_blocking(self, decoder: object, model: object, chunk: np.ndarray) -> str:
        self.decoded_chunks.append(len(chunk))
        return f"chunk {len(self.decoded_chunks)}"

    def _transcribe_blocking(self, model: object, pcm: np.ndarray) -> str:
        self.decoded_batches.append(pcm.copy())
        return "stub final"


async def start_consumer(stream: object) -> tuple[asyncio.Task[None], list[ASREvent]]:
    received: list[ASREvent] = []

    async def consume() -> None:
        await drain(stream.events(), received)  # type: ignore[attr-defined]

    task = asyncio.create_task(consume())
    await asyncio.sleep(0)
    return task, received


async def test_partials_follow_the_300ms_cadence() -> None:
    engine = StubParakeetASR()
    stream = engine.open("s1")
    task, received = await start_consumer(stream)

    frames = silence_frames(30, start_ns=1_000)
    for frame in frames:
        await stream.push(frame)
    await asyncio.sleep(0)

    partials = [event for event in received if event.kind == "partial"]
    assert len(partials) == 2
    assert [event.turn_id for event in partials] == [0, 0]
    assert partials[0].t_mono_ns == frames[14].t_mono_ns
    assert partials[1].t_mono_ns == frames[29].t_mono_ns

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


async def settle_until(predicate: Callable[[], bool], *, timeout_s: float = 10.0) -> None:
    """Wait until ``predicate()`` is true.

    The decoder runs on a real thread, so a number of event loop turns says
    nothing about whether it has finished.
    """
    deadline = time.monotonic() + timeout_s
    while not predicate():
        assert time.monotonic() < deadline, f"not true after {timeout_s} s"
        await asyncio.sleep(0.001)


@pytest.mark.parametrize("decoder_delay_s", [0.0, 0.05], ids=["fast", "slow-model-thread"])
async def test_finalize_returns_one_final_and_resets_for_the_next_turn(
    decoder_delay_s: float,
) -> None:
    engine = StubParakeetASR()
    engine.decoder_delay_s = decoder_delay_s
    stream = engine.open("s1")
    task, received = await start_consumer(stream)

    frames = silence_frames(20, start_ns=0)
    for frame in frames:
        await stream.push(frame)
    await settle_until(lambda: stream._decoder_turn == 0)
    decoder_turn_zero = stream._decoder
    assert decoder_turn_zero is not None

    first = await stream.finalize()
    assert first.kind == "final"
    assert first.text == "stub final"
    assert first.turn_id == 0
    assert first.t_mono_ns == frames[-1].t_mono_ns
    assert stream._decoder is None, "finalize resets the streaming decoder"

    later = silence_frames(20, start_ns=1_000_000_000)
    for frame in later:
        await stream.push(frame)
    await settle_until(lambda: stream._decoder_turn == 1)
    assert stream._decoder is not decoder_turn_zero, "the next turn decodes on a fresh stream"

    second = await stream.finalize()
    assert second.kind == "final"
    assert second.turn_id == 1
    assert second.t_mono_ns == later[-1].t_mono_ns
    await settle_until(lambda: len([event for event in received if event.kind == "final"]) == 2)
    finals = [event for event in received if event.kind == "final"]
    assert finals == [first, second]

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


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


async def test_long_turns_keep_the_last_15_seconds_and_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine = StubParakeetASR(lead_pad_ms=0, tail_pad_ms=0)
    stream = engine.open("s1")
    task, _ = await start_consumer(stream)

    with caplog.at_level(logging.INFO, logger="duplex.asr.parakeet"):
        for _ in range(1000):  # 20 s of 20 ms frames
            await stream.push(silence_frames(1, start_ns=0)[0])
        await stream.finalize()

    assert len(engine.decoded_batches) == 1
    kept = engine.decoded_batches[0]
    assert len(kept) <= 15 * 16000
    assert len(kept) > 15 * 16000 - 320
    assert "longer than 15.0 s" in caplog.text

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


async def test_partials_after_finalize_carry_the_next_turn_id() -> None:
    engine = StubParakeetASR()
    stream = engine.open("s1")
    task, received = await start_consumer(stream)

    for frame in silence_frames(15, start_ns=0):
        await stream.push(frame)
    await stream.finalize()
    for frame in silence_frames(15, start_ns=1_000_000_000):
        await stream.push(frame)
    await asyncio.sleep(0)

    partials = [event for event in received if event.kind == "partial"]
    assert {event.turn_id for event in partials} == {0, 1}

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


async def test_chunk_queue_is_bounded_and_drops_the_oldest() -> None:
    engine = StubParakeetASR()
    stream = engine.open("s1")
    for index in range(6):
        stream._enqueue_chunk(np.full(1600, index, dtype=np.int16))
    assert stream.dropped_chunks == 2
    queued = [stream._chunks.get_nowait() for _ in range(4)]
    assert all(chunk is not None for chunk in queued)
    assert [int(chunk[0] * 32768) for chunk in queued if chunk is not None] == [2, 3, 4, 5]


async def test_audio_that_piled_up_is_decoded_in_one_step() -> None:
    engine = StubParakeetASR()
    stream = engine.open("s1")
    for index in range(1, 4):
        stream._enqueue_chunk(np.full(1600, index, dtype=np.int16))

    first = stream._chunks.get_nowait()
    assert first is not None
    merged = stream._take_waiting(first)

    assert [int(merged[at] * 32768) for at in (0, 1600, 3200)] == [1, 2, 3]
    assert len(merged) == 4800
    assert stream._chunks.empty()
    await stream.aclose()


async def test_open_records_the_session_id() -> None:
    engine = StubParakeetASR()
    engine.open("session-42")
    assert engine.opens == ["session-42"]
