"""ASR contract (frozen semantics: cadence partials, one final per turn, reset).

Parameterized over :data:`IMPLEMENTATIONS`; Parakeet and Whisper join later
behind the ``mlx`` marker.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from duplex.asr.parakeet import ParakeetASR
from duplex.core.clock import Clock, FakeClock
from duplex.core.protocols import ASRStream, StreamingASR
from duplex.core.types import ASREvent, AudioFrame
from duplex.testing.fakes import FakeASR
from duplex.testing.fixtures import drain, silence_frames

TRANSCRIPTS = ["hello world", "second turn"]

IMPLEMENTATIONS: list[tuple[str, Any]] = [
    ("fake", lambda clock: FakeASR(TRANSCRIPTS, clock=clock)),
    ("parakeet", pytest.param(lambda clock: ParakeetASR(), marks=pytest.mark.mlx)),
]


@pytest.fixture(
    params=[factory for _, factory in IMPLEMENTATIONS], ids=[name for name, _ in IMPLEMENTATIONS]
)
def harness(request: pytest.FixtureRequest) -> tuple[FakeClock, StreamingASR]:
    clock = FakeClock()
    factory: Callable[[Clock], StreamingASR] = request.param
    return clock, factory(clock)


async def start_consumer(stream: ASRStream) -> tuple[asyncio.Task[None], list[ASREvent]]:
    received: list[ASREvent] = []

    async def consume() -> None:
        await drain(stream.events(), received)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0)
    return task, received


def test_fake_satisfies_the_asr_protocols() -> None:
    engine: StreamingASR = FakeASR(TRANSCRIPTS)
    stream: ASRStream = engine.open("s1")
    assert stream is not None


async def test_partials_appear_at_the_configured_cadence(
    harness: tuple[FakeClock, StreamingASR],
) -> None:
    _, engine = harness
    if not isinstance(engine, FakeASR):
        pytest.skip("scripted transcripts and an exact 300 ms grid are FakeASR behaviour")
    stream = engine.open("s1")
    task, received = await start_consumer(stream)

    frames = silence_frames(30, start_ns=1_000)  # 600 ms at a 300 ms cadence
    for frame in frames:
        await stream.push(frame)
    await asyncio.sleep(0)

    partials = [event for event in received if event.kind == "partial"]
    assert len(partials) == 2
    assert [event.turn_id for event in partials] == [0, 0]
    assert partials[0].t_mono_ns == frames[14].t_mono_ns  # at 300 ms of audio
    assert partials[1].t_mono_ns == frames[29].t_mono_ns  # at 600 ms
    assert partials[0].text == "hello"
    assert partials[1].text == "hello world"

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


async def test_finalize_returns_exactly_one_final_with_the_last_frame_time(
    harness: tuple[FakeClock, FakeASR],
) -> None:
    _, engine = harness
    stream = engine.open("s1")
    task, received = await start_consumer(stream)

    frames = silence_frames(5, start_ns=2_000)
    for frame in frames:
        await stream.push(frame)
    final = await stream.finalize()
    await asyncio.sleep(0)

    assert final.kind == "final"
    if isinstance(engine, FakeASR):
        assert final.text == "hello world"
    assert final.turn_id == 0
    assert final.t_mono_ns == frames[-1].t_mono_ns
    assert [event for event in received if event.kind == "final"] == [final]

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


async def test_finalize_resets_the_stream_for_the_next_turn(
    harness: tuple[FakeClock, FakeASR],
) -> None:
    _, engine = harness
    stream = engine.open("s1")
    task, received = await start_consumer(stream)

    for frame in silence_frames(20, start_ns=0):
        await stream.push(frame)
    first = await stream.finalize()
    assert first.turn_id == 0
    if isinstance(engine, FakeASR):
        assert first.text == "hello world"

    for frame in silence_frames(20, start_ns=1_000_000_000):
        await stream.push(frame)
    second = await stream.finalize()
    await asyncio.sleep(0)

    assert second.turn_id == 1
    if isinstance(engine, FakeASR):
        assert second.text == "second turn"
    partials = [event for event in received if event.kind == "partial"]
    assert partials, "the second turn must produce partials after the reset"
    assert {event.turn_id for event in partials} == {0, 1}
    assert any(event.turn_id == 1 for event in partials)

    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


async def test_finalize_without_audio_returns_an_empty_final(
    harness: tuple[FakeClock, FakeASR],
) -> None:
    _, engine = harness
    stream = engine.open("s1")
    task, received = await start_consumer(stream)
    final = await stream.finalize()
    await asyncio.sleep(0)
    assert final.kind == "final"
    assert final.text == ""
    assert final.turn_id == 0
    assert received == [final]
    await stream.aclose()
    await asyncio.wait_for(task, timeout=1.0)


async def test_aclose_ends_the_event_iterator(harness: tuple[FakeClock, FakeASR]) -> None:
    _, engine = harness
    stream = engine.open("s1")
    task, _ = await start_consumer(stream)
    await stream.aclose()
    await stream.aclose()  # idempotent
    await asyncio.wait_for(task, timeout=1.0)


async def test_open_records_the_session_id(harness: tuple[FakeClock, FakeASR]) -> None:
    _, engine = harness
    engine.open("session-42")
    assert engine.opens == ["session-42"]


async def test_finalize_latency_runs_on_the_injected_clock() -> None:
    clock = FakeClock()
    engine = FakeASR(["hi"], finalize_latency_ms=50, clock=clock)
    stream = engine.open("s1")
    for frame in silence_frames(1, start_ns=0):
        await stream.push(frame)
    task = asyncio.create_task(stream.finalize())
    await clock.settle()
    assert task.done() is False
    clock.advance(50)
    await clock.settle()
    final = await asyncio.wait_for(task, timeout=1.0)
    assert final.text == "hi"


async def test_push_rejects_frames_that_are_not_16k(harness: tuple[FakeClock, FakeASR]) -> None:
    _, engine = harness
    stream = engine.open("s1")
    with pytest.raises(ValueError, match="16 kHz"):
        await stream.push(
            AudioFrame(pcm=np.zeros(480, dtype=np.int16), sample_rate=24000, t_mono_ns=0)
        )
