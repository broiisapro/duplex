"""ASR contract (frozen semantics: cadence partials, one final per turn, reset).

Parameterized over :data:`IMPLEMENTATIONS`: the scripted fake, Parakeet and
Whisper (the two real engines behind the ``mlx`` marker). Exact transcript
text and the fake's 300 ms partial grid live in its ``expects`` row; the
real engines only promise the frozen shape (a partial within their documented
cadence, one final with the last frame's capture time, a clean reset).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import pytest

from duplex.asr.parakeet import ParakeetASR
from duplex.asr.whisper import WhisperASR
from duplex.core.clock import Clock, FakeClock
from duplex.core.protocols import ASRStream, StreamingASR
from duplex.core.types import ASREvent, AudioFrame, Priority
from duplex.models.registry import registry_from_env
from duplex.testing.fakes import FakeASR
from duplex.testing.fixtures import silence_frames

TRANSCRIPTS = ["hello world", "second turn"]
FRAME_MS = 20
#: Loading a real model from disk can exceed 10 s on a cold, loaded machine
#: (K51). Loading is warmed up outside every timed wait; this bound only fails a
#: genuinely broken load.
MODEL_READY_TIMEOUT_S = 120.0


@dataclass(frozen=True)
class ASRCase:
    """One ASR engine plus its scripted/cadence expectations."""

    name: str
    make: Callable[[Clock], StreamingASR]
    expects: Mapping[str, Any] = field(default_factory=dict)
    marks: tuple[Any, ...] = ()
    #: Skip the case when this model isn't installed: it is only in the ``full``
    #: profile, and ``duplex models pull --profile local`` is enough for the rest.
    optional_model: str | None = None


IMPLEMENTATIONS: list[ASRCase] = [
    ASRCase(
        "fake",
        lambda clock: FakeASR(TRANSCRIPTS, clock=clock),
        {
            "partial_cadence_ms": 300,
            "exact_partial_text": True,
            "exact_final_text": True,
            "records_opens": True,
        },
    ),
    ASRCase(
        "parakeet",
        lambda clock: ParakeetASR(clock=clock),
        {
            "partial_cadence_ms": 300,
            "exact_partial_text": False,
            "exact_final_text": False,
            "records_opens": True,
        },
        marks=(pytest.mark.mlx,),
    ),
    ASRCase(
        "whisper",
        lambda clock: WhisperASR(clock=clock),
        {
            "partial_cadence_ms": 600,
            "exact_partial_text": False,
            "exact_final_text": False,
            "records_opens": True,
        },
        marks=(pytest.mark.mlx,),
        optional_model="whisper-turbo",
    ),
]


@pytest.fixture(
    params=[pytest.param(case, id=case.name, marks=case.marks) for case in IMPLEMENTATIONS]
)
def case(request: pytest.FixtureRequest) -> ASRCase:
    entry: ASRCase = request.param
    return entry


@pytest.fixture
async def harness(case: ASRCase) -> AsyncIterator[tuple[FakeClock, StreamingASR]]:
    if case.optional_model is not None and not model_installed(case.optional_model):
        pytest.skip(f"{case.optional_model} is not installed: duplex models pull --profile full")
    clock = FakeClock()
    engine = case.make(clock)
    await warm_up_model(engine)
    try:
        yield clock, engine
    finally:
        closer = getattr(engine, "aclose", None)
        if closer is not None:
            await closer()


def model_installed(name: str) -> bool:
    return registry_from_env().model_path(name).is_dir()


async def warm_up_model(engine: StreamingASR) -> None:
    """Load the engine's model before any timed wait (K51).

    The real engines load lazily on their first request inside a ``ModelHost``,
    so a cold load used to happen *inside* the 10 s event waits and failed the
    Whisper cadence test on a loaded machine. Running one no-op request on the
    host here separates "the model loads" (generous bound) from "the engine
    emits within its cadence" (the tests' own limits). The fake has no host and
    returns immediately.
    """
    host = getattr(engine, "_host", None)
    if host is None:
        return
    try:
        await asyncio.wait_for(
            host.submit(lambda _model: None, priority=Priority.ASR),
            timeout=MODEL_READY_TIMEOUT_S,
        )
    except TimeoutError:
        raise AssertionError(
            f"{type(engine).__name__}: model did not load within {MODEL_READY_TIMEOUT_S:.0f} s"
        ) from None
    except Exception as exc:  # the loader's own failure must name the engine
        raise AssertionError(f"{type(engine).__name__}: model did not load: {exc}") from exc


class EventWatcher:
    """Consumes a stream and lets the test await a count, never a sleep."""

    def __init__(self) -> None:
        self.events: list[ASREvent] = []
        self._condition = asyncio.Condition()

    async def consume(self, stream: ASRStream) -> None:
        async for event in stream.events():
            async with self._condition:
                self.events.append(event)
                self._condition.notify_all()

    async def wait_for(self, count: int, *, limit_s: float = 10.0) -> None:
        async with self._condition:
            try:
                await asyncio.wait_for(
                    self._condition.wait_for(lambda: len(self.events) >= count), timeout=limit_s
                )
            except TimeoutError:
                raise AssertionError(
                    f"waited {limit_s:.0f} s for {count} ASR events, got {len(self.events)}"
                ) from None

    async def wait_for_partial(self, turn_id: int, *, limit_s: float = 10.0) -> None:
        """Block until one partial of ``turn_id`` arrives (never a final)."""
        async with self._condition:
            try:
                await asyncio.wait_for(
                    self._condition.wait_for(
                        lambda: any(
                            event.kind == "partial" and event.turn_id == turn_id
                            for event in self.events
                        )
                    ),
                    timeout=limit_s,
                )
            except TimeoutError:
                raise AssertionError(
                    f"waited {limit_s:.0f} s for a partial of turn {turn_id}, "
                    f"got {len(self.events)} events"
                ) from None

    def of_kind(self, kind: str) -> list[ASREvent]:
        return [event for event in self.events if event.kind == kind]


async def start_watcher(stream: ASRStream) -> tuple[asyncio.Task[None], EventWatcher]:
    watcher = EventWatcher()
    task = asyncio.create_task(watcher.consume(stream))
    return task, watcher


async def push_frames(stream: ASRStream, frames: list[AudioFrame]) -> None:
    for frame in frames:
        await stream.push(frame)


async def close_stream(stream: ASRStream, task: asyncio.Task[None]) -> None:
    await stream.aclose()
    await asyncio.wait_for(task, timeout=5.0)


def test_fake_satisfies_the_asr_protocols() -> None:
    engine: StreamingASR = FakeASR(TRANSCRIPTS)
    stream: ASRStream = engine.open("s1")
    assert stream is not None


async def test_partials_appear_at_the_configured_cadence(
    case: ASRCase, harness: tuple[FakeClock, StreamingASR]
) -> None:
    _, engine = harness
    stream = engine.open("s1")
    task, watcher = await start_watcher(stream)

    cadence_ms = case.expects["partial_cadence_ms"]
    windows = 2 if case.expects.get("exact_partial_text") else 1
    frames = silence_frames(windows * cadence_ms // FRAME_MS, start_ns=1_000)
    await push_frames(stream, frames)
    await watcher.wait_for(windows)

    partials = watcher.of_kind("partial")
    assert len(partials) == windows
    assert all(event.turn_id == 0 for event in partials)
    assert all(0 <= event.t_mono_ns <= frames[-1].t_mono_ns for event in partials)
    if case.expects.get("exact_partial_text"):
        assert [event.t_mono_ns for event in partials] == [
            frames[cadence_ms // FRAME_MS - 1].t_mono_ns,
            frames[2 * cadence_ms // FRAME_MS - 1].t_mono_ns,
        ]
        assert [event.text for event in partials] == ["hello", "hello world"]

    await close_stream(stream, task)


async def test_finalize_returns_exactly_one_final_with_the_last_frame_time(
    case: ASRCase, harness: tuple[FakeClock, StreamingASR]
) -> None:
    _, engine = harness
    stream = engine.open("s1")
    task, watcher = await start_watcher(stream)

    frames = silence_frames(5, start_ns=2_000)
    await push_frames(stream, frames)
    final = await stream.finalize()
    await asyncio.sleep(0)

    assert final.kind == "final"
    if case.expects.get("exact_final_text"):
        assert final.text == "hello world"
    assert final.turn_id == 0
    assert final.t_mono_ns == frames[-1].t_mono_ns
    assert watcher.of_kind("final") == [final]

    await close_stream(stream, task)


async def test_finalize_resets_the_stream_for_the_next_turn(
    case: ASRCase, harness: tuple[FakeClock, StreamingASR]
) -> None:
    _, engine = harness
    stream = engine.open("s1")
    task, watcher = await start_watcher(stream)

    window_ms = max(2 * case.expects["partial_cadence_ms"], 600)
    first_frames = silence_frames(window_ms // FRAME_MS, start_ns=0)
    await push_frames(stream, first_frames)
    await watcher.wait_for_partial(0)
    first = await stream.finalize()
    assert first.turn_id == 0
    if case.expects.get("exact_final_text"):
        assert first.text == "hello world"

    second_frames = silence_frames(window_ms // FRAME_MS, start_ns=1_000_000_000)
    await push_frames(stream, second_frames)
    await watcher.wait_for_partial(1)
    second = await stream.finalize()
    await asyncio.sleep(0)

    assert second.turn_id == 1
    if case.expects.get("exact_final_text"):
        assert second.text == "second turn"
    partials = watcher.of_kind("partial")
    assert {event.turn_id for event in partials} == {0, 1}
    assert any(event.turn_id == 1 for event in partials)

    await close_stream(stream, task)


async def test_finalize_without_audio_returns_an_empty_final(
    harness: tuple[FakeClock, StreamingASR],
) -> None:
    _, engine = harness
    stream = engine.open("s1")
    task, watcher = await start_watcher(stream)
    final = await stream.finalize()
    await asyncio.sleep(0)
    assert final.kind == "final"
    assert final.text == ""
    assert final.turn_id == 0
    assert watcher.events == [final]
    await close_stream(stream, task)


async def test_aclose_ends_the_event_iterator(
    harness: tuple[FakeClock, StreamingASR],
) -> None:
    _, engine = harness
    stream = engine.open("s1")
    task, _ = await start_watcher(stream)
    await stream.aclose()
    await stream.aclose()  # idempotent
    await asyncio.wait_for(task, timeout=5.0)


async def test_open_records_the_session_id(
    case: ASRCase, harness: tuple[FakeClock, StreamingASR]
) -> None:
    _, engine = harness
    engine.open("session-42")
    if case.expects.get("records_opens"):
        assert cast("Any", engine).opens == ["session-42"]


async def test_push_rejects_frames_that_are_not_16k(
    harness: tuple[FakeClock, StreamingASR],
) -> None:
    _, engine = harness
    stream = engine.open("s1")
    with pytest.raises(ValueError, match="16 kHz"):
        await stream.push(
            AudioFrame(pcm=np.zeros(480, dtype=np.int16), sample_rate=24000, t_mono_ns=0)
        )


# -- per-implementation expectations (direct fake tests) ---------------------


async def test_fake_finalize_latency_runs_on_the_injected_clock() -> None:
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


async def test_fake_finals_carry_the_scripted_language() -> None:
    engine = FakeASR(["bonjour", "hello", "yes", "oui"], languages=["fr", "en", None])
    stream = engine.open("s1")
    finals = []
    for turn in range(4):
        for frame in silence_frames(1, start_ns=turn):
            await stream.push(frame)
        finals.append(await stream.finalize())
    assert [(final.text, final.language) for final in finals] == [
        ("bonjour", "fr"),
        ("hello", "en"),
        ("yes", None),
        ("oui", None),
    ]
    assert (await stream.finalize()).language is None
    await stream.aclose()
