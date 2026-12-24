"""Moshi as the agent of a call: the worker process, the session and the server around it."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from duplex.audio import frames_from_pcm, pcm_from_frames, rms_dbfs
from duplex.core.clock import MonotonicClock
from duplex.core.config import load_settings
from duplex.core.events import AgentTextEvent, SessionEndEvent, SessionReadyEvent
from duplex.core.types import AudioFrame
from duplex.models.registry import registry_from_env
from duplex.s2s.adapter import S2SAgentAdapter
from duplex.s2s.moshi import BLOCK_SAMPLES, MoshiEngines, MoshiWorker, moshi_command
from duplex.s2s.moshi import session_manager as moshi_manager
from duplex.server.session_manager import CapacityError
from duplex.transport.loopback import LoopbackCallerEnd, LoopbackTransport, loopback_pair

STAND_IN = [sys.executable, str(Path(__file__).with_name("stand_in_worker.py"))]
FIXTURES = Path(__file__).parents[2] / "fixtures" / "audio"


@pytest.fixture
async def worker() -> AsyncIterator[MoshiWorker]:
    model = MoshiWorker(STAND_IN)
    yield model
    await model.aclose()


def _block(value: int) -> np.ndarray:
    return np.full(BLOCK_SAMPLES, value, dtype=np.int16)


async def test_the_worker_answers_every_block(worker: MoshiWorker) -> None:
    await worker.reset()
    assert [(await worker.step(_block(n))).text for n in range(1, 4)] == [" hel", "lo", " there"]
    said = await worker.step(_block(4))
    assert said.text == "."
    assert np.array_equal(said.pcm, _block(3))


async def test_a_new_call_starts_from_nothing(worker: MoshiWorker) -> None:
    await worker.reset()
    await worker.step(_block(1))
    await worker.reset()
    said = await worker.step(_block(2))
    assert said.text == " hel"
    assert said.pcm.size == 0


async def test_a_step_cut_short_does_not_shift_the_answers(worker: MoshiWorker) -> None:
    await worker.reset()
    step = asyncio.create_task(worker.step(_block(1)))
    await asyncio.sleep(0)
    step.cancel()
    with pytest.raises(asyncio.CancelledError):
        await step
    await worker.reset()
    assert (await worker.step(_block(2))).text == " hel"


async def test_a_worker_that_died_says_so_and_the_next_call_gets_a_new_one() -> None:
    worker = MoshiWorker([*STAND_IN, "--dies"])
    await worker.reset()
    with pytest.raises(RuntimeError, match="exit code 3"):
        await worker.step(_block(1))
    await worker.reset()
    await worker.aclose()


async def _call(
    model: MoshiWorker,
    pcm: np.ndarray,
    done: Callable[[S2SAgentAdapter, list[AudioFrame]], bool],
) -> tuple[S2SAgentAdapter, LoopbackTransport, list[AudioFrame]]:
    """One call: the caller says ``pcm`` in real time and hangs up once ``done``."""
    clock = MonotonicClock()
    transport, caller = loopback_pair(clock)
    await transport.start()
    session = S2SAgentAdapter(model, transport, session_id="s1", clock=clock)
    running = asyncio.create_task(session.run())
    heard: list[AudioFrame] = []
    listening = asyncio.create_task(_listen(caller, heard))
    assert not transport.sent_events  # nobody would get them yet
    start = clock.now_ns()
    for frame in frames_from_pcm(pcm, 16_000, 0):
        await asyncio.sleep(max(0.0, (start + frame.t_mono_ns - clock.now_ns()) / 1e9))
        await caller.send_audio(frame)
    await _until(lambda: done(session, heard))
    await session.close("caller_left")
    await asyncio.wait_for(asyncio.gather(running, listening), 10)
    return session, transport, heard


async def _until(check: Callable[[], bool]) -> None:
    """Wait for ``check`` itself, however slow the machine is, but not for ever."""
    for _ in range(3_000):
        if check():
            return
        await asyncio.sleep(0.01)
    pytest.fail("did not happen within 30 s")


async def _listen(caller: LoopbackCallerEnd, heard: list[AudioFrame]) -> None:
    async for frame in caller.received_audio():
        heard.append(frame)  # noqa: PERF401 (kept when cancelled)


async def test_a_call_hears_the_model_and_gets_its_words(worker: MoshiWorker) -> None:
    speech, _ = sf.read(FIXTURES / "hours.wav", dtype="int16", start=14_000, stop=30_000)
    # One second goes in: 12 whole blocks. It comes back one block late.
    session, transport, heard = await _call(
        worker, np.asarray(speech), lambda _, heard: len(heard) == 11 * 4
    )

    assert {(frame.sample_rate, frame.pcm.size) for frame in heard} == {(24_000, 480)}
    assert rms_dbfs(pcm_from_frames(heard)) == pytest.approx(rms_dbfs(np.asarray(speech)), abs=2)

    events = transport.sent_events
    assert isinstance(events[0], SessionReadyEvent)
    assert not events[0].recording
    words = [event for event in events if isinstance(event, AgentTextEvent)]
    assert [(word.chunk_index, word.text) for word in words] == [(0, "hello"), (1, "there.")]
    assert isinstance(events[-1], SessionEndEvent)
    assert events[-1].reason == "caller_left"
    assert [event.seq for event in events] == list(range(len(events)))
    assert session.steps == 12


async def test_a_call_ends_when_the_caller_is_gone(worker: MoshiWorker) -> None:
    transport, _ = loopback_pair(MonotonicClock())
    await transport.start()
    session = S2SAgentAdapter(worker, transport, session_id="s1", clock=MonotonicClock())
    running = asyncio.create_task(session.run())
    await transport.close()
    await asyncio.wait_for(running, 10)


async def test_a_call_that_nobody_joins_ends(
    worker: MoshiWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("duplex.s2s.adapter.CALLER_JOIN_TIMEOUT_MS", 10)
    transport, _ = loopback_pair(MonotonicClock())
    await transport.start()
    session = S2SAgentAdapter(worker, transport, session_id="s1", clock=MonotonicClock())
    await asyncio.wait_for(session.run(), 10)
    [end] = transport.sent_events
    assert isinstance(end, SessionEndEvent)
    assert end.reason == "caller_never_joined"


async def test_the_server_runs_one_moshi_call_at_a_time(worker: MoshiWorker) -> None:
    transports: list[LoopbackTransport] = []

    def join(_room: object) -> LoopbackTransport:
        transport, _ = loopback_pair(MonotonicClock())
        transports.append(transport)
        return transport

    manager = moshi_manager(MoshiEngines(worker), load_settings(), transport_factory=join)
    first = await manager.create()
    assert first.room == f"duplex-{first.session_id}"
    with pytest.raises(CapacityError):
        await manager.create()
    assert await manager.close_session(first.session_id)
    second = await manager.create()
    await manager.close_session(second.session_id)
    assert manager.stats().total_failed == 0
    assert len(transports) == 2
    await manager.aclose()


@pytest.mark.mlx
async def test_a_short_call_with_the_real_moshi() -> None:
    registry = registry_from_env()
    if not registry.verify("s2s").ok:
        pytest.skip("model missing: run `duplex models pull --profile s2s`")
    worker = MoshiWorker(moshi_command(registry.model_path("moshi")))
    speech, _ = sf.read(FIXTURES / "hours.wav", dtype="int16")
    quiet = np.zeros(16_000 * 5, dtype=np.int16)
    try:
        await worker.reset()
        sound = np.concatenate([speech, quiet])
        session, transport, heard = await _call(
            worker, sound, lambda session, _: session.steps > 90
        )
    finally:
        await worker.aclose()
    assert rms_dbfs(pcm_from_frames(heard)) > -45
    assert session.slow_steps < session.steps / 10
    assert any(isinstance(event, AgentTextEvent) for event in transport.sent_events)
