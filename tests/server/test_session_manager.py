"""The session manager: rooms, tokens, capacity, supervision and teardown."""

from __future__ import annotations

import asyncio
import contextlib
import subprocess
import sys
from collections.abc import Callable
from functools import partial
from typing import Any, cast

import numpy as np
import pytest
from livekit import api

from duplex.agent.config import DEFAULT_VOICE
from duplex.agent.ports import NullTracer
from duplex.core.clock import FakeClock
from duplex.server.session_manager import CapacityError, SessionManager
from duplex.server.tokens import LiveKitCredentials
from duplex.testing.fakes import FakeTransport


async def test_create_returns_the_caller_join_details(
    make_manager: Callable[..., SessionManager], recorder: Any, credentials: LiveKitCredentials
) -> None:
    manager = make_manager()
    info = await manager.create()
    try:
        assert info.session_id
        assert info.room == f"duplex-{info.session_id}"
        assert info.agent_identity == f"agent-{info.session_id}"
        assert info.livekit_url == credentials.url

        assignment = recorder.assignments[-1]
        assert assignment.room == info.room
        assert assignment.identity == info.agent_identity
        assert assignment.url == credentials.url

        verifier = api.TokenVerifier(credentials.api_key, credentials.api_secret)
        caller = verifier.verify(info.token)
        assert caller.identity == f"caller-{info.session_id}"
        assert caller.video is not None
        assert caller.video.room == info.room
        assert caller.video.room_join is True
        assert caller.video.can_publish is True
        assert caller.video.can_subscribe is True
        assert caller.video.can_publish_data is True

        agent = verifier.verify(assignment.token)
        assert agent.identity == info.agent_identity
        assert agent.video is not None
        assert agent.video.room == info.room
        assert manager.stats().active == 1
        assert manager.stats().total_created == 1
    finally:
        await manager.aclose()


async def test_the_session_factory_receives_the_documented_arguments(
    make_manager: Callable[..., SessionManager], recorder: Any, engines: Any
) -> None:
    manager = make_manager()
    info = await manager.create(voice="am_adam")
    try:
        call = recorder.session_calls[-1]
        assert call["engines"] is engines
        assert isinstance(call["transport"], FakeTransport)
        assert call["session_id"] == info.session_id
        assert call["clock"] is manager._clock
        assert isinstance(call["tracer"], NullTracer)
        config = call["config"]
        assert config.session_id == info.session_id
        assert config.voice == "am_adam"
        assert config.today_iso == "2026-10-20"
        # The agent factory's config/agent.toml tuning is kept; only the
        # per-session fields are overridden.
        assert config.bargein_decide_ms == 500
        assert config.chunk_queue_max == 3
        assert call["on_recording_changed"] is None  # recording is off in this fixture
    finally:
        await manager.aclose()


async def test_default_voice_is_the_prd_voice(
    make_manager: Callable[..., SessionManager], recorder: Any
) -> None:
    manager = make_manager()
    try:
        await manager.create()
        assert recorder.session_calls[-1]["config"].voice == DEFAULT_VOICE
    finally:
        await manager.aclose()


async def test_capacity_raises_at_the_ninth_session(
    make_manager: Callable[..., SessionManager],
) -> None:
    manager = make_manager(max_sessions=8)
    try:
        for _ in range(8):
            await manager.create()
        with pytest.raises(CapacityError, match="8"):
            await manager.create()
        assert manager.stats().active == 8
        assert manager.stats().total_created == 8
    finally:
        await manager.aclose()


async def test_close_session_ends_one_session_and_frees_a_slot(
    make_manager: Callable[..., SessionManager], recorder: Any
) -> None:
    manager = make_manager(max_sessions=1)
    try:
        first = await manager.create()
        with pytest.raises(CapacityError):
            await manager.create()
        assert await manager.close_session(first.session_id, "caller_hangup") is True
        assert recorder.sessions[0].close_reason == "caller_hangup"
        assert manager.stats().active == 0
        assert manager.stats().total_completed == 1
        await manager.create()  # the slot is reusable
        assert manager.stats().active == 1
        assert await manager.close_session("missing") is False
    finally:
        await manager.aclose()


async def test_a_failed_connect_releases_the_slot_and_closes_the_transport(
    settings: Any, engines: Any, clock: FakeClock, recorder: Any, credentials: LiveKitCredentials
) -> None:
    class FailingTransport(FakeTransport):
        def __init__(self) -> None:
            super().__init__(clock)
            self.close_calls = 0

        async def start(self) -> None:
            raise RuntimeError("cannot connect")

        async def close(self) -> None:
            self.close_calls += 1
            await super().close()

    failing: list[FailingTransport] = []

    def factory(assignment: Any) -> FailingTransport:
        transport = FailingTransport()
        failing.append(transport)
        return transport

    manager = SessionManager(
        engines,
        settings,
        clock=clock,
        transport_factory=factory,
        session_factory=recorder.make_session(),
        credentials=credentials,
    )
    with pytest.raises(RuntimeError, match="cannot connect"):
        await manager.create()
    assert manager.stats().active == 0
    assert manager.stats().total_created == 0
    assert failing[0].close_calls == 1
    await manager.aclose()


async def test_a_failing_session_is_counted_and_removed(
    settings: Any, engines: Any, clock: FakeClock, recorder: Any, credentials: LiveKitCredentials
) -> None:
    class FailingSession:
        def __init__(self, *, session_id: str, **kwargs: Any) -> None:
            self.session_id = session_id

        async def run(self) -> None:
            raise RuntimeError("engine exploded")

        async def close(self, reason: str = "closed") -> None:
            return None

    manager = SessionManager(
        engines,
        settings,
        clock=clock,
        transport_factory=recorder.make_transport(clock),
        session_factory=recorder.make_session(FailingSession),
        credentials=credentials,
    )
    try:
        info = await manager.create()
        for _ in range(50):
            if not manager.session_ids():
                break
            await asyncio.sleep(0)
        assert info.session_id not in manager.session_ids()
        assert manager.stats().total_failed == 1
        assert manager.stats().active == 0
    finally:
        await manager.aclose()


async def test_shutdown_closes_every_active_session(
    make_manager: Callable[..., SessionManager], recorder: Any, engines: Any
) -> None:
    manager = make_manager()
    for _ in range(3):
        await manager.create()
    await manager.shutdown()
    assert manager.stats().active == 0
    assert manager.stats().total_completed == 3
    assert [session.close_reason for session in recorder.sessions] == ["shutdown"] * 3
    with pytest.raises(RuntimeError, match="shut down"):
        await manager.create()
    await manager.shutdown()  # idempotent

    await manager.aclose()
    assert engines.closed == 1


async def test_shutdown_leaves_no_tasks_behind(make_manager: Callable[..., SessionManager]) -> None:
    manager = make_manager()
    baseline = asyncio.all_tasks()
    for _ in range(5):
        await manager.create()
    await manager.shutdown()
    current = asyncio.current_task()
    leftovers = {task for task in asyncio.all_tasks() - baseline if task is not current}
    assert not leftovers, f"leaked tasks: {leftovers}"


async def test_a_session_that_never_closes_is_cancelled(
    settings: Any, engines: Any, clock: FakeClock, credentials: LiveKitCredentials
) -> None:
    """A stuck session cannot hold shutdown forever (the 2 s teardown budget)."""

    class HangingSession:
        def __init__(self, *, session_id: str, **kwargs: Any) -> None:
            self.session_id = session_id

        async def run(self) -> None:
            await asyncio.Event().wait()

        async def close(self, reason: str = "closed") -> None:
            return None

    def session_factory(engines_arg: Any, transport: Any, **kwargs: Any) -> Any:
        return HangingSession(**kwargs)

    manager = SessionManager(
        engines,
        settings,
        clock=clock,
        transport_factory=lambda assignment: FakeTransport(clock),
        session_factory=session_factory,
        credentials=credentials,
    )
    await manager.create()
    await manager.shutdown()
    assert manager.stats().active == 0


class _CallerLeft(FakeTransport):
    """A transport that can say that its caller has left."""

    def __init__(self, clock: FakeClock) -> None:
        super().__init__(clock)
        self.caller_left = asyncio.Event()
        self.closes = 0

    async def close(self) -> None:
        self.closes += 1
        await super().close()


class _WaitsForAModel:
    """Never looks at its caller or at ``close``: a model it waits for hangs."""

    def __init__(self, **_kwargs: Any) -> None:
        pass

    async def close(self, reason: str = "closed") -> None:
        pass

    async def run(self) -> None:
        await asyncio.Event().wait()


class _IgnoresCancel(_WaitsForAModel):
    """Not even a cancel gets through until ``released`` is set."""

    def __init__(self, *, released: asyncio.Event, **_kwargs: Any) -> None:
        self.released = released

    async def run(self) -> None:
        while not self.released.is_set():
            with contextlib.suppress(asyncio.CancelledError):
                await self.released.wait()


@pytest.fixture
def short_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("duplex.server.session_manager.TEARDOWN_BUDGET_S", 0.02)
    monkeypatch.setattr("duplex.server.session_manager.CALLER_LEFT_GRACE_S", 0.05)


async def _eventually(check: Callable[[], object]) -> None:
    for _ in range(400):
        if check():
            return
        await asyncio.sleep(0.005)
    pytest.fail("did not happen within 2 s")


async def _until_free(manager: SessionManager) -> None:
    await _eventually(lambda: not manager.stats().active)


async def test_a_stuck_session_gives_its_slot_back_after_the_caller_left(
    make_manager: Callable[..., SessionManager],
    recorder: Any,
    clock: FakeClock,
    short_waits: None,
) -> None:
    transport = _CallerLeft(clock)
    manager = make_manager(
        max_sessions=1,
        transport_factory=lambda _room: transport,
        session_factory=recorder.make_session(_WaitsForAModel),
    )
    await manager.create()
    await asyncio.sleep(0.1)
    assert manager.stats().active == 1  # the caller is still there: nothing is cut off

    transport.caller_left.set()
    await _until_free(manager)
    assert transport.closes
    await manager.create()  # the server takes calls again
    await manager.aclose()


async def test_a_session_that_ignores_being_cancelled_gives_its_slot_back(
    make_manager: Callable[..., SessionManager],
    recorder: Any,
    clock: FakeClock,
    short_waits: None,
) -> None:
    released = asyncio.Event()
    transport = _CallerLeft(clock)
    manager = make_manager(
        transport_factory=lambda _room: transport,
        session_factory=recorder.make_session(partial(_IgnoresCancel, released=released)),
    )
    info = await manager.create()
    transport.caller_left.set()
    await _until_free(manager)
    assert transport.closes

    released.set()  # it ends after all: counted once, stats kept
    await _eventually(lambda: manager.stats().total_completed)
    assert manager.stats().total_completed == 1
    assert manager.session_runtime_stats(info.session_id) is not None
    await manager.aclose()


async def test_a_session_that_ends_by_itself_is_left_alone(
    make_manager: Callable[..., SessionManager], recorder: Any, clock: FakeClock
) -> None:
    transport = _CallerLeft(clock)
    manager = make_manager(transport_factory=lambda _room: transport)
    before = asyncio.all_tasks()
    await manager.create()
    transport.caller_left.set()
    await asyncio.sleep(0)
    await recorder.sessions[0].close("transport_closed")
    await _until_free(manager)
    await asyncio.sleep(0)
    assert asyncio.all_tasks() == before  # the watcher is gone too
    assert recorder.sessions[0].close_reason == "transport_closed"


def test_credentials_reject_bad_inputs(credentials: LiveKitCredentials) -> None:
    with pytest.raises(ValueError, match="room"):
        credentials.token(room="", identity="a")
    with pytest.raises(ValueError, match="identity"):
        credentials.token(room="r", identity="")
    with pytest.raises(ValueError, match="ttl"):
        credentials.token(room="r", identity="a", ttl_s=0)


async def test_the_tracer_is_closed_with_the_session_end_reason(
    make_manager: Callable[..., SessionManager],
) -> None:
    class RecordingTracer:
        def __init__(self) -> None:
            self.closed: list[str | None] = []

        def mark(self, name: str, turn_id: int, t_ns: int | None = None) -> None:
            return None

        def end_turn(self, turn_id: int, *, interrupted: bool, agent_text_played: str = "") -> None:
            return None

        def close(self, *, session_end_reason: str | None = None) -> None:
            self.closed.append(session_end_reason)

    tracer = RecordingTracer()
    manager = make_manager(tracer_factory=lambda _session_id: tracer)
    info = await manager.create()
    await manager.close_session(info.session_id, "caller_hangup")
    assert tracer.closed == ["caller_hangup"]
    await manager.aclose()


async def test_a_consented_session_writes_the_three_files(
    tmp_path: Any,
    settings: Any,
    engines: Any,
    clock: FakeClock,
    recorder: Any,
    credentials: LiveKitCredentials,
) -> None:
    """The manager wraps the transport, wires consent and mixes on teardown."""
    import soundfile as sf

    from duplex.core.types import AudioFrame
    from duplex.testing.fixtures import silence_frames

    manager = SessionManager(
        engines,
        settings,
        clock=clock,
        transport_factory=recorder.make_transport(clock),
        session_factory=recorder.make_session(),
        credentials=credentials,
        recording_root=tmp_path,
    )
    info = await manager.create()
    try:
        hook = recorder.session_calls[-1]["on_recording_changed"]
        assert callable(hook)
        assert not (tmp_path / info.session_id).exists(), "nothing may be written before consent"
        hook(True)

        record = manager._sessions[info.session_id]
        inner = recorder.transports[-1]
        inner.inject_audio(silence_frames(1, sample_rate=16000)[0])
        stream = record.transport.incoming_audio()
        received = await anext(stream)
        await cast(Any, stream).aclose()
        assert received.sample_rate == 16000
        await record.transport.play(
            AudioFrame(
                pcm=np.zeros(480, dtype=np.int16), sample_rate=24000, t_mono_ns=clock.now_ns()
            )
        )

        await manager.close_session(info.session_id, "test")
        directory = tmp_path / info.session_id
        caller, caller_rate = sf.read(directory / "caller.wav", dtype="int16")
        agent, agent_rate = sf.read(directory / "agent.wav", dtype="int16")
        mix, mix_rate = sf.read(directory / "mix.wav", dtype="int16")
        assert caller_rate == 16000
        assert len(caller) == 320
        assert agent_rate == 24000
        assert len(agent) == 480
        assert mix_rate == 24000
        assert len(mix) == 480
    finally:
        await manager.aclose()


def test_the_livekit_library_is_loaded_before_the_first_call() -> None:
    """Loading it takes 0.1 s or more, and blocks the sound of every other call."""
    script = (
        "from livekit.rtc._ffi_client import FfiClient\n"
        "from duplex.core.config import Settings\n"
        "from duplex.server.session_manager import SessionManager\n"
        "assert FfiClient._instance is None\n"
        "SessionManager(None, Settings())\n"
        "assert FfiClient._instance is not None, 'the first call has to load it'\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
