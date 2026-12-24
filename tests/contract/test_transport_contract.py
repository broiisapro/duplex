"""Transport contract (frozen semantics: backpressure, epoch drops, clear_playback).

Parameterized over :data:`IMPLEMENTATIONS`. Every in-memory transport exposes
the same small observation API -- the fake's test hooks, mirrored by
``LoopbackTransport``: ``inject_audio``/``inject_client_event``,
``sent_events``, ``accepted_frames``/``played_frames``/``pending_frames`` and
``inbound_dropped_frames``. The assertions below use only the frozen
``Transport`` semantics through that API, so appending a transport is one
``IMPLEMENTATIONS`` entry plus one ``expects`` row.

The ``expects`` row declares the in-memory promises a transport keeps:
``frame_identity`` (``played_frames()`` returns the very frame object),
``paced_on_injected_clock`` (playback timing follows the injected clock, so the
suite may advance it) and ``validates_injected_audio``. A real WebRTC transport
would set ``paced_on_injected_clock: False``; the timing test skips for it and
every other assertion still runs. Nothing here type-checks the transport.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import numpy as np
import pytest

from duplex.core.clock import Clock, FakeClock
from duplex.core.events import AgentStateEvent, ClientEvent, ClientHelloEvent, ServerEvent
from duplex.core.protocols import Transport
from duplex.core.types import AudioFrame
from duplex.testing.fakes import INBOUND_QUEUE_FRAMES, FakeTransport
from duplex.testing.fixtures import drain, silence_frames, tone_frames
from duplex.transport.loopback import loopback_pair


class OutboundView(Protocol):
    """An accepted outbound frame and the time it plays (fake and loopback)."""

    @property
    def frame(self) -> AudioFrame: ...
    @property
    def play_at_ns(self) -> int: ...


class TransportProbe(Transport, Protocol):
    """A transport plus the in-memory observation hooks the tests drive."""

    def inject_audio(self, frame: AudioFrame) -> None: ...
    def inject_client_event(self, event: ClientEvent) -> None: ...
    @property
    def sent_events(self) -> Sequence[ServerEvent]: ...
    def accepted_frames(self) -> Sequence[OutboundView]: ...
    def played_frames(self) -> Sequence[OutboundView]: ...
    def pending_frames(self) -> Sequence[OutboundView]: ...
    @property
    def inbound_dropped_frames(self) -> int: ...


def _loopback(clock: Clock) -> Transport:
    """The agent's end of a loopback pair; the caller end is not needed here."""
    transport, _caller = loopback_pair(clock)
    return transport


@dataclass(frozen=True)
class TransportCase:
    """One transport factory plus the in-memory promises it keeps."""

    name: str
    make: Callable[[Clock], Transport]
    expects: Mapping[str, Any] = field(default_factory=dict)
    marks: tuple[Any, ...] = ()


#: Both in-memory transports keep the same promises; a real one overrides the
#: row it cannot keep (see the module docstring).
_IN_MEMORY_PROMISES: Mapping[str, Any] = {
    "frame_identity": True,
    "paced_on_injected_clock": True,
    "validates_injected_audio": True,
}

IMPLEMENTATIONS: list[TransportCase] = [
    TransportCase("fake", FakeTransport, dict(_IN_MEMORY_PROMISES)),
    TransportCase("loopback", _loopback, dict(_IN_MEMORY_PROMISES)),
]


@pytest.fixture(
    params=[pytest.param(case, id=case.name, marks=case.marks) for case in IMPLEMENTATIONS]
)
def case(request: pytest.FixtureRequest) -> TransportCase:
    entry: TransportCase = request.param
    return entry


@pytest.fixture
def harness(case: TransportCase) -> tuple[FakeClock, TransportProbe]:
    clock = FakeClock()
    transport = case.make(clock)
    # The observation hooks are the in-memory test API, not the protocol.
    return clock, cast("TransportProbe", transport)


def outbound_frame(turn_id: int | None = None, *, t_mono_ns: int = 0) -> AudioFrame:
    return AudioFrame(
        pcm=np.zeros(480, dtype=np.int16),
        sample_rate=24000,
        t_mono_ns=t_mono_ns,
        turn_id=turn_id,
    )


def test_fake_satisfies_the_transport_protocol() -> None:
    transport: Transport = FakeTransport(FakeClock())
    assert transport is not None


async def test_incoming_audio_yields_injected_frames_in_order(
    harness: tuple[FakeClock, TransportProbe],
) -> None:
    _, transport = harness
    await transport.start()
    frames = tone_frames(3, sample_rate=16000, start_ns=1_000)
    for frame in frames:
        transport.inject_audio(frame)
    received: list[AudioFrame] = []

    async def consume() -> None:
        await drain(transport.incoming_audio(), received)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0)
    await transport.close()
    await asyncio.wait_for(task, timeout=1.0)
    assert received == frames
    assert all(frame.sample_rate == 16000 for frame in received)
    assert all(len(frame.pcm) == 320 for frame in received)


async def test_play_publishes_frames_with_their_turn_id(
    case: TransportCase, harness: tuple[FakeClock, TransportProbe]
) -> None:
    clock, transport = harness
    await transport.start()
    frame = outbound_frame(turn_id=7)
    await transport.play(frame)
    played = transport.played_frames()
    assert len(played) == 1
    if case.expects.get("frame_identity"):
        assert played[0].frame is frame
    assert played[0].frame.turn_id == 7
    if case.expects.get("paced_on_injected_clock"):
        assert played[0].play_at_ns == clock.now_ns()
    assert transport.playback_stats().played_samples == 480


async def test_play_awaits_while_lookahead_exceeds_200ms(
    case: TransportCase, harness: tuple[FakeClock, TransportProbe]
) -> None:
    if not case.expects.get("paced_on_injected_clock"):
        pytest.skip("this transport is not paced on the injected clock")
    clock, transport = harness
    await transport.start()
    frame = outbound_frame(turn_id=1)

    async def play_many(count: int) -> None:
        for _ in range(count):
            await transport.play(frame)

    task = asyncio.create_task(play_many(11))
    await clock.settle()
    assert task.done() is False, "the 11th frame must wait for the lookahead bound"
    assert len(transport.pending_frames()) == 9
    assert transport.playback_stats().queued_samples == 480 * 9

    clock.advance(20)
    await clock.settle()
    await asyncio.wait_for(task, timeout=1.0)
    stats = transport.playback_stats()
    assert stats.played_samples == 480 * 2
    assert stats.queued_samples == 480 * 9
    assert stats.queued_samples <= 480 * 10  # never more than 200 ms buffered ahead


async def test_play_drops_frames_older_than_the_playback_epoch(
    case: TransportCase, harness: tuple[FakeClock, TransportProbe]
) -> None:
    clock, transport = harness
    await transport.start()
    await transport.play(outbound_frame(turn_id=2))
    await transport.play(outbound_frame(turn_id=1))  # stale: dropped
    await transport.play(outbound_frame(turn_id=2))  # same epoch: accepted
    await transport.play(outbound_frame(turn_id=3))  # newer epoch: accepted
    await transport.play(outbound_frame(turn_id=2))  # now stale again: dropped

    accepted_turns = [outbound.frame.turn_id for outbound in transport.accepted_frames()]
    assert accepted_turns == [2, 2, 3]
    assert transport.playback_stats().dropped_samples == 480 * 2
    if case.expects.get("paced_on_injected_clock"):
        assert clock.now_ns() == 0  # stale frames never wait on backpressure


async def test_play_accepts_frames_without_a_turn_id(
    harness: tuple[FakeClock, TransportProbe],
) -> None:
    _, transport = harness
    await transport.start()
    await transport.play(outbound_frame(turn_id=1))
    await transport.play(outbound_frame(turn_id=None))
    assert [outbound.frame.turn_id for outbound in transport.accepted_frames()] == [1, None]


async def test_clear_playback_drops_queued_audio_synchronously_and_idempotently(
    harness: tuple[FakeClock, TransportProbe],
) -> None:
    _, transport = harness
    await transport.start()
    frame = outbound_frame(turn_id=1)
    for _ in range(10):
        await transport.play(frame)
    assert len(transport.pending_frames()) == 9

    transport.clear_playback()  # synchronous, returns None
    assert transport.pending_frames() == []
    assert len(transport.played_frames()) == 1
    assert transport.playback_stats().dropped_samples == 480 * 9

    transport.clear_playback()  # idempotent: nothing left to drop
    assert transport.playback_stats().dropped_samples == 480 * 9
    assert transport.playback_stats().queued_samples == 0


async def test_resume_after_clear_plays_the_new_turn(
    harness: tuple[FakeClock, TransportProbe],
) -> None:
    _, transport = harness
    await transport.start()
    for _ in range(5):
        await transport.play(outbound_frame(turn_id=1))
    transport.clear_playback()
    await transport.play(outbound_frame(turn_id=1))  # same turn resumes from here
    assert [outbound.frame.turn_id for outbound in transport.played_frames()] == [1, 1]


async def test_events_are_recorded_and_client_events_are_delivered(
    harness: tuple[FakeClock, TransportProbe],
) -> None:
    _, transport = harness
    await transport.start()
    server_event = AgentStateEvent(session_id="s1", seq=0, state="listening")
    await transport.send_event(server_event)
    assert transport.sent_events == [server_event]

    received: list[ClientEvent] = []

    async def consume() -> None:
        await drain(transport.client_events(), received)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0)
    hello = ClientHelloEvent(session_id="s1", seq=1, ua="pytest", aec=True, headphones=None)
    transport.inject_client_event(hello)
    await asyncio.sleep(0)
    await transport.close()
    await asyncio.wait_for(task, timeout=1.0)
    assert received == [hello]


async def test_close_is_idempotent(harness: tuple[FakeClock, TransportProbe]) -> None:
    _, transport = harness
    await transport.start()
    await transport.close()
    await transport.close()


async def test_inbound_queue_is_bounded_at_50_frames(
    harness: tuple[FakeClock, TransportProbe],
) -> None:
    _, transport = harness
    await transport.start()
    frames = silence_frames(INBOUND_QUEUE_FRAMES + 10, sample_rate=16000)
    for frame in frames:
        transport.inject_audio(frame)
    assert transport.inbound_dropped_frames == 10

    received: list[AudioFrame] = []

    async def consume() -> None:
        await drain(transport.incoming_audio(), received)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0)
    await transport.close()
    await asyncio.wait_for(task, timeout=1.0)
    assert received == frames[10:]


async def test_play_rejects_frames_that_are_not_24khz_20ms(
    harness: tuple[FakeClock, TransportProbe],
) -> None:
    _, transport = harness
    await transport.start()
    with pytest.raises(ValueError, match="24 kHz"):
        await transport.play(
            AudioFrame(pcm=np.zeros(320, dtype=np.int16), sample_rate=16000, t_mono_ns=0)
        )
    with pytest.raises(ValueError, match="480 samples"):
        await transport.play(
            AudioFrame(pcm=np.zeros(481, dtype=np.int16), sample_rate=24000, t_mono_ns=0)
        )


def test_inject_audio_rejects_non_16k(
    case: TransportCase, harness: tuple[FakeClock, TransportProbe]
) -> None:
    if not case.expects.get("validates_injected_audio"):
        pytest.skip("this transport does not validate caller-side injection")
    _, transport = harness
    with pytest.raises(ValueError, match="16 kHz"):
        transport.inject_audio(outbound_frame(turn_id=None))


# --- the live WebRTC transport (marker ``livekit``) ---------------------------
#
# The tests above drive a FakeClock and inject caller audio directly; a socket
# can do neither. The live transport joins the contract for the invariants that
# hold without a caller — frame validation, epoch drops, exact playback stats,
# synchronous and idempotent clear_playback, and idempotent close. Media and the
# data channel are asserted in tests/integration/test_livekit_join.py.


def _livekit_transport() -> Transport:
    """Join a fresh room as the agent; the token comes from the local dev keys."""
    from livekit import api

    from duplex.config_ports import port_base_from_env, resolve_ports
    from duplex.core.clock import MonotonicClock
    from duplex.transport.livekit_rt import LiveKitTransport

    room = f"duplex-contract-{uuid.uuid4().hex[:8]}"
    identity = f"agent-{room}"
    token = (
        api.AccessToken(
            os.environ.get("LIVEKIT_API_KEY", "devkey"),
            os.environ.get("LIVEKIT_API_SECRET", "secret"),
        )
        .with_identity(identity)
        .with_grants(api.VideoGrants(room_join=True, room=room, can_publish=True))
        .to_jwt()
    )
    url = f"ws://127.0.0.1:{resolve_ports(port_base_from_env()).livekit_signal}"
    return LiveKitTransport(url, token, identity=identity, clock=MonotonicClock())


LIVE_IMPLEMENTATIONS: list[tuple[str, Callable[[], Transport]]] = [
    ("livekit", _livekit_transport),
]


@pytest.fixture(scope="module")
def live_server() -> None:
    """Skip when the local LiveKit server is down; fail when CI asked for it."""
    import httpx

    from duplex.config_ports import port_base_from_env, resolve_ports

    url = f"http://127.0.0.1:{resolve_ports(port_base_from_env()).livekit_signal}/"
    try:
        httpx.get(url, timeout=2.0)
    except httpx.HTTPError as exc:
        if os.environ.get("DUPLEX_REQUIRE_LIVEKIT") == "1":
            pytest.fail(f"LiveKit is not reachable at {url} ({exc}); run `make infra-up`")
        pytest.skip(f"LiveKit is not running at {url}; run `make infra-up`")


@pytest.fixture(params=LIVE_IMPLEMENTATIONS, ids=[name for name, _ in LIVE_IMPLEMENTATIONS])
async def live_transport(
    request: pytest.FixtureRequest, live_server: None
) -> AsyncIterator[Transport]:
    factory: Callable[[], Transport] = request.param[1]
    transport = factory()
    await transport.start()
    try:
        yield transport
    finally:
        await transport.close()


@pytest.mark.livekit
async def test_live_transport_satisfies_the_protocol(live_transport: Transport) -> None:
    transport: Transport = live_transport
    assert transport is not None
    assert transport.playback_stats().played_samples == 0


@pytest.mark.livekit
async def test_live_play_rejects_frames_that_are_not_24khz_20ms(
    live_transport: Transport,
) -> None:
    with pytest.raises(ValueError, match="24 kHz"):
        await live_transport.play(
            AudioFrame(pcm=np.zeros(320, dtype=np.int16), sample_rate=16000, t_mono_ns=0)
        )
    with pytest.raises(ValueError, match="480 samples"):
        await live_transport.play(
            AudioFrame(pcm=np.zeros(481, dtype=np.int16), sample_rate=24000, t_mono_ns=0)
        )


@pytest.mark.livekit
async def test_live_drops_frames_older_than_the_playback_epoch(
    live_transport: Transport,
) -> None:
    await live_transport.play(outbound_frame(turn_id=2))
    await live_transport.play(outbound_frame(turn_id=1))  # stale: dropped
    await live_transport.play(outbound_frame(turn_id=2))
    await live_transport.play(outbound_frame(turn_id=None))
    stats = live_transport.playback_stats()
    assert stats.dropped_samples == 480
    assert stats.played_samples + stats.queued_samples == 480 * 3


@pytest.mark.livekit
async def test_live_clear_playback_is_synchronous_and_idempotent(
    live_transport: Transport,
) -> None:
    for _ in range(10):
        await live_transport.play(outbound_frame(turn_id=1))
    before = live_transport.playback_stats()
    assert before.queued_samples > 0

    live_transport.clear_playback()
    after = live_transport.playback_stats()
    assert after.queued_samples == 0
    # On the real clock a frame can still be played between the two snapshots. The
    # exact split is checked on a fake clock in tests/transport/test_livekit_unit.py.
    played = after.played_samples - before.played_samples
    dropped = after.dropped_samples - before.dropped_samples
    assert played + dropped == before.queued_samples
    assert dropped > 0

    live_transport.clear_playback()  # idempotent
    assert live_transport.playback_stats() == after


@pytest.mark.livekit
async def test_live_close_is_idempotent(live_transport: Transport) -> None:
    await live_transport.close()
    await live_transport.close()
    assert live_transport.playback_stats().queued_samples == 0
