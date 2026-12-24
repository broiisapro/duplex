"""The loopback transport's timing, backpressure and data-channel behaviour.

What every transport must do is tested in ``tests/contract/test_transport_contract.py``;
this module adds what only the loopback can show: the play-out schedule on the
injected clock (the caller hears a frame at its play time, never earlier), the
one-way latency option, a 60 s stream without drift, and the inbound queue's
drop-oldest accounting.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from duplex.core.clock import FakeClock
from duplex.core.events import (
    AgentStateEvent,
    ClientHelloEvent,
    ConsentUpdateEvent,
    SessionEndEvent,
)
from duplex.core.types import AudioFrame
from duplex.testing.fixtures import drain, silence_frames, tone_frames
from duplex.transport.loopback import (
    INBOUND_QUEUE_FRAMES,
    LoopbackTransport,
    loopback_pair,
)

FRAME_NS = 20_000_000
OUTBOUND_SAMPLES = 480
INBOUND_SAMPLES = 320


def outbound(turn_id: int | None = None, *, amplitude: int = 0) -> AudioFrame:
    """One 24 kHz 20 ms outbound frame (silence unless ``amplitude`` is set)."""
    pcm = np.full(OUTBOUND_SAMPLES, amplitude, dtype=np.int16)
    return AudioFrame(pcm=pcm, sample_rate=24000, t_mono_ns=0, turn_id=turn_id)


def inbound(count: int, *, start_ns: int = 0) -> list[AudioFrame]:
    """``count`` 16 kHz 20 ms inbound frames with capture timestamps."""
    return silence_frames(count, sample_rate=16000, start_ns=start_ns)


async def start_receiver(
    caller_transport: LoopbackTransport,
) -> tuple[list[AudioFrame], asyncio.Task[None]]:
    """Consume ``received_audio()`` into a list in the background."""
    received: list[AudioFrame] = []
    task = asyncio.create_task(drain(caller_transport.received_audio(), received))
    await asyncio.sleep(0)
    return received, task


async def stop(task: asyncio.Task[None]) -> None:
    """Await a consumer task that the transport's close should have ended."""
    await asyncio.wait_for(task, timeout=1.0)


async def flush(clock: FakeClock, rounds: int = 6) -> None:
    """Let woken consumer tasks step without moving the clock."""
    for _ in range(rounds):
        await asyncio.sleep(0)
    await clock.settle()


async def test_received_timing_equals_play_time_on_a_fake_clock() -> None:
    clock = FakeClock()
    transport, caller = loopback_pair(clock, session_id="timing")
    await transport.start()
    received, task = await start_receiver(transport)
    frames = [outbound(turn_id=1) for _ in range(5)]
    for frame in frames:
        await transport.play(frame)
    await flush(clock)

    assert [frame.t_mono_ns for frame in received] == [0]
    for step, play_at_ns in enumerate(range(FRAME_NS, 5 * FRAME_NS, FRAME_NS), start=2):
        clock.advance(20)
        await flush(clock)
        assert [frame.t_mono_ns for frame in received] == [
            index * FRAME_NS for index in range(step)
        ], f"after {step * 20} ms"
        assert received[-1].t_mono_ns == play_at_ns

    assert [frame.turn_id for frame in received] == [1, 1, 1, 1, 1]
    await caller.close()
    await stop(task)


async def test_a_frame_is_never_visible_before_its_play_time() -> None:
    clock = FakeClock()
    transport, caller = loopback_pair(clock)
    await transport.start()
    received, task = await start_receiver(transport)
    for _ in range(3):
        await transport.play(outbound(turn_id=2))
    await flush(clock)

    clock.advance(19.9)
    await flush(clock)
    assert len(received) == 1  # only the frame scheduled at 0 has played
    clock.advance(0.1)
    await flush(clock)
    assert len(received) == 2

    await caller.close()
    await stop(task)


async def test_one_way_latency_delays_the_first_frame() -> None:
    clock = FakeClock()
    transport, caller = loopback_pair(clock, one_way_latency_ms=100)
    await transport.start()
    received, task = await start_receiver(transport)
    await transport.play(outbound(turn_id=1))
    await flush(clock)

    clock.advance(99)
    await flush(clock)
    assert received == []
    clock.advance(1)
    await flush(clock)
    assert len(received) == 1
    assert received[0].t_mono_ns == 100_000_000

    clock.advance(20)
    await clock.settle()
    await caller.close()
    await stop(task)


async def test_one_way_latency_must_be_non_negative() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        loopback_pair(FakeClock(), one_way_latency_ms=-1)


async def test_clear_playback_mid_stream_stops_reception_immediately() -> None:
    clock = FakeClock()
    transport, caller = loopback_pair(clock)
    await transport.start()
    received, task = await start_receiver(transport)
    for _ in range(10):
        await transport.play(outbound(turn_id=1))
    await flush(clock)

    clock.advance(20)
    await flush(clock)
    assert len(received) == 2

    transport.clear_playback()  # synchronous
    clock.advance(1_000)
    await flush(clock)
    assert len(received) == 2, "frames dropped by clear_playback must never arrive"
    stats = transport.playback_stats()
    assert stats.played_samples == 2 * OUTBOUND_SAMPLES
    assert stats.dropped_samples == 8 * OUTBOUND_SAMPLES
    assert stats.queued_samples == 0

    await caller.close()
    await stop(task)


async def test_clear_playback_never_recalls_played_audio_and_is_idempotent() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    for _ in range(3):
        await transport.play(outbound(turn_id=4))
    clock.advance(20)
    await flush(clock)  # frames at 0 and 20 ms have played

    transport.clear_playback()
    first = transport.playback_stats()
    assert first.played_samples == 2 * OUTBOUND_SAMPLES
    assert first.dropped_samples == OUTBOUND_SAMPLES

    transport.clear_playback()
    assert transport.playback_stats() == first


async def test_sixty_second_stream_does_not_drift() -> None:
    clock = FakeClock()
    transport, caller = loopback_pair(clock)
    await transport.start()
    received, task = await start_receiver(transport)

    frames = 3_000  # 60 s at 20 ms
    for _index in range(frames):
        await transport.play(outbound(turn_id=1))
        await flush(clock, rounds=2)
        clock.advance(20)
        await flush(clock, rounds=2)

    assert len(received) == frames
    timestamps = [frame.t_mono_ns for frame in received]
    assert timestamps == [index * FRAME_NS for index in range(frames)]
    assert timestamps[-1] == 59_980_000_000
    stats = transport.playback_stats()
    assert stats.played_samples == frames * OUTBOUND_SAMPLES
    assert stats.dropped_samples == 0
    assert stats.queued_samples == 0

    await caller.close()
    await stop(task)


async def test_inbound_queue_is_bounded_and_drops_the_oldest() -> None:
    clock = FakeClock()
    transport, caller = loopback_pair(clock)
    await transport.start()
    frames = inbound(INBOUND_QUEUE_FRAMES + 10)
    for frame in frames:
        await caller.send_audio(frame)
    assert transport.inbound_dropped_frames == 10

    received: list[AudioFrame] = []
    task = asyncio.create_task(drain(transport.incoming_audio(), received))
    await asyncio.sleep(0)
    await caller.close()
    await stop(task)
    assert received == frames[10:]


async def test_inbound_frames_arrive_in_order_at_their_capture_times() -> None:
    clock = FakeClock()
    transport, caller = loopback_pair(clock, session_id="caller-1")
    await transport.start()
    frames = tone_frames(3, sample_rate=16000, start_ns=1_000)

    received: list[AudioFrame] = []
    task = asyncio.create_task(drain(transport.incoming_audio(), received))
    await asyncio.sleep(0)
    for frame in frames:
        await caller.send_audio(frame)
    await caller.close()
    await stop(task)

    assert received == frames
    assert [frame.t_mono_ns for frame in received] == [
        1_000,
        1_000 + FRAME_NS,
        1_000 + 2 * FRAME_NS,
    ]
    assert transport.session_id == "caller-1"


async def test_outbound_frames_must_be_24khz_480_samples() -> None:
    transport, _caller = loopback_pair(FakeClock())
    with pytest.raises(ValueError, match="24 kHz"):
        await transport.play(
            AudioFrame(
                pcm=np.zeros(INBOUND_SAMPLES, dtype=np.int16), sample_rate=16000, t_mono_ns=0
            )
        )
    with pytest.raises(ValueError, match="480 samples"):
        await transport.play(
            AudioFrame(pcm=np.zeros(481, dtype=np.int16), sample_rate=24000, t_mono_ns=0)
        )


async def test_inbound_frames_must_be_16khz_320_samples() -> None:
    _transport, caller = loopback_pair(FakeClock())
    with pytest.raises(ValueError, match="16 kHz"):
        await caller.send_audio(outbound())
    with pytest.raises(ValueError, match="320 samples"):
        await caller.send_audio(
            AudioFrame(pcm=np.zeros(160, dtype=np.int16), sample_rate=16000, t_mono_ns=0)
        )


async def test_events_cross_as_json_models_both_ways() -> None:
    clock = FakeClock()
    transport, caller = loopback_pair(clock, session_id="events")
    await transport.start()

    events: list[object] = []
    event_task = asyncio.create_task(drain(caller.events(), events))
    client_events: list[object] = []
    client_task = asyncio.create_task(drain(transport.client_events(), client_events))
    await asyncio.sleep(0)

    ready = AgentStateEvent(session_id="events", seq=0, state="listening")
    end = SessionEndEvent(session_id="events", seq=1, reason="test")
    await transport.send_event(ready)
    await transport.send_event(end)
    hello = ClientHelloEvent(session_id="events", seq=1, ua="pytest", aec=True)
    consent = ConsentUpdateEvent(session_id="events", seq=2, recording=True)
    await caller.send_event(hello)
    await caller.send_event(consent)

    await caller.close()
    await stop(event_task)
    await stop(client_task)
    assert events == [ready, end]
    assert client_events == [hello, consent]
    assert transport.sent_events == [ready, end]


async def test_playback_stats_is_exact_before_and_after_playout() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    for _ in range(10):
        await transport.play(outbound(turn_id=3))
    stats = transport.playback_stats()
    assert (stats.played_samples, stats.queued_samples, stats.dropped_samples) == (
        OUTBOUND_SAMPLES,
        9 * OUTBOUND_SAMPLES,
        0,
    )

    clock.advance(100)
    await flush(clock)
    stats = transport.playback_stats()
    assert (stats.played_samples, stats.queued_samples, stats.dropped_samples) == (
        6 * OUTBOUND_SAMPLES,
        4 * OUTBOUND_SAMPLES,
        0,
    )

    await transport.play(outbound(turn_id=2))  # stale turn: dropped, no wait
    stats = transport.playback_stats()
    assert stats.dropped_samples == OUTBOUND_SAMPLES
    assert stats.queued_samples == 4 * OUTBOUND_SAMPLES


async def test_close_is_idempotent_and_ends_every_iterator() -> None:
    clock = FakeClock()
    transport, caller = loopback_pair(clock)
    await transport.start()

    received: list[AudioFrame] = []
    inbound_frames: list[AudioFrame] = []
    events: list[object] = []
    clients: list[object] = []
    tasks = [
        asyncio.create_task(drain(transport.received_audio(), received)),
        asyncio.create_task(drain(transport.incoming_audio(), inbound_frames)),
        asyncio.create_task(drain(caller.events(), events)),
        asyncio.create_task(drain(transport.client_events(), clients)),
    ]
    await asyncio.sleep(0)
    await caller.close()
    await transport.close()
    for task in tasks:
        await stop(task)


async def test_frames_after_close_are_ignored() -> None:
    clock = FakeClock()
    transport, caller = loopback_pair(clock)
    await transport.start()
    await caller.close()
    await caller.send_audio(inbound(1)[0])  # no caller on the line any more
    await transport.play(outbound(turn_id=1))
    assert transport.playback_stats().queued_samples == 0
    assert transport.inbound_dropped_frames == 0
