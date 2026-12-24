"""Outbound frame accounting: the transport ledger and the pacer's late frames.

Decision K44 splits the numbers at the boundary that can see them: the pacer
knows a frame's scheduled real-time slot, the transport knows which frames it
refused and which an intentional ``clear_playback()`` removed. These tests
drive both with a :class:`~duplex.core.clock.FakeClock`, so every count is a
consequence of clock time, never of scheduler luck.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import numpy as np

from duplex.agent.playback import LATE_FRAME_NS, Playback
from duplex.core.clock import FakeClock
from duplex.core.types import AudioFrame
from duplex.transport.counters import OutboundLedger, TransportFrameCounters, TurnFrames
from duplex.transport.loopback import LoopbackTransport, loopback_pair

OUTBOUND_SAMPLES = 480


def outbound(turn_id: int | None = 1, *, amplitude: int = 0) -> AudioFrame:
    """One 24 kHz 20 ms outbound frame."""
    return AudioFrame(
        pcm=np.full(OUTBOUND_SAMPLES, amplitude, dtype=np.int16),
        sample_rate=24000,
        t_mono_ns=0,
        turn_id=turn_id,
    )


async def pump(clock: FakeClock, *, rounds: int = 40) -> None:
    for _ in range(rounds):
        await asyncio.sleep(0)
    await clock.settle()


async def finish(clock: FakeClock, task: asyncio.Task[object], *, max_steps: int = 400) -> None:
    """Advance the clock in 20 ms steps until the playback task is done."""
    for _ in range(max_steps):
        if task.done():
            await asyncio.wait_for(task, timeout=5.0)
            return
        clock.advance(20)
        await pump(clock, rounds=10)
    raise AssertionError("playback never finished")


async def frames_of(count: int, *, gate: asyncio.Event | None = None) -> AsyncIterator[AudioFrame]:
    """Yield ``count`` outbound frames, optionally waiting for ``gate`` first."""
    if gate is not None:
        await gate.wait()
    for _ in range(count):
        yield outbound()


def playback_over(transport: LoopbackTransport, clock: FakeClock) -> Playback:
    return Playback(transport, clock)


# -- the ledger --------------------------------------------------------------


def test_the_ledger_counts_every_category_separately() -> None:
    ledger = OutboundLedger()
    assert ledger.snapshot() == TransportFrameCounters()
    for _ in range(3):
        ledger.accepted()
    ledger.dropped()
    ledger.dropped(2)
    for _ in range(4):
        ledger.refused_by_clear()
    assert ledger.snapshot() == TransportFrameCounters(
        accepted_frames=3, dropped_frames=3, cleared_frames=4
    )


# -- the loopback transport --------------------------------------------------


async def test_accepted_frames_are_counted_per_frame() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    await transport.start()
    for _ in range(5):
        await transport.play(outbound(turn_id=1))
    assert transport.frame_counters() == TransportFrameCounters(accepted_frames=5)


async def test_a_stale_epoch_frame_is_dropped_not_cleared() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    await transport.start()
    await transport.play(outbound(turn_id=2))
    await transport.play(outbound(turn_id=1))
    counters = transport.frame_counters()
    assert counters.accepted_frames == 1
    assert counters.dropped_frames == 1
    assert counters.cleared_frames == 0


async def test_clear_playback_counts_cleared_frames() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    await transport.start()
    for _ in range(10):
        await transport.play(outbound(turn_id=1))
    # The first frame is due at t=0, the rest are queued ahead of the clock.
    transport.clear_playback()
    counters = transport.frame_counters()
    assert counters.accepted_frames == 10
    assert counters.cleared_frames == 9
    assert counters.dropped_frames == 0


async def test_close_counts_unplayed_frames_as_dropped() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    await transport.start()
    for _ in range(5):
        await transport.play(outbound(turn_id=1))
    await transport.close()
    counters = transport.frame_counters()
    assert counters.accepted_frames == 5
    assert counters.cleared_frames == 0
    assert counters.dropped_frames == 4


async def test_a_frame_after_close_is_dropped() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    await transport.start()
    await transport.close()
    await transport.play(outbound(turn_id=1))
    assert transport.frame_counters() == TransportFrameCounters(dropped_frames=1)


# -- audio played per turn ---------------------------------------------------


def test_the_ledger_keeps_turns_apart_and_in_order() -> None:
    ledger = OutboundLedger()
    ledger.accepted(turn_id=2)
    ledger.accepted(turn_id=1)
    ledger.accepted(turn_id=2)
    ledger.accepted()  # a frame that belongs to no turn
    ledger.removed(1, intentional=True)
    assert ledger.turns() == (TurnFrames(turn_id=1, frames_out=0), TurnFrames(2, 2))
    assert ledger.turns()[1].played_ms == 40.0
    assert ledger.snapshot() == TransportFrameCounters(accepted_frames=4, cleared_frames=1)


def test_heard_ms_runs_from_the_first_to_the_last_audible_frame() -> None:
    ledger = OutboundLedger()
    for audible in (False, False, True, False, True, True, False):
        ledger.accepted(turn_id=1, audible=audible)
    for _ in range(3):
        ledger.accepted(turn_id=2, audible=False)
    first, second = ledger.turns()
    # The quiet frame between two audible ones is heard as a pause, but isn't loud.
    assert (first.played_ms, first.heard_ms, first.loud_ms) == (140.0, 80.0, 60.0)
    assert (second.played_ms, second.heard_ms, second.loud_ms) == (60.0, 0.0, 0.0)

    for _ in range(3):  # a clear takes the newest frames back, two of them audible
        ledger.removed(1, intentional=True)
    first = ledger.turns()[0]
    assert (first.played_ms, first.heard_ms, first.loud_ms) == (80.0, 20.0, 20.0)


async def test_the_silence_around_a_voice_is_played_but_not_heard() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    await transport.start()
    for amplitude in (0, 0, 8000, 8000, 0, 8000, 100, 0):  # 100 is about -50 dBFS
        await transport.play(outbound(turn_id=1, amplitude=amplitude))
    clock.advance(200)
    (turn,) = transport.turn_frames()
    assert (turn.played_ms, turn.heard_ms, turn.loud_ms) == (160.0, 80.0, 60.0)


async def test_two_turns_one_interrupted_give_exact_counts() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    await transport.start()
    playback = playback_over(transport, clock)

    first = asyncio.create_task(playback.submit(1, 0, "one two three", frames_of(15)))
    await pump(clock)
    await finish(clock, first)

    second = asyncio.create_task(playback.submit(2, 0, "four five six", frames_of(50)))
    await pump(clock)
    # The second turn starts when the first one's last frame ends, 20 ms from
    # now, so its first 12 frames reach their play time. The next ones are queued.
    for _ in range(12):
        clock.advance(20)
        await pump(clock, rounds=10)
    playback.cancel(2)
    await asyncio.wait_for(second, timeout=5.0)

    assert transport.turn_frames() == (TurnFrames(1, 15), TurnFrames(2, 12))
    assert [turn.played_ms for turn in transport.turn_frames()] == [300.0, 240.0]
    counters = transport.frame_counters()
    assert counters.accepted_frames - counters.cleared_frames == 27
    assert counters.cleared_frames > 0
    await playback.aclose()


async def test_audio_cut_off_by_the_end_of_the_call_was_not_played() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    await transport.start()
    for _ in range(5):
        await transport.play(outbound(turn_id=1))
    await transport.close()
    assert transport.turn_frames() == (TurnFrames(1, 1),)


# -- the pacer's late frames -------------------------------------------------


async def test_a_steady_stream_has_no_late_frames() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    await transport.start()
    playback = playback_over(transport, clock)
    task = asyncio.create_task(playback.submit(1, 0, "one two three", frames_of(15)))
    await pump(clock)
    await finish(clock, task)
    assert playback.frames_forwarded == 15
    assert playback.late_frames == 0
    assert transport.frame_counters().accepted_frames == 15
    await playback.aclose()


async def test_a_stalled_pacer_counts_the_frame_that_missed_its_slot() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    await transport.start()
    playback = playback_over(transport, clock)
    task = asyncio.create_task(playback.submit(1, 0, "one two three", frames_of(40)))
    # Fill the 200 ms lookahead, then freeze the loop for longer than it can
    # absorb: the next frame is handed over after its play slot.
    for _ in range(40):
        await pump(clock, rounds=6)
    clock.advance(300)
    await pump(clock, rounds=20)
    await finish(clock, task)
    assert playback.frames_forwarded == 40
    assert playback.late_frames == 1, "one discontinuity, one late frame"
    await playback.aclose()


async def test_the_first_frame_of_a_new_utterance_is_not_late() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    await transport.start()
    playback = playback_over(transport, clock)
    first = asyncio.create_task(playback.submit(1, 0, "hello", frames_of(10)))
    await pump(clock)
    await finish(clock, first)
    # A long silence, then a second utterance: its first frame starts a new
    # real-time schedule instead of missing a slot that ran out long ago.
    clock.advance(5_000)
    await pump(clock)
    second = asyncio.create_task(playback.submit(2, 0, "again", frames_of(10)))
    await pump(clock)
    await finish(clock, second)
    assert playback.frames_forwarded == 20
    assert playback.late_frames == 0
    await playback.aclose()


async def test_a_slow_first_tts_frame_is_not_late() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    await transport.start()
    playback = playback_over(transport, clock)
    gate = asyncio.Event()
    task = asyncio.create_task(playback.submit(1, 0, "hello", frames_of(12, gate=gate)))
    clock.advance(800)
    await pump(clock, rounds=20)
    gate.set()
    await pump(clock, rounds=10)
    await finish(clock, task)
    assert playback.frames_forwarded == 12
    assert playback.late_frames == 0
    await playback.aclose()


async def test_cancelled_frames_never_reach_the_transport() -> None:
    clock = FakeClock()
    transport, _caller = loopback_pair(clock)
    await transport.start()
    playback = playback_over(transport, clock)
    task = asyncio.create_task(playback.submit(1, 0, "one two", frames_of(100)))
    for _ in range(20):
        await pump(clock, rounds=6)
    playback.cancel(1)
    await asyncio.wait_for(task, timeout=5.0)
    forwarded = playback.frames_forwarded
    assert forwarded < 100
    assert transport.frame_counters().accepted_frames == forwarded
    await playback.aclose()


def test_the_late_threshold_is_the_interface_twenty_milliseconds() -> None:
    assert LATE_FRAME_NS == 20_000_000
