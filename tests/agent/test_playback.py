"""Playback pacer tests: bounded lookahead, pause/resume, cancel, played text.

The PRD section 12 named test lives here:
``test_playback_lookahead_bounded_200ms``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

import numpy as np
import pytest

from duplex.agent.playback import FRAME_SAMPLES, ChunkResult, Playback
from duplex.core.cancel import CancelToken
from duplex.core.clock import FakeClock
from duplex.core.types import AudioFrame
from duplex.testing.fakes import FakeTransport, FakeTTS

VOICE = "af_heart"


async def spin(clock: FakeClock, rounds: int = 80) -> None:
    """Let woken tasks run to their next suspension point, then settle the clock."""
    for _ in range(rounds):
        await asyncio.sleep(0)
    await clock.settle()


async def step(clock: FakeClock, ms: float = 20.0, rounds: int = 80) -> None:
    """Let tasks run at the current time, advance one frame, then run again."""
    await spin(clock, rounds)
    clock.advance(ms)
    await spin(clock, rounds)


async def pump_until(
    clock: FakeClock,
    predicate: Callable[[], bool],
    *,
    max_steps: int = 2000,
    ms: float = 20.0,
) -> None:
    """Advance until ``predicate()`` is true (it must become true)."""
    await spin(clock)
    for _ in range(max_steps):
        if predicate():
            return
        await step(clock, ms)
    raise AssertionError("condition never became true")


async def collect(iterator: AsyncIterator[AudioFrame]) -> list[AudioFrame]:
    return [frame async for frame in iterator]


async def submit_complete(
    clock: FakeClock,
    playback: Playback,
    tts: FakeTTS,
    turn_id: int,
    chunk_index: int,
    text: str,
) -> ChunkResult:
    """Submit one chunk and pump the clock until it has fully played."""
    task = asyncio.create_task(
        playback.submit(turn_id, chunk_index, text, tts.synthesize(text, VOICE, CancelToken()))
    )
    await pump_until(clock, task.done)
    return await asyncio.wait_for(task, timeout=5.0)


def accepted_frames_for(transport: FakeTransport, turn_id: int) -> list[AudioFrame]:
    return [out.frame for out in transport.accepted_frames() if out.frame.turn_id == turn_id]


def pcm_signature(frames: list[AudioFrame]) -> list[bytes]:
    return [frame.pcm.tobytes() for frame in frames]


async def test_playback_lookahead_bounded_200ms() -> None:
    """A 10 s zero-delay burst never sits more than 200 ms ahead of real time."""
    clock = FakeClock()
    transport = FakeTransport(clock)
    playback = Playback(transport, clock, lookahead_ms=200)
    tts = FakeTTS(clock=clock)
    text = " ".join(["word"] * 167)  # 10.02 s at 60 ms per word
    task = asyncio.create_task(
        playback.submit(7, 0, text, tts.synthesize(text, VOICE, CancelToken()))
    )
    await clock.settle()

    for _ in range(700):
        await step(clock)
        now = clock.now_ns()
        ahead = [out.play_at_ns - now for out in transport.accepted_frames()]
        assert ahead, "no frames were accepted yet"
        assert max(ahead) <= 200_000_000, f"lookahead exceeded: {max(ahead) / 1e6} ms"
        if task.done():
            break

    result = await asyncio.wait_for(task, timeout=5.0)
    assert result.complete is True
    assert len(transport.accepted_frames()) == 501  # exactly 10.02 s of 20 ms frames
    assert playback.idle is True
    await playback.aclose()


async def test_frames_are_forwarded_in_order_and_tagged_with_the_turn() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock)
    playback = Playback(transport, clock)
    tts = FakeTTS(clock=clock)
    text = "one two three"
    expected = await collect(tts.synthesize(text, VOICE, CancelToken()))
    task = asyncio.create_task(
        playback.submit(4, 0, text, tts.synthesize(text, VOICE, CancelToken()))
    )
    await pump_until(clock, task.done)
    result = await asyncio.wait_for(task, timeout=5.0)
    assert result == ChunkResult(
        turn_id=4,
        chunk_index=0,
        text=text,
        total_samples=9 * FRAME_SAMPLES,
        played_samples=9 * FRAME_SAMPLES,
        complete=True,
        cancelled=False,
    )
    forwarded = accepted_frames_for(transport, 4)
    assert pcm_signature(forwarded) == pcm_signature(expected)
    assert all(frame.turn_id == 4 for frame in forwarded)
    await playback.aclose()


async def test_first_frame_callback_fires_once_per_turn() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock)
    seen: list[int] = []
    playback = Playback(transport, clock, on_first_frame=seen.append)
    tts = FakeTTS(clock=clock)
    for index, text in enumerate(("one two", "three four")):
        submit = asyncio.create_task(
            playback.submit(3, index, text, tts.synthesize(text, VOICE, CancelToken()))
        )
        await pump_until(clock, submit.done)
        await asyncio.wait_for(submit, timeout=5.0)
    assert seen == [3]
    await playback.aclose()


async def test_pause_and_resume_replay_the_paused_chunk_from_its_start() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock)
    playback = Playback(transport, clock)
    tts = FakeTTS(clock=clock)
    first = "alpha beta"
    second = "gamma delta epsilon zeta"
    expected_first = await collect(tts.synthesize(first, VOICE, CancelToken()))
    expected_second = await collect(tts.synthesize(second, VOICE, CancelToken()))

    tasks = [
        asyncio.create_task(
            playback.submit(2, 0, first, tts.synthesize(first, VOICE, CancelToken()))
        ),
        asyncio.create_task(
            playback.submit(2, 1, second, tts.synthesize(second, VOICE, CancelToken()))
        ),
    ]
    # Play the first chunk and a prefix of the second.
    for _ in range(8):
        await step(clock)
    playback.pause()
    before_pause = pcm_signature(accepted_frames_for(transport, 2))

    # While paused nothing is forwarded, however long we wait.
    for _ in range(25):
        await step(clock)
    assert pcm_signature(accepted_frames_for(transport, 2)) == before_pause

    playback.resume()
    for _ in range(80):
        await step(clock)
        if all(task.done() for task in tasks):
            break
    results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=5.0)
    assert all(result.complete for result in results)

    forwarded = pcm_signature(accepted_frames_for(transport, 2))
    signature = pcm_signature(expected_second)
    # Everything after the pause is the second chunk replayed from its first frame.
    replayed = forwarded[len(before_pause) :]
    assert replayed == signature
    # The pre-pause frames were the whole first chunk plus a prefix of the second.
    first_len = len(expected_first)
    assert before_pause[:first_len] == pcm_signature(expected_first)
    assert before_pause[first_len:] == signature[: len(before_pause) - first_len]
    assert len(replayed) == len(signature)  # exactly once
    await playback.aclose()


async def test_cancel_while_the_producer_is_still_yielding_stops_the_turn() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock)
    playback = Playback(transport, clock)
    tts = FakeTTS(frame_delay_ms=5.0, clock=clock)
    text = " ".join(["word"] * 40)  # 2.4 s, still producing when cancel fires
    task = asyncio.create_task(
        playback.submit(9, 0, text, tts.synthesize(text, VOICE, CancelToken()))
    )
    for _ in range(10):
        await step(clock)
    assert not task.done()
    assert accepted_frames_for(transport, 9)  # frames are flowing

    playback.cancel(9)
    accepted_at_cancel = pcm_signature(accepted_frames_for(transport, 9))
    for _ in range(200):
        await step(clock)
    assert pcm_signature(accepted_frames_for(transport, 9)) == accepted_at_cancel

    result = await asyncio.wait_for(task, timeout=5.0)
    assert result.cancelled is True
    assert result.complete is False
    assert result.played is False
    stats = playback.stats(9)
    assert stats[0].played_samples <= stats[0].total_samples
    assert text.startswith(playback.played_text(9))
    await playback.aclose()


async def test_cancel_drops_queued_frames_and_other_turns_continue() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock)
    playback = Playback(transport, clock)
    tts = FakeTTS(clock=clock)
    first = "one two"
    second = "three four"
    first_task = asyncio.create_task(
        playback.submit(1, 0, first, tts.synthesize(first, VOICE, CancelToken()))
    )
    second_task = asyncio.create_task(
        playback.submit(2, 0, second, tts.synthesize(second, VOICE, CancelToken()))
    )
    await step(clock)
    playback.cancel(1)
    await pump_until(clock, lambda: first_task.done() and second_task.done())
    second_result = await asyncio.wait_for(second_task, timeout=5.0)
    first_result = await asyncio.wait_for(first_task, timeout=5.0)
    assert second_result.complete is True
    assert first_result.cancelled is True
    assert accepted_frames_for(transport, 2)  # the next turn still played
    await playback.aclose()


async def test_played_text_returns_fully_played_chunks() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock)
    playback = Playback(transport, clock)
    tts = FakeTTS(clock=clock)
    await submit_complete(clock, playback, tts, 1, 0, "hello there")
    await submit_complete(clock, playback, tts, 1, 1, "again")
    assert playback.played_text(1) == "hello there again"
    assert playback.played_text(99) == ""
    await playback.aclose()


async def test_played_text_proportional_estimate_for_a_partial_chunk() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock)
    playback = Playback(transport, clock)
    tts = FakeTTS(clock=clock)
    text = "one two three"  # 9 frames; fits in the 10-frame buffer, so production ends
    task = asyncio.create_task(
        playback.submit(1, 0, text, tts.synthesize(text, VOICE, CancelToken()))
    )
    await step(clock, ms=60.0)  # three frames played of nine -> one of three words
    assert playback.played_text(1) == "one"
    await pump_until(clock, task.done)
    await asyncio.wait_for(task, timeout=5.0)
    assert playback.played_text(1) == "one two three"
    await playback.aclose()


async def test_played_text_is_a_prefix_and_never_exceeds_the_chunk_words() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock)
    playback = Playback(transport, clock)
    tts = FakeTTS(clock=clock)
    text = "alpha beta gamma delta"
    task = asyncio.create_task(
        playback.submit(1, 0, text, tts.synthesize(text, VOICE, CancelToken()))
    )
    for _ in range(4):
        await step(clock)
    partial = playback.played_text(1)
    assert text.startswith(partial)
    assert partial != text
    await pump_until(clock, task.done)
    assert playback.played_text(1) == text
    await playback.aclose()


async def test_wait_idle_blocks_while_audio_is_pending_and_returns_when_done() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock)
    playback = Playback(transport, clock)
    tts = FakeTTS(clock=clock)
    text = " ".join(["word"] * 20)  # 1.2 s
    submit = asyncio.create_task(
        playback.submit(1, 0, text, tts.synthesize(text, VOICE, CancelToken()))
    )
    await step(clock)
    waiter = asyncio.create_task(playback.wait_idle())
    for _ in range(10):
        await step(clock)
    assert not waiter.done()
    await pump_until(clock, submit.done)
    await asyncio.wait_for(waiter, timeout=5.0)
    await asyncio.wait_for(submit, timeout=5.0)
    assert playback.idle is True
    await playback.aclose()


async def test_fresh_playback_is_idle() -> None:
    playback = Playback(FakeTransport(FakeClock()), FakeClock())
    await asyncio.wait_for(playback.wait_idle(), timeout=1.0)
    assert playback.idle is True
    await playback.aclose()


async def test_chunk_queue_is_bounded_to_max_chunks() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock)
    playback = Playback(transport, clock, max_chunks=4)
    tts = FakeTTS(clock=clock)
    text = " ".join(["word"] * 30)  # 1.8 s per chunk
    tasks = [
        asyncio.create_task(
            playback.submit(1, index, text, tts.synthesize(text, VOICE, CancelToken()))
        )
        for index in range(5)
    ]
    for _ in range(5):
        await step(clock)
    assert len(playback.stats(1)) == 4  # the fifth submit waits for a slot
    assert not tasks[4].done()
    await pump_until(clock, lambda: all(task.done() for task in tasks), max_steps=2000)
    results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=5.0)
    assert all(result.complete for result in results)
    assert [result.chunk_index for result in results] == [0, 1, 2, 3, 4]
    await playback.aclose()


async def test_frames_that_are_not_20ms_24khz_are_rejected() -> None:
    clock = FakeClock()
    playback = Playback(FakeTransport(clock), clock)

    async def bad_frames() -> AsyncIterator[AudioFrame]:
        yield AudioFrame(
            pcm=np.zeros(320, dtype=np.int16), sample_rate=16000, t_mono_ns=clock.now_ns()
        )

    with pytest.raises(ValueError, match="24 kHz frames"):
        await playback.submit(1, 0, "bad", bad_frames())
    await playback.aclose()


async def test_pause_resume_are_idempotent_and_counted() -> None:
    clock = FakeClock()
    playback = Playback(FakeTransport(clock), clock)
    playback.pause()
    playback.pause()
    playback.resume()
    playback.resume()
    assert playback.paused is False
    assert playback.pauses == 1
    assert playback.resumes == 1
    await playback.aclose()


async def test_aclose_releases_every_producer() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock)
    playback = Playback(transport, clock)
    tts = FakeTTS(frame_delay_ms=5.0, clock=clock)
    text = " ".join(["word"] * 50)
    task = asyncio.create_task(
        playback.submit(1, 0, text, tts.synthesize(text, VOICE, CancelToken()))
    )
    for _ in range(5):
        await step(clock)
    await playback.aclose()
    await pump_until(clock, task.done)
    result = await asyncio.wait_for(task, timeout=5.0)
    assert result.cancelled is True


async def test_cancel_after_completion_keeps_the_played_text() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock)
    playback = Playback(transport, clock)
    tts = FakeTTS(clock=clock)
    result = await submit_complete(clock, playback, tts, 5, 0, "all done")
    assert result.complete is True
    playback.cancel(5)
    assert playback.played_text(5) == "all done"
    await playback.aclose()
