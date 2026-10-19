"""FR-1.12: backchannels pause nothing and never become a user turn."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from duplex.core.types import Done, TextDelta

LONG_RESPONSE = " ".join(["word"] * 80)
SCRIPTS = [
    [TextDelta(LONG_RESPONSE), Done({}, "stop")],
    [TextDelta("Second answer."), Done({}, "stop")],
]


def frames_for_turn(harness: Any, turn_id: int) -> list[Any]:
    return [out for out in harness.transport.accepted_frames() if out.frame.turn_id == turn_id]


async def response_underway(harness: Any) -> None:
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(3, 0)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    await harness.run_until(
        lambda: (
            bool(harness.playback.stats(1))
            and harness.playback.stats(1)[0].played_samples >= 480 * 8
        )
    )
    assert harness.session.state == "speaking"


async def speak(harness: Any, frames: int) -> None:
    for _ in range(frames):
        harness.inject_speech()
        await harness.pump()


async def test_backchannel_resumes_playback_and_is_not_a_turn(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(
        transcripts=["hello", "mm hm", "next"], scripts=SCRIPTS, tts_frame_delay_ms=5.0
    )
    await harness.start()
    await response_underway(harness)
    before = len(frames_for_turn(harness, 1))

    await speak(harness, 33)  # 660 ms: two partials, the second is "mm hm"
    await harness.run_until(lambda: harness.session.false_pauses == 1, max_steps=40)
    assert harness.session.bargeins_confirmed == 0
    assert harness.session.state == "speaking"
    assert harness.playback.resumes >= 1
    assert harness.session.pause_latencies_ms
    assert max(harness.session.pause_latencies_ms) <= 50

    for _ in range(20):
        harness.inject_silence()
        await harness.pump()
    assert harness.session.turns_committed == 1  # the backchannel became no turn
    assert len(harness.llm.requests) == 1
    assert len(frames_for_turn(harness, 1)) > before  # playback resumed
    await harness.run_until(lambda: harness.session.state == "listening", max_steps=400)
    await harness.close()


async def test_short_noise_is_a_false_pause(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(transcripts=["hello", ""], scripts=SCRIPTS, tts_frame_delay_ms=5.0)
    await harness.start()
    await response_underway(harness)

    await speak(harness, 10)  # 200 ms with no words: below the 400 ms rule
    await harness.run_until(lambda: harness.session.false_pauses == 1, max_steps=40)
    assert harness.session.state == "speaking"
    assert len(harness.llm.requests) == 1
    assert harness.session.turns_committed == 1
    await harness.close()


async def test_a_long_backchannel_can_defer_the_deadline(make_harness: Callable[..., Any]) -> None:
    """A drawled "mm hm" past 400 ms resumes instead of interrupting (FR-1.12)."""
    harness = make_harness(
        transcripts=["hello", "mm hm", "next"], scripts=SCRIPTS, tts_frame_delay_ms=5.0
    )
    await harness.start()
    await response_underway(harness)
    await speak(harness, 40)  # 800 ms, still inside the 1.2 s backchannel window
    await harness.run_until(lambda: harness.session.false_pauses == 1, max_steps=60)
    assert harness.session.bargeins_confirmed == 0
    await harness.close()


async def test_the_response_completes_after_a_backchannel(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(transcripts=["hello", "okay"], scripts=SCRIPTS, tts_frame_delay_ms=5.0)
    await harness.start()
    await response_underway(harness)
    await speak(harness, 33)
    await harness.run_until(lambda: harness.session.false_pauses == 1, max_steps=40)
    await harness.run_until(lambda: harness.session.state == "listening", max_steps=600)
    assert harness.session.state == "listening"
    assistant = [
        message
        for message in harness.session.history.messages_for_llm()
        if message.role == "assistant"
    ][-1]
    assert assistant.interrupted is False
    assert assistant.content == LONG_RESPONSE
    await harness.close()
