"""FR-1.11: pause-then-decide barge-in and bounded cancellation.

The PRD section 12 named test lives here:
``test_bargein_no_stale_audio_after_cancel``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

from duplex.core.clock import Clock
from duplex.core.types import Done, TextDelta, ToolCallEvent

LONG_RESPONSE = " ".join(["word"] * 80)  # 4.8 s of FakeTTS audio
RESPONSE_SCRIPTS = [
    [TextDelta(LONG_RESPONSE), Done({}, "stop")],
    [TextDelta("Second answer."), Done({}, "stop")],
]


class SlowToolBackend:
    """A tool backend that takes half a second on the session clock."""

    def __init__(self, clock: Clock, transport: Any = None) -> None:
        del transport
        self._clock = clock
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, args))
        await self._clock.sleep(0.5)
        return {"services": []}


async def speak_while_speaking(harness: Any, frames: int = 22) -> None:
    """The caller talks over the agent for at least the decision window."""
    for _ in range(frames):
        harness.inject_speech()
        await harness.pump()


def frames_for_turn(harness: Any, turn_id: int) -> list[Any]:
    return [out for out in harness.transport.accepted_frames() if out.frame.turn_id == turn_id]


async def test_bargein_no_stale_audio_after_cancel(make_harness: Callable[..., Any]) -> None:
    """After a confirmed interruption no frame of the turn reaches play again."""
    harness = make_harness(
        transcripts=["hello", "what about tuesday", "yes please"],
        scripts=RESPONSE_SCRIPTS,
        tts_frame_delay_ms=5.0,
    )
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")  # disclosure done

    await harness.speak_then_silence(3, 0)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    await harness.run_until(
        lambda: (
            bool(harness.playback.stats(1))
            and harness.playback.stats(1)[0].played_samples >= 480 * 8
        )
    )
    assert harness.session.state == "speaking"
    stats = harness.playback.stats(1)
    assert stats
    assert stats[0].complete is False  # the TTS is still producing

    # Pause happens on the very next VAD start, within the 50 ms budget.
    harness.inject_speech()
    await harness.pump()
    assert harness.session.state == "paused"
    assert harness.session.last_pause_latency_ms is not None
    assert harness.session.last_pause_latency_ms <= 50

    # Keep talking: the ASR partial confirms the interruption before 400 ms.
    await speak_while_speaking(harness, frames=20)
    await harness.run_until(lambda: harness.session.bargeins_confirmed == 1, max_steps=40)
    await harness.run_until(
        lambda: harness.session.turn_task is None or harness.session.turn_task.done(),
        max_steps=20,
    )
    turn = harness.session.turn_task
    assert turn is None or turn.cancelled() or turn.done()
    assert harness.session.last_cancel_latency_ms is not None
    assert harness.session.last_cancel_latency_ms <= 100

    accepted_at_cancel = Counter(
        (out.play_at_ns, out.frame.pcm[:16].tobytes()) for out in frames_for_turn(harness, 1)
    )
    for _ in range(120):  # 2.4 s: no frame of the interrupted turn may appear
        harness.inject_silence()
        await harness.pump()
    later = Counter(
        (out.play_at_ns, out.frame.pcm[:16].tobytes()) for out in frames_for_turn(harness, 1)
    )
    assert not (later - accepted_at_cancel)

    assert harness.session.state in ("thinking", "speaking", "listening", "paused")
    interrupted = [
        message
        for message in harness.session.history.messages_for_llm()
        if message.role == "assistant" and message.interrupted
    ]
    assert interrupted
    assert interrupted[-1].content.endswith("—")
    assert interrupted[-1].content != LONG_RESPONSE
    await harness.close()


async def test_bargein_during_the_disclosure(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(
        transcripts=["hello there"],
        scripts=RESPONSE_SCRIPTS,
        tts_frame_delay_ms=5.0,
    )
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "speaking", max_steps=20)
    await speak_while_speaking(harness, frames=20)
    await harness.run_until(lambda: harness.session.bargeins_confirmed == 1, max_steps=40)
    assert harness.session.turn_id == 0
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    assert harness.session.turn_id == 1
    disclosure = harness.session.history.messages_for_llm()[1]
    assert disclosure.role == "assistant"
    assert disclosure.interrupted is True
    await harness.close()


async def test_bargein_during_a_tool_call(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(
        transcripts=["hello", "never mind", "okay"],
        scripts=[
            [
                TextDelta("Let me look that up for you now."),
                ToolCallEvent(id="c1", name="get_services", args_json="{}"),
                Done({}, "stop"),
            ],
            [TextDelta("All done."), Done({}, "stop")],
        ],
        tools_factory=SlowToolBackend,
    )
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(3, 0)
    await harness.run_until(lambda: bool(harness.tools.calls), max_steps=200)
    assert harness.session.state == "speaking"  # the read-aloud text is still the turn
    await speak_while_speaking(harness, frames=30)
    await harness.run_until(lambda: harness.session.bargeins_confirmed == 1, max_steps=60)
    await harness.run_until(
        lambda: harness.session.turn_task is None or harness.session.turn_task.done(),
        max_steps=40,
    )
    assert harness.session.state == "listening"
    assert harness.session.last_cancel_latency_ms is not None
    assert harness.session.last_cancel_latency_ms <= 100
    assert harness.session.bargeins_confirmed == 1
    await harness.close()


async def test_deadline_confirms_when_speech_has_no_words(make_harness: Callable[..., Any]) -> None:
    """No ASR words at all: 400 ms of continued speech still confirms."""
    harness = make_harness(transcripts=[""], scripts=RESPONSE_SCRIPTS, tts_frame_delay_ms=5.0)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(3, 0)
    await harness.run_until(lambda: bool(frames_for_turn(harness, 1)))
    harness.inject_speech()
    await harness.pump()
    assert harness.session.state == "paused"
    for _ in range(25):  # 500 ms of speech, no words
        harness.inject_speech()
        await harness.pump()
        if harness.session.bargeins_confirmed:
            break
    await harness.run_until(lambda: harness.session.bargeins_confirmed == 1, max_steps=20)
    assert harness.session.bargeins_confirmed == 1
    await harness.close()
