"""PRD §12: opening and closing sessions leaks nothing.

``test_no_tasks_leak_after_close`` opens and closes 50 sessions (several with
an LLM stream and TTS synthesis still in flight) and asserts
``asyncio.all_tasks()`` returns to its baseline and that teardown completes
within the configured 2 s on the session clock.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from duplex.core.types import Done, TextDelta

LONG_SCRIPT = [
    [
        TextDelta("Let me check that for you right now, please hold on. "),
        TextDelta("I have a few options that could work well."),
        Done({}, "stop"),
    ]
]


async def test_no_tasks_leak_after_close(make_harness: Callable[..., Any]) -> None:
    baseline = asyncio.all_tasks()
    for index in range(50):
        harness = make_harness(
            transcripts=[f"hello {index}"],
            scripts=LONG_SCRIPT,
            token_delay_ms=50.0,
            tts_frame_delay_ms=5.0,
        )
        await harness.start()
        await harness.run_until(lambda h=harness: h.session.state == "listening")
        if index % 5 == 0:
            # Leave the LLM stream and the first TTS frames mid-flight.
            await harness.speak_then_silence(3, 12)
            closed_at = harness.clock.now_ns()
            await harness.close()
            elapsed_ms = (harness.clock.now_ns() - closed_at) / 1_000_000
            assert elapsed_ms <= 2000, f"teardown took {elapsed_ms} ms"
        else:
            await harness.close()
        assert harness.task is not None
    assert harness.task.done()

    current = asyncio.current_task()
    leftovers = {task for task in asyncio.all_tasks() - baseline if task is not current}
    assert not leftovers, f"leaked tasks: {leftovers}"


async def test_teardown_cancels_a_mid_flight_turn_on_the_clock(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(
        transcripts=["hello"],
        scripts=LONG_SCRIPT,
        token_delay_ms=20.0,
        tts_frame_delay_ms=5.0,
    )
    await harness.start()
    await harness.run_until(lambda h=harness: h.session.state == "listening")
    await harness.speak_then_silence(3, 12)
    assert harness.session.turns_committed == 1
    assert not harness.playback.idle
    await harness.close()
    assert harness.task is not None
    assert harness.task.done()
    assert harness.session.state == "listening"
