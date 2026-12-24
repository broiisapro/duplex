"""A caller with an emergency always hears the whole emergency text (FR-1.18)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from duplex.agent.prompts import EMERGENCY_TEXT
from duplex.core.types import Done, TextDelta


async def report_an_emergency(make_harness: Callable[..., Any], then: list[str]) -> Any:
    harness = make_harness(
        transcripts=["My chest hurts.", *then],
        scripts=[[TextDelta("Sure, Tuesday works."), Done({}, "stop")]] * len(then),
        tts_frame_delay_ms=5.0,
    )
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    return harness


async def until_heard(harness: Any, samples: int) -> None:
    turn = harness.session.turns_committed
    await harness.run_until(
        lambda: sum(c.played_samples for c in harness.playback.stats(turn)) >= samples
    )


async def assert_text_then_end(harness: Any) -> None:
    try:
        await harness.run_until(lambda: harness.task.done(), max_steps=2000)
        heard = [e.text for e in harness.events_of("agent.text") if e.played]
        assert heard[-1] == EMERGENCY_TEXT
        assert harness.llm.requests == []  # the model never answers an emergency
        assert [e.reason for e in harness.events_of("session.end")] == ["agent_end_call"]
    finally:
        await harness.close()


@pytest.mark.parametrize("samples", [0, 1, 24_000], ids=["before it", "first sound", "after 1 s"])
async def test_a_cut_off_text_is_said_again(make_harness: Callable[..., Any], samples: int) -> None:
    harness = await report_an_emergency(make_harness, ["Yes, please."])
    if samples:
        await until_heard(harness, samples)
    await harness.speak_then_silence(40, 0)
    await assert_text_then_end(harness)
    assert harness.session.turns_committed == 2


async def test_it_is_said_again_every_time(make_harness: Callable[..., Any]) -> None:
    harness = await report_an_emergency(make_harness, ["What?", "Book me for Tuesday."])
    for turn in (2, 3):
        await until_heard(harness, 4_800)
        await harness.speak_then_silence(40, 0)
        await harness.run_until(lambda turn=turn: harness.session.turns_committed == turn)
    await assert_text_then_end(harness)


async def test_a_backchannel_does_not_start_it_over(make_harness: Callable[..., Any]) -> None:
    harness = await report_an_emergency(make_harness, ["mm hm"])
    await until_heard(harness, 4_800)
    await harness.speak_then_silence(20, 0)
    await assert_text_then_end(harness)
    assert harness.session.turns_committed == 1
