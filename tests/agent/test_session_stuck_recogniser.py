"""The recogniser never answers, or fails, at the end of the caller's turn.

The session must not wait for it without a limit: the caller would get silence,
and nobody would notice when they hang up.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from duplex.agent.prompts import EMERGENCY_TEXT, NO_REPLY_TEXT
from duplex.agent.session import FINAL_TRANSCRIPT_TIMEOUT_MS
from duplex.core.types import ASREvent, Done, TextDelta

type Finalize = Callable[[], Awaitable[ASREvent]]

HOURS = [TextDelta("We're open until five."), Done({}, "stop")]


async def stuck() -> ASREvent:
    await asyncio.Event().wait()
    raise AssertionError("never set")


async def broken() -> ASREvent:
    raise RuntimeError("the model is gone")


async def start(harness: Any) -> None:
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")


async def say(harness: Any, recogniser: Finalize | None = None) -> None:
    """One caller turn, during which ``recogniser`` stands in for ``finalize``."""
    stream = harness.session._asr_stream
    works = stream.finalize
    if recogniser is not None:
        stream.finalize = recogniser
    heard = harness.session.turns_committed
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.session.turns_committed == heard + 1, max_steps=600)
    stream.finalize = works
    await harness.run_until(lambda: harness.session.state in ("listening", "ended"), max_steps=2000)


def answers(harness: Any) -> list[tuple[int, str]]:
    return [(e.turn_id, e.text) for e in harness.events_of("agent.text") if e.played and e.turn_id]


@pytest.mark.parametrize("recogniser", [stuck, broken])
async def test_the_caller_is_asked_again_and_the_call_goes_on(
    make_harness: Callable[..., Any], recogniser: Finalize
) -> None:
    harness = make_harness(transcripts=["when are you open"], scripts=[HOURS])
    try:
        await start(harness)
        await say(harness, recogniser)
        assert harness.llm.requests == []  # nothing to answer yet
        await say(harness)
        assert " ".join(text for turn, text in answers(harness) if turn == 1) == NO_REPLY_TEXT
        assert answers(harness)[-1] == (2, "We're open until five.")
        assert len(harness.llm.requests) == 1
    finally:
        await harness.close()


async def test_a_slow_final_is_still_used(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(transcripts=["when are you open"], scripts=[HOURS])
    try:
        await start(harness)
        works: Finalize = harness.session._asr_stream.finalize

        async def slow() -> ASREvent:
            await harness.clock.sleep(FINAL_TRANSCRIPT_TIMEOUT_MS / 1000 - 0.5)
            return await works()

        await say(harness, slow)
        assert answers(harness) == [(1, "We're open until five.")]
    finally:
        await harness.close()


async def test_an_emergency_is_not_forgotten(make_harness: Callable[..., Any]) -> None:
    """The emergency text was cut off, then the recogniser hangs."""
    harness = make_harness(transcripts=["my father has chest pain"])
    try:
        await start(harness)
        harness.session._emergency = True
        await say(harness, stuck)
        assert [text for _turn, text in answers(harness)] == [EMERGENCY_TEXT]
    finally:
        await harness.close()


async def test_closing_does_not_wait_for_it(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(transcripts=["hello"])
    await start(harness)
    harness.session._asr_stream.finalize = stuck
    await harness.speak_then_silence(20, 60)
    assert harness.session.turns_committed == 0  # waiting
    before = harness.clock.now_ns()
    await harness.close()
    assert (harness.clock.now_ns() - before) / 1e6 < FINAL_TRANSCRIPT_TIMEOUT_MS / 2
    assert answers(harness) == []
    assert not [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]


async def test_speech_over_the_agent_that_is_no_turn(make_harness: Callable[..., Any]) -> None:
    """Throwing away a "yeah" must not hold the call up either."""
    harness = make_harness(transcripts=["when are you open"], scripts=[HOURS])
    try:
        await start(harness)
        for recogniser in (stuck, broken):
            harness.session._asr_stream.finalize = recogniser
            waiting = asyncio.ensure_future(harness.session._discard_transcript())
            await harness.run_until(waiting.done, max_steps=600)
            assert waiting.exception() is None
    finally:
        await harness.close()
