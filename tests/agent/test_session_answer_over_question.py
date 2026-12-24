"""A short yes over the last moments of the agent's question is an answer.

"Sure" and "mm-hm" usually mean "go on", so the agent does, and they become no
turn. Said while "Shall I book it?" is just ending, they answer the question,
and dropping them would leave both sides waiting for each other.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from agent.test_conversation_booking import (
    BOOK_TUESDAY_AT_TWO,
    TODAY,
    Step,
    SteppedModel,
    clinic,
    newest,
    say,
)
from duplex.agent.config import SessionConfig
from duplex.core.cancel import CancelToken
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolSpec
from duplex.testing.fakes import FAKE_TTS_MS_PER_WORD
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy

LONG_QUESTION = " ".join(["word"] * 40) + " shall I book it?"
SECOND = [TextDelta("Second answer."), Done({}, "stop")]


def left_ms(harness: Any, turn: int) -> float:
    """How much of the turn's audio the caller hasn't heard yet.

    Counted from the words, because playback holds little of a coming sentence.
    """
    stats = harness.playback.stats(turn)
    total = sum(len(c.text.split()) for c in stats) * FAKE_TTS_MS_PER_WORD
    return float(total - sum(c.played_samples for c in stats) / 24)


async def until_left(harness: Any, turn: int, low: float, high: float) -> None:
    await harness.run_until(
        lambda: (
            harness.session.state == "speaking"
            and harness.playback.stats(turn) != []
            and low <= left_ms(harness, turn) <= high
        ),
        max_steps=3000,
    )


async def say_over(
    make_harness: Callable[..., Any], reply: str, words: str, *, low: float, high: float
) -> tuple[int, int]:
    """Say ``words`` over ``reply``; return committed turns and interruptions."""
    harness = make_harness(
        transcripts=["hello", words, "next"],
        scripts=[[TextDelta(reply), Done({}, "stop")], SECOND],
        tts_frame_delay_ms=0.0,
    )
    try:
        await harness.start()
        await harness.run_until(lambda: harness.session.state == "listening")
        await harness.speak_then_silence(3, 0)
        await harness.run_until(lambda: harness.session.turns_committed == 1)
        await until_left(harness, 1, low, high)
        await harness.speak_then_silence(25, 60)
        await harness.run_until(lambda: harness.session.state == "listening", max_steps=3000)
        return harness.session.turns_committed, harness.session.bargeins_confirmed
    finally:
        await harness.close()


@pytest.mark.parametrize("words", ["sure", "yeah", "okay", "mm hm"])
async def test_a_short_answer_over_the_end_of_a_question_is_a_turn(
    make_harness: Callable[..., Any], words: str
) -> None:
    assert await say_over(make_harness, LONG_QUESTION, words, low=100, high=600) == (2, 1)


@pytest.mark.parametrize("words", ["sure", "mm hm"])
@pytest.mark.parametrize(
    ("reply", "low", "high"),
    [
        (LONG_QUESTION, 1_300, 1_700),  # the question has begun, but isn't ending
        (LONG_QUESTION.replace("?", "."), 100, 600),  # at the end, but no question
    ],
    ids=["in the middle", "no question"],
)
async def test_elsewhere_the_agent_just_goes_on(
    make_harness: Callable[..., Any], words: str, reply: str, low: float, high: float
) -> None:
    assert await say_over(make_harness, reply, words, low=low, high=high) == (1, 0)


async def test_a_noise_over_the_end_of_a_question_is_no_answer(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(
        transcripts=["hello", ""],
        scripts=[[TextDelta(LONG_QUESTION), Done({}, "stop")], SECOND],
        tts_frame_delay_ms=0.0,
    )
    try:
        await harness.start()
        await harness.run_until(lambda: harness.session.state == "listening")
        await harness.speak_then_silence(3, 0)
        await harness.run_until(lambda: harness.session.turns_committed == 1)
        await until_left(harness, 1, 100, 600)
        await harness.speak_then_silence(10, 60)
        assert harness.session.turns_committed == 1
        assert harness.session.false_pauses == 1
    finally:
        await harness.close()


class StillTalking:
    """A model that asks something and hasn't finished its reply."""

    name = "still-talking"

    def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        return self._events()

    async def _events(self) -> AsyncIterator[LLMEvent]:
        yield TextDelta(LONG_QUESTION + " ")
        await asyncio.sleep(0)
        await asyncio.Event().wait()


async def test_a_question_that_is_not_the_end_of_the_reply(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(
        transcripts=["hello", "sure"],
        provider_wrapper=lambda _inner, _clock: StillTalking(),
        tts_frame_delay_ms=0.0,
    )
    try:
        await harness.start()
        await harness.run_until(lambda: harness.session.state == "listening")
        await harness.speak_then_silence(3, 0)
        await harness.run_until(lambda: harness.session.turns_committed == 1)
        await until_left(harness, 1, 100, 600)
        await harness.speak_then_silence(25, 60)
        assert harness.session.bargeins_confirmed == 0
        assert harness.session.turns_committed == 1
    finally:
        await harness.close()


def one_question(messages: list[Message]) -> list[LLMEvent]:
    return [TextDelta(f"Shall I book {newest(messages, 'summary')}?")]


@pytest.mark.parametrize(
    ("read_back", "booked"),
    [(BOOK_TUESDAY_AT_TWO[2], ["2026-11-03T14:00"]), (one_question, [])],
    ids=["summary heard in full", "summary cut off"],
)
@pytest.mark.parametrize("words", ["Sure.", "Yeah."])
async def test_it_books_only_after_a_full_read_back(
    make_harness: Callable[..., Any], words: str, read_back: Step, booked: list[str]
) -> None:
    find, propose, _, confirm, done = BOOK_TUESDAY_AT_TWO
    async with clinic() as http:
        before = {b["booking_id"] for b in (await http.get("/admin/state")).json()["bookings"]}
        harness = make_harness(
            transcripts=["An initial assessment next Tuesday at two o'clock.", words],
            provider_wrapper=lambda _inner, _clock: SteppedModel(
                [find, propose, read_back, confirm, done if booked else say("Shall I book it?")]
            ),
            tools=ClinicClient("http://clinic", client=http),
            policy=ToolPolicy(),
            config=SessionConfig(today_iso=TODAY.isoformat(), session_id="overlap"),
        )
        try:
            await harness.start()
            await harness.run_until(lambda: harness.session.state == "listening")
            await harness.speak_then_silence(20, 0)
            await harness.run_until(
                lambda: "Shall I book" in harness.session.history.current_text(), max_steps=2000
            )
            await until_left(harness, 1, 100, 200)  # in the last sentence
            await harness.speak_then_silence(25, 0)
            await harness.run_until(lambda: harness.session.turns_committed == 2)
            await harness.run_until(
                lambda: harness.session.turn_task is None or harness.session.turn_task.done(),
                max_steps=2000,
            )
            bookings = (await http.get("/admin/state")).json()["bookings"]
            said = [e.text for e in harness.events_of("agent.text") if e.turn_id == 2 and e.played]
        finally:
            await harness.close()
    held = [b["slot"]["start"][:16] for b in bookings if b["booking_id"] not in before]
    assert held == booked
    assert said  # never silence
