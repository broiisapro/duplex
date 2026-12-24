"""The caller speaks while the clinic is still answering a confirm.

The clinic may have made the change already. So the session doesn't give up on
a confirm it has sent: the next answer waits for the result, and the model never
says "I won't book it" about an appointment that stands.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from agent.test_conversation_booking import (
    BOOK_TUESDAY_AT_TWO,
    TODAY,
    Step,
    SteppedModel,
    clinic,
    confirm_booking,
    find,
    say,
)
from duplex.agent.claims import UNCONFIRMED_CLAIM_TEXT
from duplex.agent.config import SessionConfig
from duplex.agent.prompts import FILLER_TEXT
from duplex.core.clock import Clock
from duplex.core.types import LLMEvent, Message, TextDelta, ToolError
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy

ASK = "I'd like an initial assessment next Tuesday at two o'clock."
CUT_OFF = "[interrupted before the result was ready]"
UP_TO_THE_CONFIRM = BOOK_TUESDAY_AT_TWO[:4]


class SlowAnswer:
    """The clinic does the work at once, but the answer to ``slow`` takes a while."""

    def __init__(
        self, inner: ClinicClient, clock: Clock, slow: str, seconds: float, error: ToolError | None
    ) -> None:
        self._inner, self._clock = inner, clock
        self._slow, self._seconds, self._error = slow, seconds, error
        self.waiting = 0
        self.gave_up = 0

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        result = await self._inner.call(name, args)
        if name == self._slow:
            self.waiting += 1
            try:
                await self._clock.sleep(self._seconds)
            except asyncio.CancelledError:
                self.gave_up += 1
                raise
            finally:
                self.waiting -= 1
            if self._error is not None:
                raise self._error
        return result


class Told:
    """A model step that keeps what the model was told, then says ``text``."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.messages: list[Message] = []

    def __call__(self, messages: list[Message]) -> list[LLMEvent]:
        self.messages = list(messages)
        return [TextDelta(self.text)]

    @property
    def last_result(self) -> str:
        return [m.content for m in self.messages if m.role == "tool"][-1]


async def speak_into(
    make_harness: Callable[..., Any],
    lines: Sequence[str],
    model: Sequence[Step],
    *,
    slow: str = "confirm_booking",
    seconds: float = 3.0,
    error: ToolError | None = None,
    hang_up: bool = False,
) -> tuple[Any, SlowAnswer, list[str]]:
    """Say every line but the last while the clinic is still answering ``slow``."""
    async with clinic() as http:
        known = {b["booking_id"] for b in (await http.get("/admin/state")).json()["bookings"]}
        harness = make_harness(
            transcripts=lines,
            provider_wrapper=lambda _inner, _clock: SteppedModel(model),
            tools=ClinicClient("http://clinic", client=http),
            policy=ToolPolicy(),
            config=SessionConfig(today_iso=TODAY.isoformat(), session_id="late"),
        )
        session = harness.session
        tools = SlowAnswer(session._tools, harness.clock, slow, seconds, error)
        session._tools = tools
        try:
            await harness.start()
            await harness.run_until(lambda: session.state == "listening")
            for turn in range(1, len(lines) + 1):
                await harness.speak_then_silence(35, 0)
                await harness.run_until(lambda turn=turn: session.turns_committed == turn)
                await harness.run_until(
                    lambda: tools.waiting or session.state == "listening", max_steps=2000
                )
            if not hang_up:
                await harness.run_until(lambda: session.state == "listening", max_steps=2000)
            bookings = (await http.get("/admin/state")).json()["bookings"]
        finally:
            await harness.close()
    return harness, tools, [b["status"] for b in bookings if b["booking_id"] not in known]


def spoken(harness: Any) -> list[str]:
    return [event.text for event in harness.events_of("agent.text") if event.played]


@pytest.mark.parametrize("yes", ["Yes, please.", "Tuesday at two works."])
async def test_the_model_learns_that_the_booking_was_made(
    make_harness: Callable[..., Any], yes: str
) -> None:
    told = Told("That one is already booked. Shall I cancel it?")
    harness, tools, held = await speak_into(
        make_harness, [ASK, yes, "No, wait."], [*UP_TO_THE_CONFIRM, told]
    )
    assert held == ["booked"]
    assert tools.gave_up == 0
    assert told.messages[-1].content == "No, wait."
    assert "You're booked with" in told.last_result
    assert CUT_OFF not in repr(told.messages)
    # No silence while it waits, and the answer comes after the wait.
    assert spoken(harness)[-3:] == [
        FILLER_TEXT,
        "That one is already booked.",
        "Shall I cancel it?",
    ]
    results = [e for e in harness.events_of("tool.result") if e.name == "confirm_booking"]
    assert [(e.turn_id, e.ok) for e in results] == [(2, True)]


async def test_the_booking_may_be_announced_in_the_next_turn(
    make_harness: Callable[..., Any],
) -> None:
    """ "Yes." … "Please." The claim guard knows about the late result."""
    harness, _tools, held = await speak_into(
        make_harness, [ASK, "Yes.", "Please."], [*UP_TO_THE_CONFIRM, say("You're all set.")]
    )
    assert held == ["booked"]
    assert spoken(harness)[-1] == "You're all set."
    assert UNCONFIRMED_CLAIM_TEXT not in spoken(harness)


async def test_a_result_that_came_in_the_meantime_needs_no_filler(
    make_harness: Callable[..., Any],
) -> None:
    told = Told("It's already booked.")
    harness, tools, _held = await speak_into(
        make_harness, [ASK, "Yes, please.", "No, wait."], [*UP_TO_THE_CONFIRM, told], seconds=0.9
    )
    assert tools.gave_up == 0
    assert "You're booked with" in told.last_result
    third_turn = [e.text for e in harness.events_of("agent.text") if e.turn_id == 3]
    assert third_turn == ["It's already booked."]


async def test_the_result_survives_a_second_interruption(
    make_harness: Callable[..., Any],
) -> None:
    told = Told("It's already booked.")
    _harness, tools, held = await speak_into(
        make_harness,
        [ASK, "Yes, please.", "No, wait.", "Hello?"],
        [*UP_TO_THE_CONFIRM, told],
        seconds=6.0,
    )
    assert held == ["booked"]
    assert tools.gave_up == 0
    assert told.messages[-1].content == "Hello?"
    assert "You're booked with" in told.last_result


async def test_a_late_failure_is_told_too(make_harness: Callable[..., Any]) -> None:
    told = Told("That time was just taken.")
    harness, _tools, _held = await speak_into(
        make_harness,
        [ASK, "Yes, please.", "Hello?"],
        [*UP_TO_THE_CONFIRM, told],
        error=ToolError("slot_taken", "That slot was just taken."),
    )
    assert "slot_taken" in told.last_result
    assert [e.ok for e in harness.events_of("tool.result")][-1] is False


async def test_a_search_is_still_cut_off(make_harness: Callable[..., Any]) -> None:
    told = Told("Which day, then?")
    _harness, tools, _held = await speak_into(
        make_harness, [ASK, "No, wait."], [find("tuesday"), told], slow="find_slots"
    )
    assert tools.gave_up == 1
    assert told.last_result == CUT_OFF


@pytest.mark.parametrize("lines", [[ASK, "Yes."], [ASK, "Yes.", "Please."]])
async def test_hanging_up_leaves_nothing_running(
    make_harness: Callable[..., Any], lines: list[str]
) -> None:
    before = asyncio.all_tasks()
    _harness, tools, _held = await speak_into(
        make_harness, lines, [*UP_TO_THE_CONFIRM, confirm_booking], seconds=60.0, hang_up=True
    )
    assert tools.waiting == 0
    assert asyncio.all_tasks() == before
