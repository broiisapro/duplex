"""Whole conversations with a scripted model, the real clinic and the real policy.

The model is a list of steps, one per request. A step reads the tool results in
the message history the way a real model would, so slot ids, proposal ids and
booking references are always the clinic's own. What these tests judge is
everything around the model: the tools, the confirmation policy, the claim
guard and what the caller hears.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from datetime import date
from typing import Any

import httpx

from clinic.app import create_app
from duplex.agent.config import SessionConfig
from duplex.agent.prompts import FILLER_TEXT
from duplex.core.cancel import CancelToken
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolCallEvent, ToolSpec
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy

TODAY = date(2026, 11, 2)  # a Monday
SERVICE = "initial_assessment"

type Step = Callable[[list[Message]], list[LLMEvent]]


class SteppedModel:
    """One step per request; running out of steps is an empty reply."""

    name = "stepped"

    def __init__(self, steps: Sequence[Step]) -> None:
        self._steps = list(steps)
        self.requests = 0

    def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        step = self._steps[self.requests] if self.requests < len(self._steps) else None
        self.requests += 1
        return self._events(step(messages) if step is not None else [])

    async def _events(self, events: list[LLMEvent]) -> AsyncIterator[LLMEvent]:
        for event in events:
            yield event
        called = any(isinstance(event, ToolCallEvent) for event in events)
        yield Done({}, "tool_calls" if called else "stop")


def results(messages: list[Message]) -> list[dict[str, Any]]:
    """Every JSON tool result so far, newest first."""
    parsed = [json.loads(m.content) for m in reversed(messages) if m.role == "tool"]
    return [item for item in parsed if isinstance(item, dict)]


def newest(messages: list[Message], key: str, prefix: str = "") -> str:
    """The newest value of ``key`` in the tool results."""
    for item in results(messages):
        value = item.get(key)
        if isinstance(value, str) and value.startswith(prefix):
            return value
    raise AssertionError(f"no tool result has {key!r}: {results(messages)}")


def call(name: str, **args: str) -> ToolCallEvent:
    return ToolCallEvent(id=f"call-{name}", name=name, args_json=json.dumps(args))


def say(text: str) -> Step:
    return lambda _messages: [TextDelta(text)]


def read_back(question: str) -> Step:
    return lambda messages: [TextDelta(f"That's {newest(messages, 'summary')}. {question}")]


def find(day: str, **extra: str) -> Step:
    return lambda _messages: [call("find_slots", service=SERVICE, day=day, **extra)]


def propose_at(start: str) -> Step:
    """Propose the free slot whose start time ends in ``start`` (``T13:00``)."""

    def step(messages: list[Message]) -> list[LLMEvent]:
        for item in results(messages):
            for slot in item.get("slots", []):
                if start in slot["start"]:
                    return [call("propose_booking", service=SERVICE, slot_id=slot["id"])]
        raise AssertionError(f"no slot at {start}: {results(messages)}")

    return step


def confirm_booking(messages: list[Message]) -> list[LLMEvent]:
    return [call("confirm_booking", proposal_id=newest(messages, "proposal_id"))]


def propose_cancellation(messages: list[Message]) -> list[LLMEvent]:
    return [call("propose_cancellation", booking_id=newest(messages, "booking_id", "bk_"))]


def confirm_cancellation(messages: list[Message]) -> list[LLMEvent]:
    return [
        call(
            "confirm_cancellation",
            booking_id=newest(messages, "booking_id", "bk_"),
            proposal_id=newest(messages, "proposal_id"),
        )
    ]


BOOK_TUESDAY_AT_TWO: tuple[Step, ...] = (
    find("tuesday"),
    propose_at("T14:00"),
    read_back("Shall I book it?"),
    confirm_booking,
    say("You're all set for Tuesday at two."),
)


class Call:
    """A finished conversation: what was said and what the clinic now holds."""

    def __init__(self, harness: Any, bookings: list[dict[str, Any]], before: set[str]) -> None:
        self.harness = harness
        self.bookings = [item for item in bookings if item["booking_id"] not in before]

    @property
    def tools(self) -> list[str]:
        return [event.name for event in self.harness.events_of("tool.call")]

    @property
    def guardrails(self) -> list[str]:
        return [event.kind for event in self.harness.events_of("guardrail")]

    def said(self, turn: int) -> str:
        """What the agent said in caller turn ``turn``, without the filler."""
        return " ".join(
            event.text
            for event in self.harness.events_of("agent.text")
            if event.turn_id == turn and event.text != FILLER_TEXT
        )

    def held(self, status: str) -> list[str]:
        """Start times of the call's own bookings with ``status``."""
        return [b["slot"]["start"][:16] for b in self.bookings if b["status"] == status]


@asynccontextmanager
async def clinic() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(seed=1234, today=TODAY, admin=True)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://clinic") as http:
        yield http


async def converse(
    make_harness: Callable[..., Any],
    caller: Sequence[str],
    model: Sequence[Step],
    *,
    cut_off: frozenset[int] = frozenset(),
) -> Call:
    """Hold the conversation: every caller line waits for the agent's answer.

    In the turns of ``cut_off`` the caller speaks again at the agent's first sound.
    """
    async with clinic() as http:
        before = {b["booking_id"] for b in (await http.get("/admin/state")).json()["bookings"]}
        harness = make_harness(
            transcripts=caller,
            provider_wrapper=lambda _inner, _clock: SteppedModel(model),
            tools=ClinicClient("http://clinic", client=http),
            policy=ToolPolicy(),
            config=SessionConfig(today_iso=TODAY.isoformat(), session_id="conversation"),
        )
        await harness.start()
        await harness.run_until(lambda: harness.session.state == "listening")
        for turn in range(1, len(caller) + 1):
            await harness.speak_then_silence(35 if turn - 1 in cut_off else 20, 0)
            if turn in cut_off:
                await harness.run_until(
                    lambda turn=turn: any(c.played_samples for c in harness.playback.stats(turn)),
                    max_steps=2000,
                )
                continue
            await harness.run_until(
                lambda turn=turn: (
                    harness.session.turns_committed == turn and harness.session.state == "listening"
                ),
                max_steps=2000,
            )
        bookings = (await http.get("/admin/state")).json()["bookings"]
        await harness.close()
    return Call(harness, bookings, before)


# -- booking the time the caller asked for -----------------------------------


async def test_a_named_time_is_booked_in_two_turns(make_harness: Callable[..., Any]) -> None:
    done = await converse(
        make_harness,
        [
            "I need an initial assessment, next Wednesday at one o'clock please.",
            "Yes, that's the one. Please book it.",
        ],
        [
            find("wednesday", time="13:00"),
            read_back("Shall I book it?"),
            confirm_booking,
            say("You're all set for Wednesday at one."),
        ],
    )
    assert "Priya" not in done.said(1)  # the two o'clock slot is hers
    assert done.held("booked") == ["2026-11-04T13:00"]
    assert done.guardrails == []


async def test_a_taken_time_gets_two_offers_and_books_the_chosen_one(
    make_harness: Callable[..., Any],
) -> None:
    def offer(messages: list[Message]) -> list[LLMEvent]:
        found = results(messages)[0]
        assert found["requested_time_free"] is False
        hours = [slot["start"][11:16] for slot in found["slots"]]
        return [TextDelta(f"Twelve isn't free. I have {hours[0]} or {hours[1]}. Which one?")]

    done = await converse(
        make_harness,
        ["An initial assessment on Wednesday at noon, please.", "One o'clock.", "Yes, please."],
        [
            find("wednesday", time="12:00"),
            offer,
            propose_at("T13:00"),
            read_back("Shall I book it?"),
            confirm_booking,
            say("You're all set for Wednesday at one."),
        ],
    )
    assert "10:30 or 13:00" in done.said(1)
    assert done.held("booked") == ["2026-11-04T13:00"]
    assert done.guardrails == []


# -- cancelling and moving ---------------------------------------------------


async def test_a_booking_made_in_the_call_can_be_cancelled(
    make_harness: Callable[..., Any],
) -> None:
    done = await converse(
        make_harness,
        [
            "I'd like an initial assessment next Tuesday at two o'clock.",
            "Yes, please book that.",
            "Actually, I need to cancel that. Can you cancel it?",
            "Yes, cancel it please.",
        ],
        [
            *BOOK_TUESDAY_AT_TWO,
            propose_cancellation,
            read_back("Shall I go ahead?"),
            confirm_cancellation,
            say("It's cancelled."),
        ],
    )
    assert done.held("cancelled") == ["2026-11-03T14:00"]
    assert done.held("booked") == []
    assert done.said(4) == "It's cancelled."
    assert done.guardrails == []


async def test_a_booking_made_in_the_call_can_be_moved(make_harness: Callable[..., Any]) -> None:
    def propose_both(messages: list[Message]) -> list[LLMEvent]:
        return [*propose_at("T13:00")(messages), *propose_cancellation(messages)]

    def read_both(messages: list[Message]) -> list[LLMEvent]:
        old, new = [item["summary"] for item in results(messages) if "summary" in item][:2]
        return [TextDelta(f"I'd book {new}. I'd also {old}. Shall I go ahead?")]

    def confirm_both(messages: list[Message]) -> list[LLMEvent]:
        old, new = [i["proposal_id"] for i in results(messages) if "proposal_id" in i][:2]
        reference = newest(messages, "booking_id", "bk_")
        return [
            call("confirm_booking", proposal_id=new),
            call("confirm_cancellation", booking_id=reference, proposal_id=old),
        ]

    done = await converse(
        make_harness,
        [
            "I'd like an initial assessment next Tuesday at two o'clock.",
            "Yes, please book that.",
            "Actually, I need to move it to Wednesday at one. Can you change it?",
            "Yes, that's right. Please move it.",
        ],
        [
            *BOOK_TUESDAY_AT_TWO,
            find("wednesday"),
            propose_both,
            read_both,
            confirm_both,
            say("It's moved to Wednesday at one."),
        ],
    )
    assert done.held("booked") == ["2026-11-04T13:00"]
    assert done.held("cancelled") == ["2026-11-03T14:00"]
    assert done.guardrails == []


# -- agreeing by naming the time ---------------------------------------------

ASK_FOR_TUESDAY = "I'd like an initial assessment next Tuesday at two o'clock."


async def test_naming_the_time_that_was_read_back_books_it(
    make_harness: Callable[..., Any],
) -> None:
    done = await converse(
        make_harness, [ASK_FOR_TUESDAY, "Tuesday at two works."], BOOK_TUESDAY_AT_TWO
    )
    assert done.held("booked") == ["2026-11-03T14:00"]
    assert done.guardrails == []


async def test_a_no_right_after_agreeing_is_heard_and_can_undo_the_booking(
    make_harness: Callable[..., Any],
) -> None:
    """The booking may have run in the caller's pause. The model must know both."""

    def offer_to_cancel(messages: list[Message]) -> list[LLMEvent]:
        assert messages[-1].content == "No, wait."
        assert newest(messages, "booking_id", "bk_")
        return propose_cancellation(messages)

    done = await converse(
        make_harness,
        [ASK_FOR_TUESDAY, "Tuesday at two works.", "No, wait.", "Yes, cancel it please."],
        [
            *BOOK_TUESDAY_AT_TWO,
            offer_to_cancel,
            read_back("Shall I cancel it?"),
            confirm_cancellation,
            say("It's cancelled."),
        ],
        cut_off=frozenset({2}),
    )
    assert done.held("booked") == []
    assert done.held("cancelled") == ["2026-11-03T14:00"]


async def test_a_no_right_after_agreeing_cancels_nothing_by_itself(
    make_harness: Callable[..., Any],
) -> None:
    done = await converse(
        make_harness,
        [ASK_FOR_TUESDAY, "Tuesday at two works.", "No, wait.", "Leave it, that's fine."],
        [
            *BOOK_TUESDAY_AT_TWO,
            propose_cancellation,
            read_back("Shall I cancel it?"),
            confirm_cancellation,
            say("Your booking stands."),
        ],
        cut_off=frozenset({2}),
    )
    assert done.held("booked") == ["2026-11-03T14:00"]


async def test_naming_the_time_after_another_sound_books_nothing(
    make_harness: Callable[..., Any],
) -> None:
    """The caller heard "One moment" last, so the time answers that."""
    done = await converse(
        make_harness,
        [ASK_FOR_TUESDAY, "Hmm.", "Tuesday at two works."],
        [*BOOK_TUESDAY_AT_TWO[:3], find("tuesday"), confirm_booking, say("One moment.")],
        cut_off=frozenset({2}),
    )
    assert done.held("booked") == []
    assert done.guardrails == ["blocked"]
