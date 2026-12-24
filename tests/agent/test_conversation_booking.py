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
import pytest

from clinic.app import create_app
from duplex.agent.claims import UNCONFIRMED_CLAIM_TEXT
from duplex.agent.config import SessionConfig
from duplex.agent.prompts import FILLER_TEXT
from duplex.core.cancel import CancelToken
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolCallEvent, ToolSpec
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy, TurnContext
from duplex.tools.registry import TOOL_SPECS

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
    make_harness: Callable[..., Any], caller: Sequence[str], model: Sequence[Step]
) -> Call:
    """Hold the conversation: every caller line waits for the agent's answer."""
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
            await harness.speak_then_silence(20, 0)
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


def test_the_model_can_ask_for_an_exact_time() -> None:
    find_slots = next(spec for spec in TOOL_SPECS if spec.name == "find_slots")
    assert "time" in find_slots.parameters["properties"]
    assert "time" not in find_slots.parameters["required"]


async def test_a_free_time_comes_back_alone() -> None:
    async with clinic() as http:
        found = await ClinicClient("http://clinic", client=http).call(
            "find_slots", {"service": SERVICE, "day": "wednesday", "time": "13:00"}
        )
    assert [slot["start"][11:16] for slot in found["slots"]] == ["13:00"]


async def test_a_taken_time_comes_back_with_at_most_two_nearby() -> None:
    async with clinic() as http:
        found = await ClinicClient("http://clinic", client=http).call(
            "find_slots", {"service": SERVICE, "day": "wednesday", "time": "12:00"}
        )
    # Wednesday has 08:30, 10:30, 13:00 and 14:00 free.
    assert [slot["start"][11:16] for slot in found["slots"]] == ["10:30", "13:00"]
    assert found["requested_time_free"] is False


async def test_a_named_time_is_booked_in_two_turns(make_harness: Callable[..., Any]) -> None:
    done = await converse(
        make_harness,
        [
            "I need an initial assessment, next Wednesday at one o'clock please.",
            "Yes, that's the one. Please book it.",
        ],
        [
            find("wednesday", time="13:00"),
            propose_at("T13:00"),
            read_back("Shall I book it?"),
            confirm_booking,
            say("You're all set for Wednesday at one."),
        ],
    )
    assert "Priya" not in done.said(1)  # the two o'clock slot is hers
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


CANCEL_SUMMARY = (
    "cancel the Initial Assessment with Priya Chandrasekhar on Tuesday, November 3 at 2:00 PM"
)
BOOK_SUMMARY = "an Initial Assessment with Dana Whitfield on Wednesday, November 4 at 1:00 PM"


def decide(kind: str, summary: str, heard: str, answer: str) -> bool:
    """Whether the policy lets the confirm call through."""
    policy = ToolPolicy()
    policy.observe(f"propose_{kind}", {}, {"proposal_id": "prop_1", "summary": summary})
    args = {"proposal_id": "prop_1", "booking_id": "bk_1"}
    context = TurnContext(previous_agent_text_played=heard, last_user_text=answer)
    return policy.check(f"confirm_{kind}", args, context).allowed


@pytest.mark.parametrize(
    "answer",
    [
        "Yes, cancel it please.",
        "Yes, cancel it.",
        "Yes, that's the one. Please cancel it.",
        "Yes, please.",
    ],
)
def test_a_yes_may_repeat_the_cancellation_it_agrees_to(answer: str) -> None:
    assert decide("cancellation", CANCEL_SUMMARY, f"Shall I {CANCEL_SUMMARY}?", answer)


@pytest.mark.parametrize(
    "answer",
    [
        "Cancel it?",
        "Can you cancel it?",
        "Maybe cancel it.",
        "No, don't cancel it.",
        "Yes, but cancel the other one instead.",
        "Cancel that, I'll keep it.",
        "Wait, don't cancel it yet.",
    ],
)
def test_other_answers_never_cancel(answer: str) -> None:
    assert not decide("cancellation", CANCEL_SUMMARY, f"Shall I {CANCEL_SUMMARY}?", answer)


@pytest.mark.parametrize("answer", ["Yes, cancel it please.", "Cancel it.", "Yes, change it."])
def test_asking_to_cancel_never_books(answer: str) -> None:
    assert not decide("booking", BOOK_SUMMARY, f"That's {BOOK_SUMMARY}. Shall I book it?", answer)


def test_a_yes_without_the_read_back_never_cancels() -> None:
    assert not decide("cancellation", CANCEL_SUMMARY, "Shall I?", "Yes, cancel it please.")


# -- carrying on after a tool answers ----------------------------------------


async def test_an_empty_reply_after_a_tool_is_not_silence(
    make_harness: Callable[..., Any],
) -> None:
    done = await converse(make_harness, ["What's free next Tuesday?"], [find("tuesday")])
    assert done.tools == ["find_slots"]
    assert done.said(1).strip()


async def test_a_model_error_after_a_tool_is_not_silence(
    make_harness: Callable[..., Any],
) -> None:
    def fail(_messages: list[Message]) -> list[LLMEvent]:
        raise RuntimeError("the model failed")

    done = await converse(make_harness, ["What's free next Tuesday?"], [find("tuesday"), fail])
    assert done.tools == ["find_slots"]
    assert done.said(1).strip()


async def test_the_tool_limit_does_not_end_in_silence(make_harness: Callable[..., Any]) -> None:
    done = await converse(make_harness, ["What's free next Tuesday?"], [find("tuesday")] * 12)
    assert done.said(1).strip()


async def test_a_booking_that_exists_is_not_denied_later(
    make_harness: Callable[..., Any],
) -> None:
    done = await converse(
        make_harness,
        [
            "I'd like an initial assessment next Tuesday at two o'clock.",
            "Yes, please book that.",
            "Sorry, what time was that again?",
        ],
        [*BOOK_TUESDAY_AT_TWO, say("Your appointment is booked for Tuesday at two.")],
    )
    assert done.held("booked") == ["2026-11-03T14:00"]
    assert UNCONFIRMED_CLAIM_TEXT not in done.said(3)
