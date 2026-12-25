"""A reference that the caller read out is looked up, whatever the model would do."""

from __future__ import annotations

import json
from typing import Any

import pytest

from duplex.core.types import Message, ToolCall
from duplex.llm.lookup import clinic_lookup
from duplex.tools.registry import tool_specs

REFERENCE = "The reference is B K underscore seed zero zero zero one."
CANCEL = "I need to cancel my appointment."
BOOKED = {"booking_id": "bk_seed_0001", "status": "booked"}


def user(said: str) -> Message:
    return Message(role="user", content=said)


def agent(said: str) -> Message:
    return Message(role="assistant", content=said)


def used(name: str, args: dict[str, str], result: dict[str, Any]) -> tuple[Message, Message]:
    call = ToolCall(id="call_1", name=name, args_json=json.dumps(args))
    return (
        Message(role="assistant", content="", tool_calls=(call,)),
        Message(role="tool", content=json.dumps(result), tool_call_id="call_1"),
    )


def found(result: dict[str, Any] = BOOKED) -> tuple[Message, Message]:
    return used("get_booking", {"booking_id": "bk_seed_0001"}, result)


def next_call(*messages: Message) -> tuple[str, dict[str, str]] | None:
    system = Message(role="system", content="You are the clinic.")
    call = clinic_lookup([system, *messages], tool_specs(), call_id="call_2")
    return None if call is None else (call.name, json.loads(call.args_json))


@pytest.mark.parametrize(
    "said", [REFERENCE, "La référence est B K tiret bas seed zéro zéro zéro un."]
)
def test_a_reference_is_looked_up(said: str) -> None:
    wanted = ("get_booking", {"booking_id": "bk_seed_0001"})
    assert next_call(user(said)) == wanted
    assert next_call(user(CANCEL), agent("What's the reference?"), user(said)) == wanted


def test_the_same_reference_is_not_looked_up_twice() -> None:
    assert next_call(user(REFERENCE), *found(), agent("I found it."), user(REFERENCE)) is None


@pytest.mark.parametrize(
    "before",
    [
        [user(f"{CANCEL} {REFERENCE}")],
        [user(CANCEL), agent("What's the reference?"), user(REFERENCE)],
        [user("Je dois annuler mon rendez-vous."), user("B K seed zéro zéro zéro un.")],
        [user(REFERENCE), *found(), agent("I found it."), user(CANCEL)],
    ],
)
def test_a_booking_that_shall_be_cancelled_gets_its_proposal(before: list[Message]) -> None:
    """A proposal cancels nothing. Without one, the caller's yes would confirm nothing."""
    assert next_call(*before, *found()) == (
        "propose_cancellation",
        {"booking_id": "bk_seed_0001"},
    )


@pytest.mark.parametrize(
    "before",
    [
        [user(REFERENCE)],
        [user("I need to change an existing booking."), user(REFERENCE)],
        [user(CANCEL), agent("What's the reference?"), user(f"Don't cancel it. {REFERENCE}")],
        [user(CANCEL), agent("Which one?"), user(f"I'd rather move it. {REFERENCE}")],
        [user(CANCEL), agent("Why?"), user("When is it?"), agent("Which one?"), user(REFERENCE)],
    ],
)
def test_anything_else_is_left_to_the_model(before: list[Message]) -> None:
    assert next_call(*before, *found()) is None


@pytest.mark.parametrize(
    "result",
    [
        {"error": "unknown_booking", "message": "no booking"},
        {**BOOKED, "status": "cancelled"},
        {},
    ],
)
def test_only_a_booking_that_stands_gets_a_proposal(result: dict[str, Any]) -> None:
    assert next_call(user(f"{CANCEL} {REFERENCE}"), *found(result)) is None


def test_a_proposal_is_made_once() -> None:
    proposed = used("propose_cancellation", {"booking_id": "bk_seed_0001"}, {"proposal_id": "p"})
    assert next_call(user(f"{CANCEL} {REFERENCE}"), *found(), *proposed) is None
    assert next_call(user(CANCEL), *found(), *proposed, *found()) is None


def test_tools_that_are_not_there_are_not_called() -> None:
    assert clinic_lookup([user(REFERENCE)], [], call_id="call_1") is None
    assert clinic_lookup([user(CANCEL), *found()], [], call_id="call_1") is None
