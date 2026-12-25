"""A caller who only names a service and a day gets a search, whatever the model would do."""

from __future__ import annotations

import json
from typing import Any

import pytest

from duplex.core.cancel import CancelToken
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolCall, ToolCallEvent
from duplex.llm.mlx_local import MLXLocalProvider
from duplex.models.host import ModelHost
from duplex.tools.registry import tool_specs
from duplex.tools.search_request import search_request

SYSTEM = Message(role="system", content="You are the clinic.")


class ModelAskedError(Exception):
    pass


def no_model() -> Any:
    raise ModelAskedError


async def ask(*messages: Message) -> list[LLMEvent]:
    async with ModelHost[Any]("test-search", no_model) as host:
        stream = MLXLocalProvider(host=host).stream(
            [SYSTEM, *messages], tool_specs(), CancelToken()
        )
        return [event async for event in stream]


def user(said: str) -> Message:
    return Message(role="user", content=said)


def used(name: str, args: dict[str, str], result: dict[str, Any]) -> tuple[Message, Message]:
    call = ToolCall(id="call_1", name=name, args_json=json.dumps(args))
    return (
        Message(role="assistant", content="", tool_calls=(call,)),
        Message(role="tool", content=json.dumps(result), tool_call_id="call_1"),
    )


@pytest.mark.parametrize(
    ("said", "args"),
    [
        (
            "Hi, I'd like to book an initial assessment for next Tuesday afternoon.",
            {"service": "initial_assessment", "day": "next tuesday", "after": "afternoon"},
        ),
        (
            "I'm calling about an initial assessment on Friday.",
            {"service": "initial_assessment", "day": "friday"},
        ),
        (
            "Good morning! Could I get acupuncture on Thursday at half past three, please?",
            {"service": "acupuncture", "day": "thursday", "time": "half past three"},
        ),
        (
            "Book me a follow-up on Friday morning, please.",
            {"service": "follow_up", "day": "friday", "after": "morning"},
        ),
        (
            "Do you have anything free tomorrow in the evening for a therapeutic massage?",
            {"service": "therapeutic_massage", "day": "tomorrow", "after": "evening"},
        ),
        (
            "A follow-up treatment on Wednesday at 10:30, please.",
            {"service": "follow_up", "day": "wednesday", "time": "ten thirty"},
        ),
    ],
)
def test_a_service_and_a_day_are_a_search(said: str, args: dict[str, str]) -> None:
    assert search_request(said) == args


@pytest.mark.parametrize(
    "said",
    [
        # Something is missing or open.
        "I need an initial assessment.",
        "I'd like a massage on Friday.",
        "Do you have anything on Friday?",
        "A sports massage on Friday or Saturday, please.",
        "A sports massage or acupuncture on Friday, please.",
        "I'd like a follow-up on Friday at two or three.",
        "Can I book a follow-up on the tenth?",
        # Something else is said too, which a search would pass over.
        "I'd like a follow-up with Priya on Friday.",
        "I'd like a follow-up on Friday after three.",
        "I'd like a follow-up on Friday for my son.",
        "How much is a follow-up on Friday?",
        "I can't do a follow-up on Friday.",
        "I don't want a follow-up on Friday.",
        "Not a follow-up on Friday, please.",
        "I have chest pain and need an initial assessment on Friday.",
        # About a booking there is already.
        "I have a follow-up on Friday.",
        "Do I have a follow-up on Friday?",
        "Cancel the follow-up on Friday, please.",
        "I'd like to move my follow-up to Friday.",
        "I'm calling about the follow-up on Friday.",
        "I booked a follow-up on Friday.",
        "I missed a follow-up on Friday.",
        "Is there a follow-up for me on Friday?",
        "",
    ],
)
def test_anything_else_is_left_to_the_model(said: str) -> None:
    assert search_request(said) is None


BOOK = "I'd like to book a sports massage on Friday morning."
ARGS = {"service": "sports_massage", "day": "friday", "after": "morning"}


async def test_the_search_starts_without_the_model() -> None:
    call, done = await ask(user(BOOK))
    assert isinstance(call, ToolCallEvent)
    assert (call.id, call.name, json.loads(call.args_json)) == ("call_1", "find_slots", ARGS)
    assert isinstance(done, Done)
    assert done.finish_reason == "tool_calls"


async def test_the_result_is_said_word_for_word_without_the_model() -> None:
    said, done = await ask(user(BOOK), *used("find_slots", ARGS, {"read_out": "I have eight."}))
    assert said == TextDelta(text="I have eight.")
    assert isinstance(done, Done)
    assert done.finish_reason == "stop"


async def test_a_failed_search_is_left_to_the_model() -> None:
    with pytest.raises(ModelAskedError):
        await ask(user(BOOK), *used("find_slots", ARGS, {"error": "clinic_unreachable"}))


async def test_a_question_about_the_clinic_before_it_changes_nothing() -> None:
    asked = used("clinic_faq", {"q": "Is there parking?"}, {"read_out": "Yes."})
    call = (await ask(user("Is there parking?"), *asked, user(BOOK)))[0]
    assert isinstance(call, ToolCallEvent)
    assert (call.id, call.name) == ("call_2", "find_slots")


@pytest.mark.parametrize(
    "earlier",
    [
        (user("I need to move my appointment."),),
        (user("Can you cancel something for me?"),),
        (user("I want to change a booking."),),
        (user(BOOK), *used("find_slots", ARGS, {"read_out": "I have eight."})),
        (user("Yes."), *used("confirm_booking", {"proposal_id": "p"}, {"booking_id": "b"})),
        (user("bk_1"), *used("get_booking", {"booking_id": "bk_1"}, {"booking_id": "bk_1"})),
    ],
)
async def test_later_in_a_booking_the_model_decides(earlier: tuple[Message, ...]) -> None:
    """It may be a move, or an answer to a proposal, and only the model sees that."""
    with pytest.raises(ModelAskedError):
        await ask(*earlier, user("A follow-up on Friday, please."))
