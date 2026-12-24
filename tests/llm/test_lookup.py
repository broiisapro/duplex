"""The clinic's facts come from the clinic, and not from the model."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from duplex.core.cancel import CancelToken
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolCall, ToolCallEvent
from duplex.llm.lookup import clinic_answer, clinic_lookup
from duplex.llm.mlx_local import MLXLocalProvider
from duplex.models.host import ModelHost
from duplex.tools.registry import tool_specs

QUESTION = "Where are you located?"
SYSTEM = Message(role="system", content="You are the clinic.")
ASKED = [SYSTEM, Message(role="user", content=QUESTION)]


def no_model() -> Any:
    raise AssertionError("the model was asked")


async def ask(messages: list[Message], cancel: CancelToken | None = None) -> list[LLMEvent]:
    async with ModelHost[Any]("test-lookup", no_model) as host:
        provider = MLXLocalProvider(host=host)
        stream = provider.stream(messages, tool_specs(), cancel or CancelToken())
        async with asyncio.timeout(5):
            return [event async for event in stream]


async def test_the_local_provider_looks_a_clinic_question_up_without_the_model() -> None:
    call, done = await ask(ASKED)
    assert isinstance(call, ToolCallEvent)
    assert (call.id, call.name) == ("call_1", "clinic_faq")
    assert json.loads(call.args_json) == {"q": QUESTION}
    assert isinstance(done, Done)
    assert done.finish_reason == "tool_calls"


async def test_the_lookup_gets_the_next_number_of_the_conversation() -> None:
    earlier = ToolCall(id="call_4", name="find_slots", args_json="{}")
    messages = [
        SYSTEM,
        Message(role="assistant", content="", tool_calls=(earlier,)),
        Message(role="tool", content="{}", tool_call_id="call_4"),
        Message(role="user", content=QUESTION),
    ]
    call = (await ask(messages))[0]
    assert isinstance(call, ToolCallEvent)
    assert call.id == "call_5"


async def test_a_cancelled_turn_looks_nothing_up() -> None:
    cancel = CancelToken()
    cancel.set()
    assert await ask(ASKED, cancel) == []


def looked_up(question: str, result: str = '{"read_out": "At Unit 3."}') -> list[Message]:
    call = ToolCall(id="call_1", name="clinic_faq", args_json=json.dumps({"q": question}))
    return [
        SYSTEM,
        Message(role="user", content=question),
        Message(role="assistant", content="", tool_calls=(call,)),
        Message(role="tool", content=result, tool_call_id="call_1"),
    ]


async def test_the_clinics_answer_is_said_without_the_model() -> None:
    said, done = await ask(looked_up(QUESTION))
    assert said == TextDelta(text="At Unit 3.")
    assert isinstance(done, Done)
    assert done.finish_reason == "stop"


@pytest.mark.parametrize(
    "question",
    [
        "Where can I park, and could I get acupuncture on Friday at eleven?",
        "Yes, please. And where are you located?",
        "Where are you? I'd like to book a massage.",
        "What are your hours, and do you have anything on Friday?",
        "What's your cancellation policy? I need to cancel.",
        "How much is a massage, and is one available tomorrow?",
        "No. Where are you located?",
    ],
)
def test_the_model_answers_when_the_caller_said_more_than_the_question(question: str) -> None:
    assert clinic_answer(looked_up(question)) is None
    assert clinic_lookup(looked_up(question), tool_specs(), call_id="call_2") is None


@pytest.mark.parametrize(
    "question",
    [
        "What should I bring to my first appointment?",
        "How much does a massage cost?",
        "Do I need a referral?",
        "What's your cancellation policy?",
        "Are you open on Sundays?",
        "Thanks. And is there direct billing to insurance?",
    ],
)
def test_a_question_alone_gets_the_clinics_answer(question: str) -> None:
    assert clinic_answer(looked_up(question)) == "At Unit 3."


@pytest.mark.parametrize("result", ['{"error": {"code": "clinic_error"}}', "not json", "[]"])
def test_the_model_answers_when_the_lookup_failed(result: str) -> None:
    assert clinic_answer(looked_up(QUESTION, result)) is None


def test_everything_else_goes_to_the_model() -> None:
    book = Message(role="user", content="I'd like a sports massage on Friday.")
    assert clinic_lookup([SYSTEM, book], tool_specs(), call_id="call_1") is None
    assert clinic_lookup(ASKED, [], call_id="call_1") is None
    assert clinic_lookup([], tool_specs(), call_id="call_1") is None
