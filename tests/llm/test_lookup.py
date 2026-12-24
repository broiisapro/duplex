"""The clinic's facts come from the clinic, and not from the model."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from duplex.core.cancel import CancelToken
from duplex.core.types import Done, LLMEvent, Message, ToolCall, ToolCallEvent
from duplex.llm.lookup import clinic_lookup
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


def test_the_model_speaks_once_the_answer_is_there() -> None:
    looked_up = ToolCall(id="call_1", name="clinic_faq", args_json=json.dumps({"q": QUESTION}))
    messages = [
        *ASKED,
        Message(role="assistant", content="", tool_calls=(looked_up,)),
        Message(role="tool", content='{"read_out": "At Unit 3."}', tool_call_id="call_1"),
    ]
    assert clinic_lookup(messages, tool_specs(), call_id="call_2") is None


def test_everything_else_goes_to_the_model() -> None:
    book = Message(role="user", content="I'd like a sports massage on Friday.")
    assert clinic_lookup([SYSTEM, book], tool_specs(), call_id="call_1") is None
    assert clinic_lookup(ASKED, [], call_id="call_1") is None
    assert clinic_lookup([], tool_specs(), call_id="call_1") is None
