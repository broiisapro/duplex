"""``LookUpFirst``: the clinic's facts come from the clinic."""

from __future__ import annotations

import json

from duplex.core.cancel import CancelToken
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolCall, ToolCallEvent
from duplex.llm.lookup import LookUpFirst
from duplex.testing.fakes import ScriptedProvider
from duplex.tools.registry import tool_specs

QUESTION = "Where are you located?"
SYSTEM = Message(role="system", content="You are the clinic.")


async def ask(messages: list[Message], *, tools: bool = True) -> list[LLMEvent]:
    model = ScriptedProvider(
        [[TextDelta(text="From the model."), Done(usage={}, finish_reason="stop")]]
    )
    provider = LookUpFirst(model)
    assert provider.name == model.name
    specs = tool_specs() if tools else []
    return [event async for event in provider.stream(messages, specs, CancelToken())]


async def test_a_clinic_question_is_looked_up_without_the_model() -> None:
    call, done = await ask([SYSTEM, Message(role="user", content=QUESTION)])
    assert isinstance(call, ToolCallEvent)
    assert (call.id, call.name) == ("call_1", "clinic_faq")
    assert json.loads(call.args_json) == {"q": QUESTION}
    assert isinstance(done, Done)
    assert done.finish_reason == "tool_calls"


async def test_the_call_gets_the_next_number_of_the_conversation() -> None:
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


async def test_the_model_speaks_once_the_answer_is_there() -> None:
    looked_up = ToolCall(id="call_1", name="clinic_faq", args_json=json.dumps({"q": QUESTION}))
    messages = [
        SYSTEM,
        Message(role="user", content=QUESTION),
        Message(role="assistant", content="", tool_calls=(looked_up,)),
        Message(role="tool", content='{"read_out": "At Unit 3."}', tool_call_id="call_1"),
    ]
    assert (await ask(messages))[0] == TextDelta(text="From the model.")


async def test_everything_else_goes_to_the_model() -> None:
    book = Message(role="user", content="I'd like a sports massage on Friday.")
    assert (await ask([SYSTEM, book]))[0] == TextDelta(text="From the model.")
    question = Message(role="user", content=QUESTION)
    assert (await ask([SYSTEM, question], tools=False))[0] == TextDelta(text="From the model.")


async def test_a_cancelled_turn_looks_nothing_up() -> None:
    cancel = CancelToken()
    cancel.set()
    messages = [Message(role="user", content=QUESTION)]
    provider = LookUpFirst(ScriptedProvider([]))
    assert [event async for event in provider.stream(messages, tool_specs(), cancel)] == []
