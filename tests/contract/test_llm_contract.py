"""LLMProvider contract (frozen semantics: Done unless cancelled, one-token cancel).

Parameterized over :data:`IMPLEMENTATIONS`: the scripted fake, the recorded
replayer and — behind the ``mlx`` marker — the real local model. Assertions
that a provider's *content* equals the fake's script are kept on
``ScriptedProvider`` directly, and a provider that needs a real prompt (a
model rejects an empty conversation) adds its messages to
:data:`CONVERSATIONS`, so every implementation only has to satisfy the frozen
shape of the protocol.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx
import pytest

from duplex.core.cancel import CancelToken
from duplex.core.clock import FakeClock
from duplex.core.protocols import LLMProvider
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolCallEvent, ToolSpec
from duplex.llm.mlx_local import MLXLocalProvider
from duplex.llm.openai_compat import OpenAICompatProvider
from duplex.llm.recorded import RecordedProvider
from duplex.testing.fakes import ScriptedProvider
from duplex.testing.fixtures import drain

SCRIPT: list[LLMEvent] = [
    TextDelta("Hel"),
    TextDelta("lo "),
    ToolCallEvent(id="c1", name="clinic_faq", args_json='{"q": "hours"}'),
    Done(usage={"completion_tokens": 4}, finish_reason="stop"),
]

TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="clinic_faq",
        description="Answer a clinic FAQ",
        parameters={"type": "object", "properties": {"q": {"type": "string"}}},
    )
]

#: Recorded fixture for the two requests this suite makes, generated from
#: SCRIPT through the real ``RecordingProvider`` record path (the committed
#: ``evals/fixtures/llm/sample.jsonl`` keys real conversations, so it cannot
#: answer these synthetic requests). Replay is keyed by the request hash.
RECORDED_FIXTURE = (
    Path(__file__).resolve().parents[1] / "llm" / "fixtures" / "contract_recorded.jsonl"
)


def _recorded_implementation() -> LLMProvider:
    return RecordedProvider(RECORDED_FIXTURE)


def _mlx_implementation() -> LLMProvider:
    return MLXLocalProvider(max_tokens=32)


def _openai_compat_implementation() -> LLMProvider:
    """The remote provider against an in-process SSE mock (no network)."""

    async def body() -> AsyncIterator[bytes]:
        for chunk in [
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo "}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "clinic_faq",
                                        "arguments": '{"q": "hours"}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        ]:
            yield f"data: {json.dumps(chunk)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())

    return OpenAICompatProvider(
        base_url="https://mock.invalid/v1",
        api_key="sk-contract-test",
        model="mock-model",
        session_id="contract-session",
        transport=httpx.MockTransport(handler),
    )


IMPLEMENTATIONS: list[tuple[str, Callable[[], LLMProvider]]] = [
    ("scripted", lambda: ScriptedProvider([SCRIPT])),
    ("recorded", _recorded_implementation),
    ("mlx", _mlx_implementation),
    ("openai_compat", _openai_compat_implementation),
]

#: Providers that cannot answer an empty conversation get a real prompt here.
CONVERSATIONS: dict[str, list[Message]] = {
    "mlx": [Message(role="user", content="Hello!")],
}


@pytest.fixture(
    params=[
        pytest.param(factory, id=name, marks=pytest.mark.mlx if name == "mlx" else ())
        for name, factory in IMPLEMENTATIONS
    ]
)
def provider(request: pytest.FixtureRequest) -> LLMProvider:
    factory: Callable[[], LLMProvider] = request.param
    return factory()


@pytest.fixture
def conversation(provider: LLMProvider) -> list[Message]:
    return list(CONVERSATIONS.get(provider.name, []))


def test_fake_satisfies_the_llm_provider_protocol() -> None:
    implementation: LLMProvider = ScriptedProvider([SCRIPT])
    assert implementation.name == "scripted"


async def collect(iterator: AsyncIterator[LLMEvent]) -> list[LLMEvent]:
    return [event async for event in iterator]


async def test_scripted_stream_yields_text_then_tool_call_then_done() -> None:
    provider = ScriptedProvider([SCRIPT])
    events = await collect(provider.stream([], [], CancelToken()))
    assert events[:2] == [TextDelta("Hel"), TextDelta("lo ")]
    tool_call = events[2]
    assert isinstance(tool_call, ToolCallEvent)
    assert tool_call.id == "c1"
    assert tool_call.name == "clinic_faq"
    assert events[-1] == Done(usage={"completion_tokens": 4}, finish_reason="stop")


async def test_stream_ends_with_exactly_one_done(
    provider: LLMProvider, conversation: list[Message]
) -> None:
    events = await collect(provider.stream(conversation, [], CancelToken()))
    dones = [event for event in events if isinstance(event, Done)]
    assert len(dones) == 1
    assert events[-1] is dones[0]


async def test_tool_call_arguments_are_json_parseable(
    provider: LLMProvider, conversation: list[Message]
) -> None:
    events = await collect(provider.stream(conversation, TOOLS, CancelToken()))
    for event in events:
        if isinstance(event, ToolCallEvent):
            assert isinstance(json.loads(event.args_json), dict)
            assert event.id
            assert event.name


async def test_stream_records_the_request() -> None:
    provider = ScriptedProvider([SCRIPT])
    cancel = CancelToken()
    await collect(provider.stream([], TOOLS, cancel))
    messages, tools = provider.requests[-1]
    assert messages == []
    assert tools == TOOLS


async def test_cancel_stops_within_one_token(
    provider: LLMProvider, conversation: list[Message]
) -> None:
    cancel = CancelToken()
    received: list[LLMEvent] = []
    async for event in provider.stream(conversation, [], cancel):
        received.append(event)
        cancel.set()
    assert len(received) == 1
    assert not any(isinstance(event, Done) for event in received)


async def test_cancel_before_start_yields_nothing(
    provider: LLMProvider, conversation: list[Message]
) -> None:
    cancel = CancelToken()
    cancel.set()
    assert await collect(provider.stream(conversation, [], cancel)) == []


async def test_a_script_without_done_still_ends_with_done() -> None:
    provider = ScriptedProvider([[TextDelta("x")]])
    events = await collect(provider.stream([], [], CancelToken()))
    assert events[0] == TextDelta("x")
    assert isinstance(events[-1], Done)


async def test_exhausted_scripts_yield_only_done() -> None:
    provider = ScriptedProvider([[TextDelta("x"), Done({}, "stop")]])
    await collect(provider.stream([], [], CancelToken()))
    assert await collect(provider.stream([], [], CancelToken())) == [
        Done(usage={}, finish_reason="stop")
    ]


async def test_per_token_delay_runs_on_the_injected_clock() -> None:
    clock = FakeClock()
    provider = ScriptedProvider(
        [[TextDelta("a"), TextDelta("b"), Done({}, "stop")]],
        token_delay_ms=10,
        clock=clock,
    )
    cancel = CancelToken()
    received: list[LLMEvent] = []

    async def consume() -> None:
        await drain(provider.stream([], [], cancel), received)

    task = asyncio.create_task(consume())
    await clock.settle()
    assert received == []
    clock.advance(10)
    await clock.settle()
    assert received == [TextDelta("a")]
    clock.advance(10)
    await clock.settle()
    assert received == [TextDelta("a"), TextDelta("b")]
    clock.advance(10)
    await clock.settle()
    await asyncio.wait_for(task, timeout=1.0)
    assert received == [TextDelta("a"), TextDelta("b"), Done(usage={}, finish_reason="stop")]
