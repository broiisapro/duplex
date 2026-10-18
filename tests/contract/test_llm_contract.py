"""LLMProvider contract (frozen semantics: Done unless cancelled, one-token cancel).

Parameterized over :data:`IMPLEMENTATIONS`; the MLX, remote and recorded
providers join later (MLX behind the ``mlx`` marker, the remote one against a
mock server).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable

import pytest

from duplex.core.cancel import CancelToken
from duplex.core.clock import FakeClock
from duplex.core.protocols import LLMProvider
from duplex.core.types import Done, LLMEvent, TextDelta, ToolCallEvent, ToolSpec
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

IMPLEMENTATIONS: list[tuple[str, Callable[[], LLMProvider]]] = [
    ("scripted", lambda: ScriptedProvider([SCRIPT])),
]


@pytest.fixture(
    params=[factory for _, factory in IMPLEMENTATIONS], ids=[name for name, _ in IMPLEMENTATIONS]
)
def provider(request: pytest.FixtureRequest) -> LLMProvider:
    factory: Callable[[], LLMProvider] = request.param
    return factory()


def test_fake_satisfies_the_llm_provider_protocol() -> None:
    implementation: LLMProvider = ScriptedProvider([SCRIPT])
    assert implementation.name == "scripted"


async def collect(iterator: AsyncIterator[LLMEvent]) -> list[LLMEvent]:
    return [event async for event in iterator]


async def test_stream_yields_text_then_tool_call_then_done(provider: LLMProvider) -> None:
    events = await collect(provider.stream([], [], CancelToken()))
    assert events[:2] == [TextDelta("Hel"), TextDelta("lo ")]
    tool_call = events[2]
    assert isinstance(tool_call, ToolCallEvent)
    assert tool_call.id == "c1"
    assert tool_call.name == "clinic_faq"
    assert events[-1] == Done(usage={"completion_tokens": 4}, finish_reason="stop")


async def test_tool_call_arguments_are_json_parseable(provider: LLMProvider) -> None:
    events = await collect(provider.stream([], TOOLS, CancelToken()))
    for event in events:
        if isinstance(event, ToolCallEvent):
            assert isinstance(json.loads(event.args_json), dict)


async def test_stream_records_the_request(provider: LLMProvider) -> None:
    cancel = CancelToken()
    await collect(provider.stream([], TOOLS, cancel))
    assert isinstance(provider, ScriptedProvider)
    messages, tools = provider.requests[-1]
    assert messages == []
    assert tools == TOOLS


async def test_cancel_stops_within_one_token(provider: LLMProvider) -> None:
    cancel = CancelToken()
    received: list[LLMEvent] = []
    async for event in provider.stream([], [], cancel):
        received.append(event)
        cancel.set()
    assert len(received) == 1
    assert received == [TextDelta("Hel")]
    assert not any(isinstance(event, Done) for event in received)


async def test_cancel_before_start_yields_nothing(provider: LLMProvider) -> None:
    cancel = CancelToken()
    cancel.set()
    assert await collect(provider.stream([], [], cancel)) == []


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
