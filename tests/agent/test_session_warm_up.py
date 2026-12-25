"""The model has read the instructions and tools of a call before the first caller comes."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

import pytest

from duplex.agent import factory
from duplex.agent.factory import build_session, load_engines
from duplex.agent.ports import NullTracer
from duplex.agent.settings_file import load_agent_config
from duplex.core.cancel import CancelToken
from duplex.core.clock import FakeClock
from duplex.core.config import Settings
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolSpec
from duplex.llm import mlx_local
from duplex.llm.mlx_local import MLXLocalProvider
from duplex.testing.fakes import FakeTransport

SETTINGS = Settings(clinic_today="2026-11-02")
#: Nothing the provider answers without the model.
SAID = "I'd like a sports massage with Marcus on Friday at ten."


async def prompt_of_a_call() -> tuple[Message, list[ToolSpec]]:
    engines = await load_engines(SETTINGS, "fake", env={})
    try:
        clock = FakeClock()
        session = build_session(
            engines, FakeTransport(clock), session_id="call", clock=clock, tracer=NullTracer()
        )
        await session.close("test")
        return session.history.messages_for_llm()[0], session._tool_specs
    finally:
        await engines.aclose()


async def test_the_warm_up_reads_what_every_call_begins_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLINIC_TODAY", "2026-11-02")
    read: list[tuple[list[Message], list[ToolSpec]]] = []

    class Model:
        def __init__(self, **_options: Any) -> None: ...

        async def stream(
            self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
        ) -> AsyncIterator[LLMEvent]:
            read.append((messages, tools))
            yield TextDelta("Hi")
            yield Done({}, "stop")

    monkeypatch.setattr(factory, "MLXLocalProvider", Model)
    await factory._warm_up_llm(SETTINGS, load_agent_config(env={}))
    system, tools = await prompt_of_a_call()
    [(messages, warmed_tools)] = read
    assert messages[0] == system
    assert warmed_tools == tools
    assert messages[1].role == "user"  # the start is only kept when something follows it


@pytest.mark.mlx
async def test_the_first_caller_does_not_wait_for_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLINIC_TODAY", "2026-11-02")
    system, tools = await prompt_of_a_call()

    async def first_answer() -> tuple[MLXLocalProvider, float]:
        provider = MLXLocalProvider(max_tokens=64)
        messages = [system, Message("user", SAID)]
        begun = time.monotonic_ns()
        async for _event in provider.stream(messages, tools, CancelToken()):
            break
        return provider, (time.monotonic_ns() - begun) / 1e6

    # Load the model, so that only the prompt makes a difference.
    async for _event in MLXLocalProvider(max_tokens=1).stream(
        [Message("user", "Hello")], [], CancelToken()
    ):
        pass
    mlx_local._PROMPT_STARTS.clear()
    cold, cold_ms = await first_answer()
    mlx_local._PROMPT_STARTS.clear()
    await factory._warm_up_llm(SETTINGS, load_agent_config(env={}))
    warm, warm_ms = await first_answer()
    print(
        f"first answer of the first call: {cold_ms:.0f} ms ({cold.last_prefill_tokens} tokens "
        f"to read) without, {warm_ms:.0f} ms ({warm.last_prefill_tokens}) with the warm-up"
    )
    assert warm.last_common_prefix > 0.9 * cold.last_prefill_tokens
    assert warm.last_prefill_tokens < 60
