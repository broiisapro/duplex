"""The model has read the instructions and tools of a call before the first caller comes."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from duplex.agent import factory
from duplex.agent.config import SessionConfig
from duplex.agent.settings_file import load_agent_config
from duplex.core.cancel import CancelToken
from duplex.core.config import Settings
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolSpec
from duplex.llm import mlx_local
from duplex.llm.mlx_local import MLXLocalProvider
from duplex.llm.scripted import ScriptedProvider
from duplex.tools.registry import TOOL_SPECS

SETTINGS = Settings(clinic_today="2026-11-02")
#: Nothing the provider answers without the model.
SAID = "I'd like a sports massage with Marcus on Friday at ten."


async def first_request(make_harness: Callable[..., Any]) -> tuple[list[Message], list[ToolSpec]]:
    """What the model gets when a caller has heard the greeting and says ``SAID``."""
    asked: list[tuple[list[Message], list[ToolSpec]]] = []

    class Listening(ScriptedProvider):
        def stream(
            self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
        ) -> AsyncIterator[LLMEvent]:
            asked.append((messages, tools))
            return super().stream(messages, tools, cancel)

    harness = make_harness(
        config=SessionConfig(today_iso="2026-11-02", session_id="call"),
        transcripts=[SAID],
        provider_wrapper=lambda _inner, _clock: Listening([[TextDelta("Sure."), Done({}, "stop")]]),
    )
    harness.session._tool_specs = list(TOOL_SPECS)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: asked != [])
    await harness.close()
    return asked[0]


async def test_the_warm_up_reads_what_every_call_begins_with(
    make_harness: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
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
    messages, tools = await first_request(make_harness)
    [(warmed, warmed_tools)] = read
    assert [message.role for message in messages] == ["system", "assistant", "user"]
    assert warmed[:-1] == messages[:-1]
    assert warmed[-1].role == "user"  # the start is only kept when something follows it
    assert warmed_tools == tools


@pytest.mark.mlx
async def test_the_first_caller_does_not_wait_for_the_prompt(
    make_harness: Callable[..., Any],
) -> None:
    messages, tools = await first_request(make_harness)

    async def first_answer() -> tuple[MLXLocalProvider, float]:
        provider = MLXLocalProvider(max_tokens=64)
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
