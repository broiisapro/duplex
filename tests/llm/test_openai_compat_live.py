"""Opt-in live smoke test for the remote OpenAI-compatible endpoint.

Never runs in CI: every test skips unless ``LLM_BASE_URL``, ``LLM_API_KEY``
and ``LLM_MODEL`` are all set in the environment (decision S5 — the default
everywhere is the local model; this exercises the optional comparison path).

Run explicitly with, for example::

    LLM_BASE_URL=... LLM_API_KEY=... LLM_MODEL=... \\
        uv run pytest -q -m remote tests/llm/test_openai_compat_live.py
"""

from __future__ import annotations

import json
import os

import pytest

from duplex.core.cancel import CancelToken
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolCallEvent, ToolSpec
from duplex.llm.openai_compat import OpenAICompatProvider
from duplex.testing.fixtures import drain

pytestmark = pytest.mark.remote

REQUIRED_ENV = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")


@pytest.fixture
def provider() -> OpenAICompatProvider:
    values = {name: os.environ.get(name, "").strip() for name in REQUIRED_ENV}
    missing = [name for name, value in values.items() if not value]
    if missing:
        pytest.skip(f"live remote smoke test needs {', '.join(missing)}")
    return OpenAICompatProvider(
        base_url=values["LLM_BASE_URL"],
        api_key=values["LLM_API_KEY"],
        model=values["LLM_MODEL"],
        max_tokens=64,
        timeout_s=60.0,
    )


async def test_live_text_completion(provider: OpenAICompatProvider) -> None:
    events: list[LLMEvent] = []
    await drain(
        provider.stream(
            [Message(role="user", content="Reply with exactly: hello from duplex")],
            [],
            CancelToken(),
        ),
        events,
    )
    text = "".join(event.text for event in events if isinstance(event, TextDelta))
    assert text.strip()
    assert isinstance(events[-1], Done)
    await provider.aclose()


async def test_live_tool_call(provider: OpenAICompatProvider) -> None:
    tools = [
        ToolSpec(
            name="find_slots",
            description="Find free appointment slots for a service on a day.",
            parameters={
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "day": {"type": "string"},
                },
                "required": ["service", "day"],
            },
        )
    ]
    events: list[LLMEvent] = []
    await drain(
        provider.stream(
            [
                Message(
                    role="user",
                    content="Find me an initial assessment slot on Tuesday. Use the tool.",
                )
            ],
            tools,
            CancelToken(),
        ),
        events,
    )
    calls = [event for event in events if isinstance(event, ToolCallEvent)]
    assert calls, f"expected a tool call, got {events!r}"
    assert calls[0].name == "find_slots"
    assert isinstance(json.loads(calls[0].args_json), dict)
    await provider.aclose()
