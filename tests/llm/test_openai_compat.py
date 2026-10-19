"""``OpenAICompatProvider`` against an in-process mock SSE endpoint.

The mock is a plain ``httpx.MockTransport`` handler, so no port is bound and
CI stays hermetic. The real endpoint is exercised only by the opt-in
``test_openai_compat_live.py``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import httpx
import pytest

from duplex import __version__
from duplex.core.cancel import CancelToken
from duplex.core.protocols import LLMProvider
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolCall, ToolCallEvent, ToolSpec
from duplex.llm.openai_compat import (
    DEFAULT_SESSION_HEADER,
    OpenAICompatProvider,
    RemoteAuthError,
    RemoteLLMError,
    RemoteRateLimitError,
    RemoteRequestError,
    RemoteServerError,
)
from duplex.llm.toolcall_parse import ToolCallParseError
from duplex.testing.fixtures import drain

API_KEY = "sk-secret-test-key"

TEXT_CHUNKS: list[dict[str, Any]] = [
    {"choices": [{"delta": {"content": "Hel"}}]},
    {"choices": [{"delta": {"content": "lo "}}]},
    {
        "choices": [{"delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    },
]

TOOL_CHUNKS: list[dict[str, Any]] = [
    {"choices": [{"delta": {"content": "Sure. "}}]},
    {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "clinic_faq", "arguments": '{"q":'},
                        }
                    ]
                }
            }
        ]
    },
    {
        "choices": [
            {
                "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ' "hours"}'}}]},
                "finish_reason": "tool_calls",
            }
        ]
    },
]

TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="clinic_faq",
        description="Answer a clinic FAQ",
        parameters={"type": "object", "properties": {"q": {"type": "string"}}},
    )
]


def sse_body(chunks: Sequence[Mapping[str, Any] | str]) -> AsyncIterator[bytes]:
    async def body() -> AsyncIterator[bytes]:
        for chunk in chunks:
            text = chunk if isinstance(chunk, str) else f"data: {json.dumps(chunk)}"
            yield f"{text}\n\n".encode()
        yield b"data: [DONE]\n\n"

    return body()


class MockEndpoint:
    """A configurable SSE endpoint plus the requests it received."""

    def __init__(self, chunks: Sequence[Mapping[str, Any] | str] = ()) -> None:
        self.chunks = list(chunks)
        self.status = 200
        self.response_headers: dict[str, str] = {}
        self.error_body = ""
        self.fail_with: Exception | None = None
        self.requests: list[httpx.Request] = []
        self.bodies: list[dict[str, Any]] = []

    def transport(self) -> httpx.MockTransport:
        async def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            self.bodies.append(json.loads(request.content.decode("utf-8")))
            if self.fail_with is not None:
                raise self.fail_with
            headers = {"content-type": "text/event-stream", **self.response_headers}
            if self.status >= 400:
                return httpx.Response(
                    self.status, headers=headers, content=self.error_body.encode()
                )
            return httpx.Response(self.status, headers=headers, content=sse_body(self.chunks))

        return httpx.MockTransport(handler)

    def provider(self, **overrides: Any) -> OpenAICompatProvider:
        kwargs: dict[str, Any] = {
            "base_url": "https://mock.invalid/v1",
            "api_key": API_KEY,
            "model": "mock-model",
            "transport": self.transport(),
        }
        kwargs.update(overrides)
        return OpenAICompatProvider(**kwargs)


async def collect(
    provider: LLMProvider, messages: list[Message], tools: list[ToolSpec]
) -> list[LLMEvent]:
    events: list[LLMEvent] = []
    await drain(provider.stream(messages, tools, CancelToken()), events)
    return events


def test_constructor_requires_base_url_and_model() -> None:
    with pytest.raises(ValueError, match="base_url"):
        OpenAICompatProvider(base_url=" ", api_key="k", model="m")
    with pytest.raises(ValueError, match="model"):
        OpenAICompatProvider(base_url="https://x.invalid/v1", api_key="k", model=" ")


def test_satisfies_the_llm_provider_protocol() -> None:
    endpoint = MockEndpoint(TEXT_CHUNKS)
    implementation: LLMProvider = endpoint.provider()
    assert implementation.name == "openai_compat"


async def test_text_streams_and_done_carries_usage() -> None:
    endpoint = MockEndpoint(TEXT_CHUNKS)
    provider = endpoint.provider()
    events = await collect(provider, [Message(role="user", content="hi")], [])
    assert events == [
        TextDelta("Hel"),
        TextDelta("lo "),
        Done(usage={"prompt_tokens": 7, "completion_tokens": 3}, finish_reason="stop"),
    ]
    await provider.aclose()


async def test_tool_call_deltas_are_assembled_and_canonicalised() -> None:
    endpoint = MockEndpoint(TOOL_CHUNKS)
    provider = endpoint.provider()
    events = await collect(provider, [Message(role="user", content="hours?")], TOOLS)
    assert events[0] == TextDelta("Sure. ")
    tool_calls = [event for event in events if isinstance(event, ToolCallEvent)]
    assert tool_calls == [ToolCallEvent(id="c1", name="clinic_faq", args_json='{"q": "hours"}')]
    assert isinstance(events[-1], Done)
    assert events[-1].finish_reason == "tool_calls"
    await provider.aclose()


async def test_request_headers_carry_the_product_configuration() -> None:
    endpoint = MockEndpoint(TEXT_CHUNKS)
    provider = endpoint.provider(session_id="session-123")
    await collect(provider, [], [])
    headers = endpoint.requests[0].headers
    assert headers["user-agent"] == f"duplex/{__version__}"
    assert headers["authorization"] == f"Bearer {API_KEY}"
    assert headers[DEFAULT_SESSION_HEADER] == "session-123"
    assert headers["accept"] == "text/event-stream"
    await provider.aclose()


async def test_custom_session_header_name_is_honoured() -> None:
    endpoint = MockEndpoint(TEXT_CHUNKS)
    provider = endpoint.provider(session_header="x-duplex-session", session_id="abc")
    await collect(provider, [], [])
    assert endpoint.requests[0].headers["x-duplex-session"] == "abc"
    await provider.aclose()


async def test_session_id_is_stable_across_streams_and_unique_per_provider() -> None:
    endpoint = MockEndpoint(TEXT_CHUNKS)
    provider = endpoint.provider()
    await collect(provider, [], [])
    await collect(provider, [], [])
    seen = [request.headers[DEFAULT_SESSION_HEADER] for request in endpoint.requests]
    assert len(set(seen)) == 1
    other = endpoint.provider()
    assert other.session_id != provider.session_id
    await provider.aclose()
    await other.aclose()


async def test_message_and_tool_conversion_matches_the_wire_shape() -> None:
    endpoint = MockEndpoint(TEXT_CHUNKS)
    provider = endpoint.provider()
    messages = [
        Message(role="system", content="You are a test."),
        Message(role="user", content="Find slots."),
        Message(
            role="assistant",
            content="One moment.",
            tool_calls=(ToolCall(id="c1", name="clinic_faq", args_json='{"q": "hours"}'),),
        ),
        Message(role="tool", content='{"answer": "9 to 5"}', tool_call_id="c1"),
    ]
    await collect(provider, messages, TOOLS)
    body = endpoint.bodies[0]
    assert body["model"] == "mock-model"
    assert body["stream"] is True
    assert body["messages"][0] == {"role": "system", "content": "You are a test."}
    assert body["messages"][2]["tool_calls"] == [
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "clinic_faq", "arguments": '{"q": "hours"}'},
        }
    ]
    assert body["messages"][3] == {
        "role": "tool",
        "content": '{"answer": "9 to 5"}',
        "tool_call_id": "c1",
    }
    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "clinic_faq",
                "description": "Answer a clinic FAQ",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }
    ]
    await provider.aclose()


async def test_sampling_options_are_only_sent_when_set() -> None:
    endpoint = MockEndpoint(TEXT_CHUNKS)
    provider = endpoint.provider(max_tokens=64, temperature=0.0, top_p=0.9)
    await collect(provider, [], [])
    body = endpoint.bodies[0]
    assert body["max_tokens"] == 64
    assert body["temperature"] == 0.0
    assert body["top_p"] == 0.9
    await provider.aclose()


async def test_cancel_before_start_sends_no_request() -> None:
    endpoint = MockEndpoint(TEXT_CHUNKS)
    provider = endpoint.provider()
    cancel = CancelToken()
    cancel.set()
    assert [event async for event in provider.stream([], [], cancel)] == []
    assert endpoint.requests == []
    await provider.aclose()


async def test_cancel_mid_stream_yields_no_done() -> None:
    endpoint = MockEndpoint(TEXT_CHUNKS)
    provider = endpoint.provider()
    cancel = CancelToken()
    received: list[LLMEvent] = []
    async for event in provider.stream([], [], cancel):
        received.append(event)
        cancel.set()
    assert len(received) <= 1
    assert not any(isinstance(event, Done) for event in received)
    await provider.aclose()


async def test_sse_comments_and_unknown_lines_are_ignored() -> None:
    endpoint = MockEndpoint([": keepalive\n\n", "", "event: ping\n\n", *TEXT_CHUNKS])
    provider = endpoint.provider()
    events = await collect(provider, [], [])
    assert isinstance(events[-1], Done)
    await provider.aclose()


async def test_401_maps_to_auth_error_and_never_leaks_the_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    endpoint = MockEndpoint()
    endpoint.status = 401
    endpoint.error_body = json.dumps({"error": {"message": f"invalid api key {API_KEY}"}})
    provider = endpoint.provider()
    with caplog.at_level("DEBUG"), pytest.raises(RemoteAuthError) as excinfo:
        await collect(provider, [], [])
    message = str(excinfo.value)
    assert excinfo.value.status_code == 401
    assert "LLM_API_KEY" in message
    assert API_KEY not in message
    assert "***" in message
    assert API_KEY not in repr(provider)
    assert API_KEY not in caplog.text
    await provider.aclose()


async def test_429_maps_to_rate_limit_error_with_retry_after() -> None:
    endpoint = MockEndpoint()
    endpoint.status = 429
    endpoint.response_headers = {"retry-after": "12"}
    endpoint.error_body = "slow down"
    provider = endpoint.provider()
    with pytest.raises(RemoteRateLimitError) as excinfo:
        await collect(provider, [], [])
    assert excinfo.value.status_code == 429
    assert "12" in str(excinfo.value)
    await provider.aclose()


async def test_500_maps_to_server_error() -> None:
    endpoint = MockEndpoint()
    endpoint.status = 503
    provider = endpoint.provider()
    with pytest.raises(RemoteServerError) as excinfo:
        await collect(provider, [], [])
    assert excinfo.value.status_code == 503
    await provider.aclose()


async def test_400_maps_to_request_error() -> None:
    endpoint = MockEndpoint()
    endpoint.status = 400
    endpoint.error_body = "bad request"
    provider = endpoint.provider()
    with pytest.raises(RemoteRequestError) as excinfo:
        await collect(provider, [], [])
    assert "bad request" in str(excinfo.value)
    await provider.aclose()


async def test_transport_errors_map_to_remote_error_without_the_key() -> None:
    endpoint = MockEndpoint()
    endpoint.fail_with = httpx.ConnectError(f"boom {API_KEY}")
    provider = endpoint.provider()
    with pytest.raises(RemoteLLMError) as excinfo:
        await collect(provider, [], [])
    assert API_KEY not in str(excinfo.value)
    await provider.aclose()


async def test_timeouts_map_to_remote_error() -> None:
    endpoint = MockEndpoint()
    endpoint.fail_with = httpx.ReadTimeout("timed out")
    provider = endpoint.provider()
    with pytest.raises(RemoteLLMError, match="timed out"):
        await collect(provider, [], [])
    await provider.aclose()


async def test_usage_is_empty_when_the_endpoint_does_not_send_it() -> None:
    endpoint = MockEndpoint([{"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]}])
    provider = endpoint.provider()
    events = await collect(provider, [], [])
    assert events[-1] == Done(usage={}, finish_reason="stop")
    await provider.aclose()


async def test_unparseable_tool_arguments_raise_a_parse_error() -> None:
    endpoint = MockEndpoint(
        [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c1",
                                    "function": {"name": "clinic_faq", "arguments": "not json"},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ]
    )
    provider = endpoint.provider()
    with pytest.raises(ToolCallParseError):
        await collect(provider, [], [])
    await provider.aclose()


async def test_missing_tool_call_id_gets_a_deterministic_fallback() -> None:
    endpoint = MockEndpoint(
        [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"name": "clinic_faq", "arguments": "{}"}}
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ]
    )
    provider = endpoint.provider()
    events = await collect(provider, [], [])
    calls = [event for event in events if isinstance(event, ToolCallEvent)]
    assert calls == [ToolCallEvent(id="call_1", name="clinic_faq", args_json="{}")]
    await provider.aclose()
