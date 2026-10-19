"""The optional remote OpenAI-compatible provider (PRD FR-1.7; decision S5).

Streams ``POST {LLM_BASE_URL}/chat/completions`` with SSE and maps the wire
format to the frozen :class:`~duplex.core.protocols.LLMProvider` semantics.
Product configuration travels in headers: ``User-Agent: duplex/<version>`` and
a stable per-session **session-routing header** (``LLM_SESSION_HEADER``, or the
documented default) whose value identifies the session to the provider.

The API key is held in a :class:`pydantic.SecretStr` and never appears in
``repr``, logs or exception text; error bodies are scrubbed of it before any
message is built. The default everywhere stays the local model — this provider
is used only when it is explicitly selected and all three environment values
are set (the factory enforces that), and CI never calls the real endpoint.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
from collections.abc import AsyncIterator, Mapping
from typing import Any, Final

import httpx
from pydantic import SecretStr

from duplex import __version__
from duplex.core.cancel import CancelToken
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolCallEvent, ToolSpec
from duplex.llm.toolcall_parse import ToolCallParseError, repair_json_payload

__all__ = [
    "DEFAULT_SESSION_HEADER",
    "OpenAICompatProvider",
    "RemoteAuthError",
    "RemoteLLMError",
    "RemoteRateLimitError",
    "RemoteRequestError",
    "RemoteServerError",
]

_logger = logging.getLogger("duplex.llm.openai_compat")

#: Default name of the session-routing header (product configuration).
DEFAULT_SESSION_HEADER: Final[str] = "x-opencode-session"

_USER_AGENT: Final[str] = f"duplex/{__version__}"

#: How much of an error body is repeated in an exception message.
_ERROR_BODY_LIMIT: Final[int] = 300


class RemoteLLMError(RuntimeError):
    """The remote OpenAI-compatible endpoint failed a streamed request."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RemoteAuthError(RemoteLLMError):
    """401/403: the key is missing, invalid or not allowed to use the model."""


class RemoteRateLimitError(RemoteLLMError):
    """429: the endpoint is rate limiting this key."""


class RemoteServerError(RemoteLLMError):
    """5xx: the endpoint is failing."""


class RemoteRequestError(RemoteLLMError):
    """Any other 4xx: the request itself was rejected."""


class OpenAICompatProvider:
    """A streaming chat provider for any OpenAI-compatible endpoint.

    ``session_id`` is generated once per provider instance (one provider per
    session) and sent in the session-routing header on every request, so the
    endpoint can route/attribute a session's traffic. ``transport``/``client``
    injection exists for the mock-server tests.
    """

    name = "openai_compat"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: SecretStr | str,
        model: str,
        session_id: str | None = None,
        session_header: str | None = None,
        timeout_s: float = 30.0,
        connect_timeout_s: float = 5.0,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not base_url.strip():
            msg = "base_url must be set for the remote provider"
            raise ValueError(msg)
        if not model.strip():
            msg = "model must be set for the remote provider"
            raise ValueError(msg)
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key if isinstance(api_key, SecretStr) else SecretStr(api_key)
        self._model = model
        self._session_id = session_id or secrets.token_hex(8)
        header = session_header or os.environ.get("LLM_SESSION_HEADER", "").strip()
        self._session_header = header or DEFAULT_SESSION_HEADER
        self._timeout = httpx.Timeout(timeout_s, connect=connect_timeout_s)
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._client = client
        self._transport = transport
        self._owns_client = client is None

    @property
    def model(self) -> str:
        """The model id sent with every request."""
        return self._model

    @property
    def session_id(self) -> str:
        """The stable per-session routing id."""
        return self._session_id

    @property
    def base_url(self) -> str:
        """The endpoint base URL (no trailing slash)."""
        return self._base_url

    def __repr__(self) -> str:
        return f"OpenAICompatProvider(model={self._model!r}, base_url={self._base_url!r})"

    async def aclose(self) -> None:
        """Close the internally created HTTP client; idempotent."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "User-Agent": _USER_AGENT,
            self._session_header: self._session_id,
            "Accept": "text/event-stream",
        }

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(transport=self._transport, timeout=self._timeout)
            self._owns_client = True
        return self._client

    def _scrub(self, text: str) -> str:
        key = self._api_key.get_secret_value()
        return text.replace(key, "***") if key else text

    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        cancel: CancelToken,
    ) -> AsyncIterator[LLMEvent]:
        """Stream one assistant turn from the remote endpoint."""
        return self._stream(messages, tools, cancel)

    async def _stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        cancel: CancelToken,
    ) -> AsyncIterator[LLMEvent]:
        if _is_cancelled(cancel):
            return
        client = await self._ensure_client()
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [_to_openai_message(message) for message in messages],
            "stream": True,
        }
        if tools:
            payload["tools"] = [_to_openai_tool(tool) for tool in tools]
        if self._temperature is not None:
            payload["temperature"] = self._temperature
        if self._top_p is not None:
            payload["top_p"] = self._top_p
        if self._max_tokens is not None:
            payload["max_tokens"] = self._max_tokens
        url = f"{self._base_url}/chat/completions"
        accumulator = _ToolCallAccumulator()
        usage: dict[str, int] = {}
        finish_reason: str | None = None
        try:
            async with client.stream(
                "POST",
                url,
                json=payload,
                headers=self._headers(),
                timeout=self._timeout,
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", "replace")
                    raise self._error_for(response.status_code, response.headers, body)
                async for line in response.aiter_lines():
                    if _is_cancelled(cancel):
                        return
                    data = _sse_data(line)
                    if data is None or data == "[DONE]":
                        continue
                    chunk = _parse_chunk(data)
                    if chunk is None:
                        continue
                    if isinstance(chunk.get("usage"), Mapping):
                        usage = {str(key): int(value) for key, value in chunk["usage"].items()}
                    for text in _chunk_text(chunk):
                        yield TextDelta(text)
                    accumulator.feed(chunk)
                    reason = _chunk_finish_reason(chunk)
                    if reason:
                        finish_reason = reason
        except httpx.TimeoutException as exc:
            msg = f"remote provider timed out: {self._scrub(str(exc) or type(exc).__name__)}"
            raise RemoteLLMError(msg) from exc
        except httpx.HTTPError as exc:
            msg = f"remote provider transport error: {self._scrub(str(exc) or type(exc).__name__)}"
            raise RemoteLLMError(msg) from exc
        if _is_cancelled(cancel):
            return
        for event in accumulator.events():
            if _is_cancelled(cancel):
                return
            yield event
        if finish_reason is None:
            finish_reason = "tool_calls" if accumulator else "stop"
        yield Done(usage=usage, finish_reason=finish_reason)

    def _error_for(
        self,
        status: int,
        headers: Mapping[str, str],
        body: str,
    ) -> RemoteLLMError:
        detail = self._scrub(body).strip()[:_ERROR_BODY_LIMIT]
        message = f"remote provider returned HTTP {status}"
        if detail:
            message += f": {detail}"
        if status in (401, 403):
            return RemoteAuthError(f"{message} (check LLM_API_KEY)", status_code=status)
        if status == 429:
            retry_after = headers.get("retry-after")
            suffix = f" (retry after {retry_after}s)" if retry_after else ""
            return RemoteRateLimitError(f"{message}{suffix}", status_code=status)
        if status >= 500:
            return RemoteServerError(message, status_code=status)
        return RemoteRequestError(message, status_code=status)


def _is_cancelled(cancel: CancelToken) -> bool:
    """Read the token through a call so static analysis never elides the check."""
    return cancel.is_set


def _sse_data(line: str) -> str | None:
    """The payload of one SSE ``data:`` line, or ``None`` for other lines."""
    if not line.startswith("data:"):
        return None
    return line[len("data:") :].strip()


def _parse_chunk(data: str) -> Mapping[str, Any] | None:
    try:
        chunk = json.loads(data)
    except json.JSONDecodeError:
        _logger.warning("remote provider sent a non-JSON SSE payload of %d chars", len(data))
        return None
    return chunk if isinstance(chunk, Mapping) else None


def _chunk_text(chunk: Mapping[str, Any]) -> list[str]:
    texts: list[str] = []
    for choice in chunk.get("choices") or ():
        if not isinstance(choice, Mapping):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, Mapping):
            continue
        content = delta.get("content")
        if isinstance(content, str) and content:
            texts.append(content)
    return texts


def _chunk_finish_reason(chunk: Mapping[str, Any]) -> str | None:
    for choice in chunk.get("choices") or ():
        if isinstance(choice, Mapping) and choice.get("finish_reason"):
            return str(choice["finish_reason"])
    return None


class _ToolCallAccumulator:
    """Assembles OpenAI-style streamed ``tool_calls`` deltas in index order."""

    def __init__(self) -> None:
        self._calls: dict[int, dict[str, str]] = {}

    def __bool__(self) -> bool:
        return bool(self._calls)

    def feed(self, chunk: Mapping[str, Any]) -> None:
        for choice in chunk.get("choices") or ():
            if not isinstance(choice, Mapping):
                continue
            delta = choice.get("delta")
            if not isinstance(delta, Mapping):
                continue
            for raw in delta.get("tool_calls") or ():
                if not isinstance(raw, Mapping):
                    continue
                index = int(raw.get("index", 0))
                call = self._calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                if raw.get("id"):
                    call["id"] = str(raw["id"])
                function = raw.get("function")
                if isinstance(function, Mapping):
                    if function.get("name"):
                        call["name"] += str(function["name"])
                    if function.get("arguments"):
                        call["arguments"] += str(function["arguments"])

    def events(self) -> list[ToolCallEvent]:
        """One event per accumulated call, index order, arguments canonicalised."""
        events: list[ToolCallEvent] = []
        for index in sorted(self._calls):
            call = self._calls[index]
            raw = call["arguments"].strip() or "{}"
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as first_error:
                repaired = repair_json_payload(raw)
                try:
                    parsed = json.loads(repaired)
                except json.JSONDecodeError as second_error:
                    msg = (
                        f"remote tool-call arguments are not JSON-parseable after one "
                        f"repair attempt: {second_error}"
                    )
                    raise ToolCallParseError(msg, raw=raw, repaired=repaired) from first_error
            if not isinstance(parsed, dict):
                msg = (
                    f"remote tool-call arguments must be a JSON object, got {type(parsed).__name__}"
                )
                raise ToolCallParseError(msg, raw=raw)
            events.append(
                ToolCallEvent(
                    id=call["id"] or f"call_{index + 1}",
                    name=call["name"],
                    args_json=json.dumps(parsed, sort_keys=True, ensure_ascii=False),
                )
            )
        return events


def _to_openai_message(message: Message) -> dict[str, Any]:
    payload: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.args_json},
            }
            for call in message.tool_calls
        ]
    if message.tool_call_id is not None:
        payload["tool_call_id"] = message.tool_call_id
    return payload


def _to_openai_tool(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": dict(tool.parameters),
        },
    }
