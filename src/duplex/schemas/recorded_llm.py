"""Recorded LLM fixtures: the ``RecordedProvider`` contract (PRD FR-1.7).

``evals/fixtures/llm/*.jsonl`` files make the CI eval suite deterministic:
each line is one recorded interaction, keyed by a hash of the *request* it
answers.  ``RecordedProvider`` (wave 03) reads these files and replays the
``events`` list whenever the incoming request hashes to a known key; the
``DUPLEX_LLM_RECORD=1`` record mode appends new lines.

Canonical request hashing rule (frozen contract; do not change without a
contract PR):

1. Build the *provider-independent* payload below from the request:
   ``messages`` (per message: ``role``, ``content``, every ``tool_call`` as
   ``{id, name, args_json}``, ``tool_call_id``, ``interrupted``), ``tools``
   (per tool: ``name``, ``description``, ``parameters``) and ``sampling``
   (``temperature``, ``top_p``, ``max_tokens``; keys are always present and
   ``null`` when unspecified).  *Excluded on purpose:* the model name, the
   provider name, base URLs, headers (User-Agent, session id), timeouts and
   anything else that would tie a recording to one provider.
2. Serialize with ``json.dumps(payload, sort_keys=True,
   separators=(",", ":"), ensure_ascii=False)`` — sorted keys at every level,
   no insignificant whitespace, UTF-8 text not escaped.
3. ``request_hash`` is the lowercase hex SHA-256 of the UTF-8 encoding of that
   string: ``hashlib.sha256(canonical.encode("utf-8")).hexdigest()``.

Consequences that the tests pin down: dictionary insertion order never changes
a hash (keys are sorted), message order does, and two requests that differ
only in excluded fields (model name, session) replay the same recording.

Event shape per interaction::

    {"type": "text_delta", "text": "..."}
    {"type": "tool_call", "id": "...", "name": "...", "args_json": "{...}"}
    {"type": "done", "usage": {"prompt_tokens": 1234, "completion_tokens": 56},
     "finish_reason": "stop" | "tool_calls"}

``finish_reason`` is ``"tool_calls"`` exactly when the interaction contains
tool calls and no further text is expected; otherwise ``"stop"``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from duplex.core.types import Message, ToolSpec

REQUEST_HASH_HEX_LENGTH = 64


class RecordedTextDelta(BaseModel):
    """One streamed text token (or token group)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["text_delta"] = "text_delta"
    text: str = Field(description="The token text.")


class RecordedToolCall(BaseModel):
    """One LLM tool call with JSON-parseable arguments."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["tool_call"] = "tool_call"
    id: str = Field(description="Provider-assigned tool call id.")
    name: str = Field(description="Tool name.")
    args_json: str = Field(description="JSON-encoded arguments, parseable.")

    @field_validator("args_json")
    @classmethod
    def _args_must_parse(cls, value: str) -> str:
        json.loads(value)
        return value


class RecordedDone(BaseModel):
    """Normal stream end: usage and finish reason."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["done"] = "done"
    usage: dict[str, int] = Field(
        default_factory=dict,
        description="Token usage counters, e.g. prompt_tokens and completion_tokens.",
    )
    finish_reason: Literal["stop", "tool_calls"] = Field(
        description="'tool_calls' when the turn ended in tool calls, else 'stop'."
    )


RecordedEvent = Annotated[
    RecordedTextDelta | RecordedToolCall | RecordedDone,
    Field(discriminator="type"),
]


class RecordedInteraction(BaseModel):
    """One line of a recorded-LLM JSONL file."""

    model_config = ConfigDict(extra="forbid")

    request_hash: str = Field(
        min_length=REQUEST_HASH_HEX_LENGTH,
        max_length=REQUEST_HASH_HEX_LENGTH,
        pattern=r"^[0-9a-f]{64}$",
        description="Lowercase hex SHA-256 of the canonical request JSON.",
    )
    events: list[RecordedEvent] = Field(
        min_length=1,
        description="Events to replay, ending in one 'done' event.",
    )

    @field_validator("events")
    @classmethod
    def _ends_with_done(cls, value: list[RecordedEvent]) -> list[RecordedEvent]:
        if not isinstance(value[-1], RecordedDone):
            raise ValueError("the last event of an interaction must be 'done'")
        return value


def canonical_request(
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """The canonical JSON string a request hash is computed over.

    See the module docstring for which fields are included and which are
    excluded; the format is a contract for wave-03 ``RecordedProvider``.
    """
    payload: dict[str, Any] = {
        "messages": [
            {
                "role": message.role,
                "content": message.content,
                "tool_calls": [
                    {"id": call.id, "name": call.name, "args_json": call.args_json}
                    for call in message.tool_calls
                ],
                "tool_call_id": message.tool_call_id,
                "interrupted": message.interrupted,
            }
            for message in messages
        ],
        "tools": [
            {"name": tool.name, "description": tool.description, "parameters": tool.parameters}
            for tool in tools
        ],
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        },
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def request_hash(
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """The lowercase hex SHA-256 of :func:`canonical_request` (see docstring)."""
    canonical = canonical_request(
        messages,
        tools,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_recorded_jsonl(text: str) -> list[RecordedInteraction]:
    """Parse a recorded-LLM JSONL document; one interaction per non-empty line."""
    interactions: list[RecordedInteraction] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        data: Mapping[str, Any] = json.loads(line)
        try:
            interactions.append(RecordedInteraction.model_validate(data))
        except ValueError as exc:
            raise ValueError(f"line {line_number}: {exc}") from exc
    return interactions


def dump_recorded_jsonl(interactions: Iterable[RecordedInteraction]) -> str:
    """Serialize interactions to deterministic JSONL (sorted keys, one line each)."""
    lines = [
        json.dumps(interaction.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        for interaction in interactions
    ]
    return "".join(f"{line}\n" for line in lines)
