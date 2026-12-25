"""Committed-fixture replay and record mode for the LLM providers (PRD FR-1.7).

``evals/fixtures/llm/*.jsonl`` (schema :mod:`duplex.schemas.recorded_llm`) make
the eval suite deterministic: every interaction is keyed by a hash of the
provider-independent request. :class:`RecordedProvider` replays a fixture;
:class:`RecordingProvider` wraps any provider and appends new interactions, so

    DUPLEX_LLM_RECORD=1 duplex serve        # records
    DUPLEX_LLM_PROVIDER=recorded duplex-eval run --suite ci   # replays

use one file format and one hashing rule (the frozen contract in the schema
module). Unknown hashes fail loudly instead of silently generating: a fixture
miss must be visible in CI, never papered over.

Sampling values participate in the hash (``temperature``, ``top_p``,
``max_tokens``; ``None`` means "the provider's own default"), so the recorder
and the replayer are constructed with the same values — the provider factory
owns that pairing.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Final, Literal, cast

from duplex.core.cancel import CancelToken
from duplex.core.protocols import LLMProvider
from duplex.core.types import (
    Done,
    LLMEvent,
    Message,
    TextDelta,
    ToolCallEvent,
    ToolCallStarted,
    ToolSpec,
)
from duplex.schemas.recorded_llm import (
    RecordedDone,
    RecordedEvent,
    RecordedInteraction,
    RecordedTextDelta,
    RecordedToolCall,
    parse_recorded_jsonl,
    request_hash,
)

__all__ = ["RecordedProvider", "RecordedRequestNotFound", "RecordingProvider"]

#: JSONL files in a fixture directory are read in this order.
_FIXTURE_GLOB: Final[str] = "*.jsonl"


class RecordedRequestNotFound(LookupError):
    """No recorded interaction matches the request hash."""


class RecordedProvider:
    """Replay :class:`~duplex.schemas.recorded_llm.RecordedInteraction` fixtures.

    ``path_or_dir`` is one JSONL file or a directory whose ``*.jsonl`` files
    are all loaded (sorted by name). Duplicate hashes are allowed only when
    their events are identical; conflicting duplicates raise at load time.
    ``stream()`` looks the request hash up and replays the stored events,
    honouring ``cancel`` before every event. Unknown hashes raise
    :class:`RecordedRequestNotFound` naming the hash and the fixture searched.
    """

    name = "recorded"

    def __init__(
        self,
        path_or_dir: str | Path,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self._source = Path(path_or_dir)
        self._temperature = temperature
        self._top_p = top_p
        self._max_tokens = max_tokens
        self._interactions = _load_fixtures(self._source)

    @property
    def source(self) -> Path:
        """The file or directory this provider replays."""
        return self._source

    @property
    def hashes(self) -> tuple[str, ...]:
        """The request hashes this provider can replay, in sorted order."""
        return tuple(sorted(self._interactions))

    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        cancel: CancelToken,
    ) -> AsyncIterator[LLMEvent]:
        """Replay the interaction recorded for this exact request."""
        return self._stream(messages, tools, cancel)

    async def _stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        cancel: CancelToken,
    ) -> AsyncIterator[LLMEvent]:
        if _is_cancelled(cancel):
            return
        key = request_hash(
            messages,
            tools,
            temperature=self._temperature,
            top_p=self._top_p,
            max_tokens=self._max_tokens,
        )
        interaction = self._interactions.get(key)
        if interaction is None:
            raise RecordedRequestNotFound(_missing_message(key, self._source, self._interactions))
        for event in interaction.events:
            if _is_cancelled(cancel):
                return
            yield _to_core_event(event)


class RecordingProvider:
    """Wrap a provider and append every completed interaction to ``out_path``.

    Transparent: ``name``, events and exceptions are the wrapped provider's.
    Interactions are appended only when the stream ends with
    :class:`~duplex.core.types.Done`; a cancelled stream is not recorded (its
    transcript is partial and would replay as a different turn). The file is
    created on first use, with parent directories. Replaying the file again
    never rewrites it — use a new path for a new run.
    """

    def __init__(
        self,
        inner: LLMProvider,
        out_path: str | Path,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self._inner = inner
        self._out_path = Path(out_path)
        self._temperature = temperature
        self._top_p = top_p
        self._max_tokens = max_tokens
        #: The wrapped provider's name — recording does not change identity.
        self.name = inner.name

    @property
    def inner(self) -> LLMProvider:
        """The wrapped provider."""
        return self._inner

    @property
    def out_path(self) -> Path:
        """Where new interactions are appended."""
        return self._out_path

    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        cancel: CancelToken,
    ) -> AsyncIterator[LLMEvent]:
        """Stream from the wrapped provider and record the finished interaction."""
        return self._stream(messages, tools, cancel)

    async def _stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        cancel: CancelToken,
    ) -> AsyncIterator[LLMEvent]:
        recorded: list[RecordedEvent] = []
        complete = False
        async for event in self._inner.stream(messages, tools, cancel):
            if isinstance(event, Done):
                complete = True
                recorded.append(_done_event(event, recorded))
            elif not isinstance(event, ToolCallStarted):  # the whole call follows
                recorded.append(_to_recorded_event(event))
            yield event
        if not complete:
            return
        key = request_hash(
            messages,
            tools,
            temperature=self._temperature,
            top_p=self._top_p,
            max_tokens=self._max_tokens,
        )
        _append_interaction(
            self._out_path,
            RecordedInteraction(request_hash=key, events=recorded),
        )


def _is_cancelled(cancel: CancelToken) -> bool:
    """Read the token through a call so static analysis never elides the check."""
    return cancel.is_set


def _load_fixtures(source: Path) -> dict[str, RecordedInteraction]:
    paths = _fixture_paths(source)
    interactions: dict[str, RecordedInteraction] = {}
    origins: dict[str, Path] = {}
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            msg = f"cannot read recorded-LLM fixture {path}"
            raise FileNotFoundError(msg) from exc
        for interaction in parse_recorded_jsonl(text):
            key = interaction.request_hash
            existing = interactions.get(key)
            if existing is None:
                interactions[key] = interaction
                origins[key] = path
                continue
            if existing.model_dump(mode="json") != interaction.model_dump(mode="json"):
                msg = f"conflicting recordings for request hash {key}: {origins[key]} and {path}"
                raise ValueError(msg)
    return interactions


def _fixture_paths(source: Path) -> list[Path]:
    if source.is_dir():
        paths = sorted(source.glob(_FIXTURE_GLOB))
        if not paths:
            msg = f"no {_FIXTURE_GLOB} files in recorded-LLM fixture directory {source}"
            raise FileNotFoundError(msg)
        return paths
    if source.is_file():
        return [source]
    msg = f"recorded-LLM fixture {source} does not exist"
    raise FileNotFoundError(msg)


def _to_core_event(event: RecordedEvent) -> LLMEvent:
    if isinstance(event, RecordedTextDelta):
        return TextDelta(event.text)
    if isinstance(event, RecordedToolCall):
        return ToolCallEvent(id=event.id, name=event.name, args_json=event.args_json)
    return Done(usage=dict(event.usage), finish_reason=event.finish_reason)


def _to_recorded_event(event: LLMEvent) -> RecordedEvent:
    if isinstance(event, TextDelta):
        return RecordedTextDelta(text=event.text)
    assert isinstance(event, ToolCallEvent)  # Done is handled by _done_event
    return RecordedToolCall(id=event.id, name=event.name, args_json=event.args_json)


def _done_event(event: Done, recorded: Sequence[RecordedEvent]) -> RecordedDone:
    finish_reason: Literal["stop", "tool_calls"]
    if event.finish_reason in ("stop", "tool_calls"):
        finish_reason = cast("Literal['stop', 'tool_calls']", event.finish_reason)
    elif any(isinstance(item, RecordedToolCall) for item in recorded):
        finish_reason = "tool_calls"
    else:
        finish_reason = "stop"
    return RecordedDone(
        usage={str(key): int(value) for key, value in event.usage.items()},
        finish_reason=finish_reason,
    )


def _append_interaction(path: Path, interaction: RecordedInteraction) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(interaction.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{line}\n")


def _missing_message(
    key: str,
    source: Path,
    interactions: dict[str, RecordedInteraction],
) -> str:
    return (
        f"no recorded LLM interaction for request hash {key} in {source} "
        f"({len(interactions)} interaction(s) loaded); record it with "
        f"DUPLEX_LLM_RECORD=1 and point DUPLEX_LLM_FIXTURES at this file"
    )
