"""Incremental parser for Qwen3's ``<tool_call>`` blocks (PRD FR-1.7).

The 4B model emits tool calls as raw tags inside its token stream::

    <tool_call>
    {"name": "find_slots", "arguments": {"service": "initial_assessment", "day": "tuesday"}}
    </tool_call>

``ToolCallParser`` consumes that stream incrementally. Text outside the tags
becomes :class:`~duplex.core.types.TextDelta`s and each complete block becomes
a :class:`~duplex.core.types.ToolCallEvent`; a suffix that could still grow
into the opening tag is buffered, so a partial tag is **never** spoken. The
block's ``arguments`` are re-serialized with sorted keys, so ``args_json`` is
deterministic (the recorded-fixture hash and the tool-call history depend on
it). Malformed payloads get exactly one repair attempt — trailing commas,
single quotes, unclosed strings and unbalanced braces — and then raise
:class:`ToolCallParseError` instead of yielding a call the model never made.

Call ids are ``call_<n>``, numbered from ``first_id`` (default 1); a provider
continues from the highest number in the conversation, so ids stay unique and
deterministic. One ``ToolCallParser`` instance belongs to one token stream.

The local model sometimes writes a call out as text, ``confirm_booking({...})`` or
``end_call{}``.
With ``tool_names`` given, that is parsed as the call it is: a caller must never
hear it.

With ``announce``, a :class:`~duplex.core.types.ToolCallStarted` comes as soon as the
name of an offered tool is complete, long before the arguments are.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Final

from duplex.core.types import LLMEvent, TextDelta, ToolCallEvent, ToolCallStarted

__all__ = [
    "CLOSE_TAG",
    "OPEN_TAG",
    "ToolCallParseError",
    "ToolCallParser",
    "parse_tool_calls",
    "repair_json_payload",
]

OPEN_TAG: Final[str] = "<tool_call>"
CLOSE_TAG: Final[str] = "</tool_call>"

#: The start of a block, up to the end of the tool's name.
_NAMED: Final[re.Pattern[str]] = re.compile(r'\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TRAILING_COMMA: Final[re.Pattern[str]] = re.compile(r",\s*(?=[}\]])")


class ToolCallParseError(ValueError):
    """A tool-call block that is not valid JSON, even after one repair attempt.

    ``raw`` is the block's content exactly as generated; ``repaired`` is the
    text the repair produced (``None`` when JSON parsed first time, which
    cannot happen for a raised error — kept for callers that log both).
    """

    def __init__(self, message: str, *, raw: str, repaired: str | None = None) -> None:
        super().__init__(message)
        self.raw = raw
        self.repaired = repaired


class ToolCallParser:
    """One token stream's ``<tool_call>`` parser with deterministic ids.

    ``feed(text)`` returns the events the new text produced (possibly none).
    A trailing partial opening tag stays buffered until more text arrives;
    ``flush()`` ends the stream, parses a still-open block if it has content,
    and drops an unterminated partial tag (a truncated tag is generation
    noise, not speech).
    """

    def __init__(
        self, *, first_id: int = 1, tool_names: Iterable[str] = (), announce: bool = False
    ) -> None:
        if first_id < 1:
            msg = f"first_id must be >= 1 (got {first_id})"
            raise ValueError(msg)
        self._next_id = first_id
        self._pending = ""
        self._inside: str | None = None
        self._names = tuple(tool_names)
        choices = "|".join(map(re.escape, self._names))
        self._written_re = re.compile(rf"\b({choices})\s*([({{])") if choices else None
        #: The tool whose written-out call is being read, and what came from its bracket on.
        self._written: tuple[str, str] | None = None
        self._announce = announce
        #: Whether the call that is being read has been announced.
        self._announced = False
        #: Whether the text passed on so far ends inside a word.
        self._mid_word = False

    @property
    def next_id(self) -> int:
        """The number the next :class:`ToolCallEvent` will use."""
        return self._next_id

    def feed(self, text: str) -> list[LLMEvent]:
        """Consume one chunk of generated text; return the events it completed."""
        self._pending += text
        events: list[LLMEvent] = []
        while True:
            if self._written is not None:
                name, arguments = self._written
                arguments += self._pending
                self._pending = ""
                end = _closing_bracket(arguments)
                if end is None:
                    self._written = (name, arguments)
                    return events
                self._written = None
                self._pending = arguments[end + 1 :]
                events.append(self._parse_written(name, arguments[: end + 1]))
                continue
            if self._inside is None:
                index = self._pending.find(OPEN_TAG)
                call = self._find_written()
                if call is not None and (index < 0 or call.start() < index):
                    _emit_text(events, self._pending[: call.start()])
                    self._mid_word = False
                    self._written = (call[1], call[2])
                    self._start(events, call[1])
                    self._pending = self._pending[call.end() :]
                    continue
                if index >= 0:
                    _emit_text(events, self._pending[:index])
                    self._mid_word = False
                    self._inside = ""
                    self._announced = False
                    self._pending = self._pending[index + len(OPEN_TAG) :]
                    continue
                hold = max(_partial_tag_length(self._pending), self._partial_name_length())
                cut = len(self._pending) - hold
                _emit_text(events, self._pending[:cut])
                if cut:
                    self._mid_word = re.match(r"\w", self._pending[cut - 1]) is not None
                self._pending = self._pending[cut:]
                return events
            combined = f"{self._inside}{self._pending}"
            if not self._announced and (named := _NAMED.match(combined)) is not None:
                self._start(events, named[1])
            index = combined.find(CLOSE_TAG)
            if index < 0:
                self._inside = combined
                self._pending = ""
                return events
            content = combined[:index]
            self._inside = None
            self._pending = combined[index + len(CLOSE_TAG) :]
            if content.strip():
                events.append(self._parse_block(content))

    def flush(self) -> list[LLMEvent]:
        """End the stream: resolve an open block and drop partial tags."""
        events: list[LLMEvent] = []
        if self._inside is not None:
            content, self._inside = self._inside, None
            if content.strip():
                events.append(self._parse_block(content))
        elif self._written is not None:
            (name, arguments), self._written = self._written, None
            events.append(self._parse_written(name, arguments))
        elif self._pending.strip() in self._names and self._partial_name_length():
            # The name alone. No caller says "get_services", so it's a call too.
            events.append(self._parse_written(self._pending.strip(), ""))
        elif not _partial_tag_length(self._pending):
            _emit_text(events, self._pending)  # held back in case it became a call
        self._pending = ""
        return events

    def _start(self, events: list[LLMEvent], name: str) -> None:
        self._announced = True
        if self._announce and name in self._names:
            events.append(ToolCallStarted(name))

    def _find_written(self) -> re.Match[str] | None:
        """The first ``name(`` in the text; the end of a longer word is no name."""
        if self._written_re is None:
            return None
        matches = self._written_re.finditer(self._pending)
        return next((m for m in matches if m.start() or not self._mid_word), None)

    def _partial_name_length(self) -> int:
        """Length of the last word if it may still become a written-out call."""
        match = re.search(r"\b(\w+)(\s*)$", self._pending)
        if match is None or (self._mid_word and match.start() == 0):
            return 0
        word, space = match.groups()
        begins = any(name == word or (not space and name.startswith(word)) for name in self._names)
        return len(match[0]) if begins else 0

    def _parse_written(self, name: str, arguments: str) -> ToolCallEvent:
        """``name({...})`` or ``name{...}`` in plain text: the same call, without the tags."""
        if arguments.startswith("("):
            arguments = arguments[1:].removesuffix(")")
        return self._parse_block(f'{{"name": "{name}", "arguments": {arguments.strip() or "{}"}}}')

    def _parse_block(self, content: str) -> ToolCallEvent:
        payload = content.strip()
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as first_error:
            repaired = _repair_json(payload)
            try:
                parsed = json.loads(repaired)
            except json.JSONDecodeError as second_error:
                msg = (
                    f"tool-call payload is not JSON-parseable after one repair attempt: "
                    f"{second_error}"
                )
                raise ToolCallParseError(msg, raw=content, repaired=repaired) from first_error
        name, arguments = _split_payload(parsed, raw=content)
        event = ToolCallEvent(
            id=f"call_{self._next_id}",
            name=name,
            args_json=json.dumps(arguments, sort_keys=True, ensure_ascii=False),
        )
        self._next_id += 1
        return event


def parse_tool_calls(text: str, *, first_id: int = 1) -> list[LLMEvent]:
    """Parse a complete response in one call (convenience for tests and tools)."""
    parser = ToolCallParser(first_id=first_id)
    return [*parser.feed(text), *parser.flush()]


def repair_json_payload(text: str) -> str:
    """One best-effort repair pass over a malformed tool-call payload.

    Shared with the remote provider, whose tool-call arguments arrive as a
    JSON string that may need the same repairs the streamed parser applies.
    """
    return _repair_json(text)


def _closing_bracket(text: str) -> int | None:
    """Index of the bracket that closes the first one, ignoring those inside strings."""
    opening = text[0]
    closing = ")" if opening == "(" else "}"
    depth, in_string, escaped = 0, False, False
    for index, character in enumerate(text):
        if in_string:
            in_string = escaped or character != '"'
            escaped = character == "\\" and not escaped
        elif character == '"':
            in_string = True
        elif character == opening:
            depth += 1
        elif character == closing:
            depth -= 1
            if depth == 0:
                return index
    return None


def _emit_text(events: list[LLMEvent], text: str) -> None:
    if text:
        events.append(TextDelta(text))


def _partial_tag_length(text: str) -> int:
    """Longest suffix of ``text`` that is a proper prefix of ``OPEN_TAG``."""
    for length in range(min(len(text), len(OPEN_TAG) - 1), 0, -1):
        if text.endswith(OPEN_TAG[:length]):
            return length
    return 0


def _split_payload(parsed: object, *, raw: str) -> tuple[str, dict[str, object]]:
    if not isinstance(parsed, dict):
        msg = f"tool-call payload must be a JSON object, got {type(parsed).__name__}"
        raise ToolCallParseError(msg, raw=raw)
    name = parsed.get("name")
    if not isinstance(name, str) or not name.strip():
        msg = "tool-call payload has no non-empty 'name' string"
        raise ToolCallParseError(msg, raw=raw)
    arguments = parsed.get("arguments", {})
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        msg = f"tool-call 'arguments' must be a JSON object, got {type(arguments).__name__}"
        raise ToolCallParseError(msg, raw=raw)
    return name.strip(), arguments


def _repair_json(text: str) -> str:
    """One best-effort repair pass over a malformed tool-call payload."""
    repaired = text.strip()
    if repaired.startswith("```"):
        repaired = repaired.strip("`")
        if repaired.startswith("json"):
            repaired = repaired[len("json") :]
        repaired = repaired.strip()
    if '"' not in repaired:
        repaired = repaired.replace("'", '"')
    repaired = _TRAILING_COMMA.sub("", repaired)
    repaired = _close_truncated(repaired)
    return _TRAILING_COMMA.sub("", repaired)


def _close_truncated(text: str) -> str:
    """Close an unterminated string and any unbalanced ``{`` / ``[`` at the end."""
    text = _close_open_string(text)
    closers: list[str] = []
    in_string = False
    escaped = False
    for character in text:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            closers.append("}")
        elif character == "[":
            closers.append("]")
        elif character in "}]" and closers and closers[-1] == character:
            closers.pop()
    return text + "".join(reversed(closers))


def _close_open_string(text: str) -> str:
    in_string = False
    escaped = False
    for character in text:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
    return f'{text}"' if in_string else text
