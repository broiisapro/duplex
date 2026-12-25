"""Conversation history with truncation to what the caller actually heard.

FR-1.13: when an assistant turn is interrupted, the conversation history must
store only the words that were played to the caller -- never text the model
wrote but nobody heard. :class:`History` builds the message list an
``LLMProvider`` receives and implements that rule:

* the session begins one assistant turn per committed user turn
  (:meth:`History.begin_assistant_turn`) and feeds it the text pieces in the
  order the LLM produced them (the session appends the :class:`SentenceChunker`
  chunks, so the concatenation is exactly what the TTS speaks);
* tool calls and tool results are recorded in place and always kept: they
  happened, even if the turn was cut short before their follow-up text was
  heard;
* :meth:`History.commit_assistant_turn` takes the ``Playback``'s
  ``played_text`` and, for an interrupted turn, keeps only that prefix -- the
  chunk granularity plus proportional words of a partial chunk -- suffixing the
  last assistant message with an em dash and flagging it ``interrupted``.

One interrupted turn is special: when it was cut off before it made any sound,
the caller doesn't know it existed. What they say next still answers the agent's
last heard words, so :meth:`History.previous_agent_text_played` keeps those and
:meth:`History.last_user_text` returns everything the caller has said since.

Every mutation bumps :attr:`History.version`; the LLM providers compare it to
invalidate their prompt cache when the prefix changes (an interruption changes
the prefix, a normal append extends it).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from duplex.core.types import Message, ToolCall
from duplex.turn.affirm import Affirmation, classify_affirmation

__all__ = ["History"]

#: The suffix marking an assistant message whose playback was cut short.
INTERRUPTED_SUFFIX = "—"


@dataclass(slots=True)
class _Event:
    """One ordered piece of an in-progress assistant turn."""

    kind: Literal["text", "tool_call", "tool_result"]
    text: str = ""
    call: ToolCall | None = None
    call_id: str | None = None
    #: ``False`` for words the caller hears but the model must not see.
    for_model: bool = True


class History:
    """The message list for one session, with played-text truncation.

    ``system_prompt`` is the first message of every request. User turns and
    committed assistant turns are appended as they happen; the methods raise
    ``RuntimeError`` on out-of-order use so a session bug can never silently
    corrupt the context.
    """

    def __init__(self, system_prompt: str) -> None:
        self._system_prompt = system_prompt
        self._messages: list[Message] = []
        self._events: list[_Event] | None = None
        self._turn_id: int | None = None
        self._version = 0
        self._last_played_text = ""
        #: Caller turns since then that got only silence, oldest first.
        self._unheard_answers: list[str] = []

    # -- read-only view ------------------------------------------------------

    @property
    def version(self) -> int:
        """Monotonically increasing; every mutation bumps it by one."""
        return self._version

    @property
    def turn_id(self) -> int | None:
        """The turn id of the in-progress assistant turn, if any."""
        return self._turn_id

    @property
    def in_assistant_turn(self) -> bool:
        """Whether an assistant turn is currently open."""
        return self._events is not None

    def messages_for_llm(self) -> list[Message]:
        """The exact message list the next LLM request receives.

        While an assistant turn is open its events so far (text, tool calls and
        tool results) are rendered after the committed messages: a tool-call
        round's continuation must see -- and answer -- its own tool messages.
        """
        messages = [Message(role="system", content=self._system_prompt), *self._messages]
        if self._events is not None:
            messages.extend(
                self._render(self._events, played_text=self.current_text(), interrupted=False)
            )
        return messages

    def last_user_text(self) -> str:
        """What the caller said since the agent's last words (for ``ToolPolicy``).

        That is the latest user turn, after any turns that got only silence.
        """
        return " ".join([*self._unheard_answers, self._latest_user_turn()])

    def _latest_user_turn(self) -> str:
        for message in reversed(self._messages):
            if message.role == "user":
                return message.content
        return ""

    def previous_agent_text_played(self) -> str:
        """What the caller last heard from the agent, up to its previous turn.

        Empty when that turn ended without a word, unless it was cut off in
        silence and the caller's answer may still be going on.
        """
        return self._last_played_text

    def current_text(self) -> str:
        """The full generated text of the open turn (chunks joined)."""
        if self._events is None:
            return ""
        return " ".join(event.text for event in self._events if event.kind == "text")

    # -- mutations -----------------------------------------------------------

    def set_system_prompt(self, system_prompt: str) -> None:
        """Replace the first message; the conversation so far stays."""
        self._system_prompt = system_prompt
        self._version += 1

    def append_user_turn(self, text: str, *, turn_id: int | None = None) -> None:
        """Append a committed user turn."""
        if self._events is not None:
            msg = "cannot append a user turn while an assistant turn is open"
            raise RuntimeError(msg)
        if turn_id is not None:
            self._turn_id = turn_id
        self._messages.append(Message(role="user", content=text))
        self._version += 1

    def begin_assistant_turn(self, turn_id: int) -> None:
        """Open the assistant turn for ``turn_id``; one per response."""
        if self._events is not None:
            msg = "an assistant turn is already open"
            raise RuntimeError(msg)
        self._events = []
        self._turn_id = turn_id
        self._version += 1

    def append_assistant_text(self, text: str, *, for_model: bool = True) -> None:
        """Append one produced text piece (a chunker chunk) in order.

        ``for_model=False`` is for words the session adds itself, such as the
        filler before a tool. They count as spoken (:meth:`current_text`, the
        played text, where an interruption cuts), but they stay out of the
        messages: in front of a read-back they made the model talk about the
        booking instead of confirming it.
        """
        events = self._require_open()
        if text:
            events.append(_Event(kind="text", text=text, for_model=for_model))
            self._version += 1

    def record_tool_call(self, call: ToolCall) -> None:
        """Record a tool call made during the open assistant turn."""
        events = self._require_open()
        events.append(_Event(kind="tool_call", call=call))
        self._version += 1

    def record_tool_result(self, call_id: str, content: str) -> None:
        """Record the result of a tool call of the open assistant turn."""
        events = self._require_open()
        events.append(_Event(kind="tool_result", text=content, call_id=call_id))
        self._version += 1

    def replace_tool_result(self, call_id: str, content: str) -> None:
        """Set the result of a call from a turn that was cut off before it came."""
        for index in range(len(self._messages) - 1, -1, -1):
            message = self._messages[index]
            if message.role == "tool" and message.tool_call_id == call_id:
                self._messages[index] = replace(message, content=content)
                self._version += 1
                return
        msg = f"no closed turn has a tool call {call_id!r}"
        raise ValueError(msg)

    def commit_assistant_turn(
        self, played_text: str, *, interrupted: bool, silent: bool = False
    ) -> None:
        """Close the open turn, keeping only what the caller heard if cut short.

        For ``interrupted=False`` the whole generated text is committed and
        ``played_text`` must be the full text (the session passes what the
        playback reported). For ``interrupted=True`` only the played prefix is
        kept; tool calls and their results are kept either way. ``silent`` says
        that too little was played for the caller to have answered it, which
        ``played_text`` can't tell: it is also empty when the caller heard most of
        a long first word.
        """
        events = self._require_open()
        committed = self._render(events, played_text=played_text, interrupted=interrupted)
        # A call that never got its result (cut off, or the tool crashed) still
        # needs a tool message, or the next request is malformed.
        self._messages.extend(_append_missing_tool_results(committed))
        if interrupted and silent and self._answer_may_go_on(events):
            line = self._latest_user_turn().strip()
            self._unheard_answers.append(line if line.endswith((".", "!")) else f"{line}.")
        else:
            self._last_played_text = played_text
            self._unheard_answers.clear()
        self._events = None
        self._version += 1

    # -- internals -----------------------------------------------------------

    def _answer_may_go_on(self, events: list[_Event]) -> bool:
        """Whether the caller's next words may still answer the last heard ones.

        Not after a no or a question: those need a reply first. And not when the
        silent turn called a tool that may have made a newer proposal, which the
        caller hasn't heard. Only confirming never makes one.
        """
        proposed = any(
            e.call is not None and not e.call.name.startswith("confirm_") for e in events
        )
        line = self._latest_user_turn()
        return not proposed and "?" not in line and classify_affirmation(line) is not Affirmation.NO

    def _require_open(self) -> list[_Event]:
        if self._events is None:
            msg = "no assistant turn is open; call begin_assistant_turn first"
            raise RuntimeError(msg)
        return self._events

    def _render(
        self, events: list[_Event], *, played_text: str, interrupted: bool
    ) -> list[Message]:
        """Turn the event list into messages, truncating text when interrupted."""
        messages: list[Message] = []
        remaining = played_text if interrupted else None
        truncated = False
        pending: list[str] = []

        def flush(calls: tuple[ToolCall, ...] = ()) -> None:
            nonlocal pending
            messages.append(Message(role="assistant", content=" ".join(pending), tool_calls=calls))
            pending = []

        for event in events:
            if event.kind == "text":
                if truncated:
                    continue
                if remaining is None:
                    if event.for_model:
                        pending.append(event.text)
                    continue
                piece, remaining, cut = _consume(remaining, event.text)
                if piece and event.for_model:
                    pending.append(piece)
                if cut:
                    truncated = True
            elif event.kind == "tool_call":
                assert event.call is not None
                flush(calls=(event.call,))
            else:
                messages.append(
                    Message(role="tool", content=event.text, tool_call_id=event.call_id)
                )

        if pending:
            flush()
        if not interrupted:
            return messages
        return _flag_last_assistant(messages)


def _consume(played: str, piece: str) -> tuple[str, str, bool]:
    """Split one produced piece into (kept, remaining_played, truncated)."""
    if not played:
        return "", played, True
    if played == piece:
        return piece, "", False
    if played.startswith(piece):
        rest = played[len(piece) :]
        if rest[:1].isspace() or not rest:
            return piece, rest.lstrip(), False
    if piece.startswith(played):
        return played, "", True
    # Whitespace-normalisation differences: fall back to the word prefix.
    played_words = played.split()
    piece_words = piece.split()
    shared = 0
    while shared < len(played_words) and shared < len(piece_words):
        if played_words[shared] != piece_words[shared]:
            break
        shared += 1
    if shared == 0:
        return "", "", True
    kept = " ".join(piece_words[:shared])
    if shared == len(piece_words):
        return kept, "", shared < len(played_words)
    return kept, "", True


def _flag_last_assistant(messages: list[Message]) -> list[Message]:
    """Suffix and flag the last assistant message of an interrupted turn."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.role != "assistant":
            continue
        content = f"{message.content} {INTERRUPTED_SUFFIX}" if message.content else ""
        messages[index] = replace(message, content=content, interrupted=True)
        break
    return messages


def _append_missing_tool_results(messages: list[Message]) -> list[Message]:
    """Give every kept tool call a tool message, in place, when cut short."""
    answered = {message.tool_call_id for message in messages if message.role == "tool"}
    rebuilt: list[Message] = []
    for message in messages:
        rebuilt.append(message)
        if message.role != "assistant":
            continue
        rebuilt.extend(
            Message(
                role="tool",
                content="[interrupted before the result was ready]",
                tool_call_id=call.id,
            )
            for call in message.tool_calls
            if call.id not in answered
        )
    return rebuilt
