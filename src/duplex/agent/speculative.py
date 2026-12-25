"""A reply that is started before the end of the caller's turn is decided.

During the silence after a caller's words the session still has to find out
whether they're done, and then waits for the recogniser's final. The model can
use that time: it starts on the latest partial transcript. The events are only
kept here. Nothing is spoken, no tool runs and nothing enters the history
until the turn is committed and :meth:`EarlyReply.answers` says that the
request is the one the turn would have made. Otherwise the reply is dropped.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Sequence
from typing import Final

from duplex.core.cancel import CancelToken
from duplex.core.protocols import LLMProvider
from duplex.core.types import Done, LLMEvent, Message, ToolSpec

__all__ = ["EarlyReply", "same_words"]

#: More events than one reply has (256 tokens at most). A model that goes on and
#: on has to wait here until its answer is used.
MAX_WAITING_EVENTS: Final = 512

_WORD: Final = re.compile(r"[\w']+")


def same_words(first: str, second: str) -> bool:
    """Whether two transcripts differ only in capitals and punctuation."""
    return _WORD.findall(first.lower()) == _WORD.findall(second.lower())


class EarlyReply:
    """One request to the model whose answer may never be used."""

    def __init__(
        self,
        llm: LLMProvider,
        history: Sequence[Message],
        text: str,
        tools: list[ToolSpec],
        hint: Sequence[Message] = (),
    ) -> None:
        self.text = text
        self._history = list(history)
        self._hint = list(hint)
        self._cancel = CancelToken()
        self._events: asyncio.Queue[LLMEvent | Exception | None] = asyncio.Queue(
            maxsize=MAX_WAITING_EVENTS
        )
        self._tokens = 0
        messages = [*self._history, Message(role="user", content=text), *self._hint]
        self.task = asyncio.create_task(
            self._read(llm.stream(messages, tools, self._cancel)), name="duplex-early-reply"
        )

    @property
    def tokens(self) -> int:
        """Tokens generated so far, as far as the model has reported them."""
        return self._tokens

    def answers(self, messages: Sequence[Message]) -> bool:
        """Whether this is the reply to ``messages``."""
        at = len(self._history)  # where the caller's words are
        return (
            list(messages[:at]) == self._history
            and list(messages[at + 1 :]) == self._hint
            and len(messages) > at
            and messages[at].role == "user"
            and same_words(messages[at].content, self.text)
        )

    async def events(self) -> AsyncIterator[LLMEvent]:
        """What the model has said so far, and then the rest as it comes."""
        try:
            while (event := await self._events.get()) is not None:
                if isinstance(event, Exception):
                    raise event
                yield event
        finally:
            self.drop()

    def drop(self) -> None:
        """Stop the model. Never waits: a stuck one must not hold up the call."""
        self._cancel.set()
        self.task.cancel()
        if self._events.full():
            self._events.get_nowait()
        self._events.put_nowait(None)  # wakes a turn that is waiting for the next word

    async def _read(self, stream: AsyncIterator[LLMEvent]) -> None:
        try:
            async for event in stream:
                if isinstance(event, Done):
                    self._tokens = event.usage.get("completion_tokens", self._tokens)
                else:
                    self._tokens += 1
                await self._events.put(event)
        except Exception as error:
            if not self._cancel.is_set:
                await self._events.put(error)
        await self._events.put(None)
