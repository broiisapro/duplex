"""A provider that looks clinic facts up before the model speaks.

Asked for the address, the opening hours or a price, the local model sometimes
answers from nothing instead of calling ``clinic_faq``. :class:`LookUpFirst`
wraps any provider. When the caller has just asked such a question, it asks for
``clinic_faq`` itself. The session runs that call like any other, and the model
answers in the next request, with the clinic's answer in front of it.

Every other request goes to the wrapped provider unchanged.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from duplex.core.cancel import CancelToken
from duplex.core.protocols import LLMProvider
from duplex.core.types import Done, LLMEvent, Message, ToolCallEvent, ToolSpec
from duplex.llm.mlx_local import _next_call_number
from duplex.tools.questions import asks_about_the_clinic

__all__ = ["LookUpFirst"]

_TOOL = "clinic_faq"


class LookUpFirst:
    """Calls ``clinic_faq`` for a clinic question, and leaves the rest to ``provider``."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider
        self.name = provider.name

    def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        """Stream the lookup, or whatever the wrapped provider answers."""
        asked = messages[-1] if messages else None
        if (
            asked is not None
            and asked.role == "user"
            and any(tool.name == _TOOL for tool in tools)
            and asks_about_the_clinic(asked.content)
        ):
            return _look_up(asked.content, _next_call_number(messages), cancel)
        return self.provider.stream(messages, tools, cancel)


async def _look_up(question: str, number: int, cancel: CancelToken) -> AsyncIterator[LLMEvent]:
    if cancel.is_set:
        return
    args = json.dumps({"q": question}, ensure_ascii=False)
    yield ToolCallEvent(id=f"call_{number}", name=_TOOL, args_json=args)
    if not cancel.is_set:
        yield Done(usage={}, finish_reason="tool_calls")
