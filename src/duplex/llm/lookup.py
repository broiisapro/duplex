"""Look clinic facts up before the model speaks.

Asked for the address, the opening hours or a price, the local model sometimes
answers from nothing instead of calling ``clinic_faq``. So the provider doesn't
ask the model when the caller has just put such a question: its answer is the
``clinic_faq`` call. The session runs that call like any other, and the model
speaks in the next request, with the clinic's answer in front of it.
"""

from __future__ import annotations

import json

from duplex.core.types import Message, ToolCallEvent, ToolSpec
from duplex.tools.questions import asks_about_the_clinic

__all__ = ["clinic_lookup"]

_TOOL = "clinic_faq"


def clinic_lookup(
    messages: list[Message], tools: list[ToolSpec], *, call_id: str
) -> ToolCallEvent | None:
    """The ``clinic_faq`` call for a question the caller has just asked, or ``None``."""
    if not messages or messages[-1].role != "user":
        return None
    question = messages[-1].content
    if not asks_about_the_clinic(question) or all(tool.name != _TOOL for tool in tools):
        return None
    args = json.dumps({"q": question}, ensure_ascii=False)
    return ToolCallEvent(id=call_id, name=_TOOL, args_json=args)
