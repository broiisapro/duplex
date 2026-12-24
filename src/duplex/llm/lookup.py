"""Look clinic facts up before the model speaks.

Asked for the address, the opening hours or a price, the local model sometimes
answers from nothing instead of calling ``clinic_faq``. So the provider doesn't
ask the model when the caller has just put such a question: its answer is the
``clinic_faq`` call. The session runs that call like any other.

The result has a finished sentence to say. If the question was all the caller
said, the provider says that sentence itself: at once, and word for word. The
model would first have to read its whole prompt, which takes seconds at the
start of a call. If the caller also said "yes" or asked for an appointment, the
model takes over, with the clinic's answer in front of it.
"""

from __future__ import annotations

import json

from duplex.core.types import Message, ToolCallEvent, ToolSpec
from duplex.tools.questions import asks_about_the_clinic, asks_only_about_the_clinic

__all__ = ["clinic_answer", "clinic_lookup"]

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


def clinic_answer(messages: list[Message]) -> str | None:
    """What to say after the lookup, or ``None`` when the model has to answer."""
    if len(messages) < 3:
        return None
    asked, called, result = messages[-3:]
    if (
        (asked.role, called.role, result.role) != ("user", "assistant", "tool")
        or [(call.id, call.name) for call in called.tool_calls] != [(result.tool_call_id, _TOOL)]
        or not asks_only_about_the_clinic(asked.content)
    ):
        return None
    try:
        found = json.loads(result.content)
    except ValueError:
        return None
    said = found.get("read_out") if isinstance(found, dict) else None
    return said if isinstance(said, str) and said else None
