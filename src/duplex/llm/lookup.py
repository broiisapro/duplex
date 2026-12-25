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

The same goes for the first search of a call, when the caller named a service and a
day and nothing else: the provider makes the ``find_slots`` call itself and says the
sentence that comes back. Everything after that is up to the model.

And for a booking reference the caller reads out: the model misheard French ones, and
after finding a booking it asked "Shall I cancel it?" without a proposal, so that the
yes confirmed nothing. The provider calls ``get_booking``, and ``propose_cancellation``
if that is what the caller asked for. Neither changes a booking.
"""

from __future__ import annotations

import json
from typing import Any

from duplex.core.types import Message, ToolCallEvent, ToolSpec
from duplex.tools.questions import asks_about_the_clinic, asks_only_about_the_clinic
from duplex.tools.references import spoken_reference, wants_to_cancel
from duplex.tools.search_request import may_be_about_a_booking, search_request

__all__ = ["clinic_answer", "clinic_lookup"]

_TOOL = "clinic_faq"
_SEARCH = "find_slots"
_LOOK_UP = "get_booking"
_CANCEL = "propose_cancellation"
#: Tools that say nothing about an appointment of this caller.
_GENERAL_TOOLS = frozenset({_TOOL, "get_services"})


def clinic_lookup(
    messages: list[Message], tools: list[ToolSpec], *, call_id: str
) -> ToolCallEvent | None:
    """The call that answers what the caller has just said, or ``None`` to ask the model."""
    if not messages:
        return None
    names = {tool.name for tool in tools}
    if messages[-1].role == "tool" and _CANCEL in names:
        booking_id = _to_cancel(messages)
        return None if booking_id is None else _about_booking(call_id, _CANCEL, booking_id)
    if messages[-1].role != "user":
        return None
    if _LOOK_UP in names and (reference := spoken_reference(messages[-1].content)) is not None:
        if not _was_called(messages, _LOOK_UP, reference):
            return _about_booking(call_id, _LOOK_UP, reference)
        return None
    if _SEARCH in names and (search := _first_search(messages)) is not None:
        args = json.dumps(search, ensure_ascii=False)
        return ToolCallEvent(id=call_id, name=_SEARCH, args_json=args)
    question = messages[-1].content
    if not asks_about_the_clinic(question) or _TOOL not in names:
        return None
    args = json.dumps({"q": question}, ensure_ascii=False)
    return ToolCallEvent(id=call_id, name=_TOOL, args_json=args)


def _about_booking(call_id: str, tool: str, booking_id: str) -> ToolCallEvent:
    return ToolCallEvent(id=call_id, name=tool, args_json=json.dumps({"booking_id": booking_id}))


def _was_called(messages: list[Message], tool: str, booking_id: str) -> bool:
    return any(
        call.name == tool and _loads(call.args_json).get("booking_id") == booking_id
        for message in messages
        for call in message.tool_calls
    )


def _to_cancel(messages: list[Message]) -> str | None:
    """The booking that was just looked up, if the caller asked to cancel it.

    The wish and the reference often come in two turns, so the last two count.
    """
    *_, called, result = [Message(role="assistant", content=""), *messages]
    if [(call.id, call.name) for call in called.tool_calls] != [(result.tool_call_id, _LOOK_UP)]:
        return None
    booking = _loads(result.content)
    booking_id = booking.get("booking_id")
    if booking.get("status") != "booked" or not isinstance(booking_id, str):
        return None
    said = [message.content for message in messages if message.role == "user"][-2:]
    if not wants_to_cancel(" . ".join(said)) or _was_called(messages, _CANCEL, booking_id):
        return None
    return booking_id


def _loads(text: str) -> dict[str, Any]:
    try:
        loaded = json.loads(text)
    except ValueError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _first_search(messages: list[Message]) -> dict[str, str] | None:
    """The search that the caller's last words ask for, if nothing came before it.

    Later in a booking the same words may be a move or an answer to a proposal.
    """
    *before, asked = messages
    for message in before:
        if any(call.name not in _GENERAL_TOOLS for call in message.tool_calls):
            return None
        if message.role == "user" and may_be_about_a_booking(message.content):
            return None
    return search_request(asked.content)


def clinic_answer(messages: list[Message]) -> str | None:
    """What to say after the lookup, or ``None`` when the model has to answer."""
    if len(messages) < 3:
        return None
    asked, called, result = messages[-3:]
    if (asked.role, called.role, result.role) != ("user", "assistant", "tool"):
        return None
    calls = [(call.id, call.name) for call in called.tool_calls]
    if calls == [(result.tool_call_id, _SEARCH)]:
        # Only our own search: its arguments are exactly the caller's words.
        search = _first_search(messages[:-2])
        if (
            search is None
            or json.dumps(search, ensure_ascii=False) != called.tool_calls[0].args_json
        ):
            return None
    elif calls != [(result.tool_call_id, _TOOL)] or not asks_only_about_the_clinic(asked.content):
        return None
    said = _loads(result.content).get("read_out")
    return said if isinstance(said, str) and said else None
