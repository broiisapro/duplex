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

Two answers to "cancel it" don't need the model either. Without a yes, after a
cancellation was read back, the question is asked again: the model once answered "yes"
instead, and the caller's real yes then had nothing to agree to. And while a time was
only offered there is nothing to cancel: the model made a reference up.
"""

from __future__ import annotations

import json
import re
from typing import Any, Final

from duplex.core.types import Message, ToolCallEvent, ToolSpec
from duplex.tools.french import plain_words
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
#: While only these were called, nothing is booked in this call.
_BEFORE_BOOKING = _GENERAL_TOOLS | {_SEARCH}

_DAY: Final = (
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday"
    r"|lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche)"
)
#: "Cancel it.", as the whole of the caller's last sentence. A yes in front of it is an
#: answer, and any word more may be another wish.
_CANCEL_IT: Final = re.compile(
    r"(?:(?:please|just|can you|could you|i (?:have|need|want) to|i d like to) )*cancel"
    rf" (?:it|that|this|(?:the|my|that|this) (?:(?P<day>{_DAY}) )?(?:appointment|booking|one))"
    r"(?: (?:please|now|for me))*"
    r"|(?:(?:pouvez vous|je (?:veux|voudrais|dois)|finalement) )*(?:l )?annule[rz]?"
    r"(?: (?:le|la|ca|cela|(?:le|mon|ce) rendez vous))?"
    rf"(?: de (?P<jour>{_DAY}))?(?: s il (?:vous|te) plait)?"
)
#: The caller may have an appointment from before this call.
_HAS_ONE: Final = re.compile(
    r"\b(?:already|reference|(?:have|had|got|made|there s) an? (?:\w+ ){0,2}(?:appointment|booking)"
    r"|deja|mon rendez vous|j (?:ai|avais) (?:un|pris) (?:un )?rendez vous)\b"
)
_NOTHING_BOOKED: Final = (
    "Nothing is booked yet, so there's nothing to cancel. Is there anything else I can help with?"
)
_NOTHING_BOOKED_FR: Final = (
    "Rien n'est encore réservé, il n'y a donc rien à annuler. Puis-je vous aider avec autre chose ?"
)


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
    """What to say without the model, or ``None`` when it has to answer."""
    if messages and messages[-1].role == "user":
        return _answer_to_cancel(messages)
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


def _answer_to_cancel(messages: list[Message]) -> str | None:
    """The answer to a bare "cancel it" that the clinic's results leave no doubt about."""
    *before, last = messages
    sentences = [plain_words(part) for part in re.split(r"[.!?;]+", last.content)]
    sentences = [sentence for sentence in sentences if sentence]
    wish = _CANCEL_IT.fullmatch(sentences[-1]) if sentences else None
    if wish is None or not wants_to_cancel(sentences[-1]):
        return None
    results = _results(before)
    if results and results[-1][0] == _CANCEL and len(sentences) == 1:
        return _ask_again(results[-1][1], wish["day"] or wish["jour"])
    # "The appointment" may be one from before this call.
    names_one = re.search(r"\b(?:appointment|booking|rendez vous)\b", sentences[-1]) is not None
    said = [message.content for message in before if message.role == "user"] + sentences[:-1]
    talked_of_one = any(
        may_be_about_a_booking(words) or _HAS_ONE.search(plain_words(words)) for words in said
    )
    offered = any(
        name == _SEARCH and ("proposal_id" in result or "options" in result)
        for name, result in results
    )
    if names_one or talked_of_one or not offered or not {n for n, _ in results} <= _BEFORE_BOOKING:
        return None
    return _NOTHING_BOOKED_FR if "annul" in sentences[-1] else _NOTHING_BOOKED


def _ask_again(proposal: dict[str, Any], day: str | None) -> str | None:
    """The question about a cancellation that was proposed, once more."""
    summary = proposal.get("summary")
    if not isinstance(summary, str) or "proposal_id" not in proposal:
        return None
    said = proposal.get("read_out")
    question = said if isinstance(said, str) and said else f"I'd {summary}. Shall I go ahead?"
    return question if day is None or day in question.lower() else None


def _results(messages: list[Message]) -> list[tuple[str, dict[str, Any]]]:
    """Every tool call with its result, oldest first."""
    names = {call.id: call.name for message in messages for call in message.tool_calls}
    return [
        (names.get(message.tool_call_id or "", ""), _loads(message.content))
        for message in messages
        if message.role == "tool"
    ]
