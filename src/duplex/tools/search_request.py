"""Recognise a caller who asks for a service on a day, and for nothing else.

"I'd like an initial assessment next Tuesday afternoon" can only mean a search.
Left to the local model, the first step depended on chance, even on the date in
its prompt: it listed all services first, or asked for a time.

Every word of the turn has to be understood. One that isn't ("with Priya", "or",
"my", "after three", "not") leaves the turn to the model. So does a turn that may
be about a booking there is already.
"""

from __future__ import annotations

import re
from typing import Final

from duplex.asr.normalize import normalize_en
from duplex.tools.answers import spoken_time

__all__ = ["may_be_about_a_booking", "search_request"]

_SERVICES: Final = (
    ("initial_assessment", r"initial assessment"),
    ("follow_up", r"follow up(?: (?:treatment|appointment|visit|session))?"),
    ("sports_massage", r"sports massage"),
    ("vestibular_assessment", r"vestibular assessment"),
    ("acupuncture", r"acupuncture"),
    ("therapeutic_massage", r"therapeutic massage"),
)
_GREETING: Final = re.compile(
    r"^(?:(?:hi|hello|hey|good (?:morning|afternoon|evening))(?: there)? )+"
)
_WEEKDAY: Final = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_DAY: Final = re.compile(rf"\b(?:on )?((?:(?:next|this) )?{_WEEKDAY}|today|tomorrow)\b")
_PART: Final = re.compile(r"\b(?:in the )?(morning|afternoon|evening)\b")
_CLOCK: Final = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty"
    r"|fifty|oh|half|quarter|past|to|o'clock|noon|midday|am|pm)"
)
_TIME: Final = re.compile(rf"\bat ((?:a )?{_CLOCK}(?: {_CLOCK})*)(?= |$)")
#: Words that add nothing to the request. "The" and "my" are missing on purpose:
#: "the follow-up on Friday" is one the caller already has.
_FILLER: Final = frozenset(
    [
        "i",
        "i'd",
        "i'm",
        "would",
        "like",
        "love",
        "want",
        "need",
        "to",
        "book",
        "get",
        "have",
        "make",
        "schedule",
        "reserve",
        "see",
        "if",
        "can",
        "could",
        "may",
        "me",
        "we",
        "a",
        "an",
        "for",
        "on",
        "please",
        "you",
        "do",
        "is",
        "there",
        "anything",
        "something",
        "any",
        "free",
        "available",
        "openings",
        "opening",
        "slot",
        "slots",
        "time",
        "times",
        "appointment",
        "appointments",
        "session",
        "what",
        "looking",
        "calling",
        "about",
        "thanks",
        "thank",
        "just",
        "um",
        "uh",
    ]
)
#: "I have a follow-up on Friday", "Is there a follow-up for me on Friday?"
_THERE_IS_ONE: Final = re.compile(
    r"\b(?:i|we) (?:just )?have\b|\bdo (?:i|we)\b|\bis there an? (?!appointment|slot|opening|time)|\bhave (?:i|we)\b"
)
_ABOUT_A_BOOKING: Final = re.compile(
    r"\b(?:cancel\w*|mov(?:e|ed|ing)|reschedul\w*|chang(?:e|ed|ing)|switch\w*|postpone\w*|existing"
    r"|reference|booked|my (?:\w+ ){0,2}(?:appointment|booking))\b"
)


def may_be_about_a_booking(text: str) -> bool:
    """Whether the caller may be talking about a booking there is already."""
    return _ABOUT_A_BOOKING.search(normalize_en(text)) is not None


def search_request(text: str) -> dict[str, str] | None:
    """The arguments of the ``find_slots`` call that ``text`` asks for, or ``None``."""
    said = _GREETING.sub("", normalize_en(text))
    if _THERE_IS_ONE.search(said) or may_be_about_a_booking(said):
        return None
    services = [id_ for id_, name in _SERVICES if re.search(rf"\b{name}\b", said)]
    if len(services) != 1:
        return None
    rest = re.sub(rf"\b{dict(_SERVICES)[services[0]]}\b", " ", said, count=1)
    days = _DAY.findall(rest)
    if len(days) != 1:
        return None
    args = {"service": services[0], "day": days[0]}
    rest = " ".join(_DAY.sub(" ", rest).split())
    if part := _PART.search(rest):
        args["after"] = part[1]
        rest = _PART.sub(" ", rest, count=1)
    if named := _TIME.search(rest):
        if spoken_time(named[1]) is None or "after" in args:
            return None  # "at ten in the morning" is for the model
        args["time"] = named[1]
        rest = _TIME.sub(" ", rest, count=1)
    return args if set(rest.split()) <= _FILLER else None
