"""Deterministic detection of "it is done" claims in agent speech.

The 4B model sometimes announces a booking or cancellation it never performed
("your appointment is confirmed" with no ``confirm_booking`` call). The tool
policy cannot block a call that never happens, so the session guards the
*output*: a chunk that claims a booking/cancellation is complete is not spoken
unless a ``confirm_*`` tool succeeded in the same agent turn. This module owns
the classifier; :mod:`duplex.agent.session` owns the guard.

The classifier is a table of regexes over normalised sentences, biased towards
blocking a completion claim when unsure, and never blocking a proposal or a
question (FR-1.16/1.17 language): "shall I book it?", "I can book that for
you", "to confirm, ..." are not claims. Negated and future forms ("not booked
yet", "I'll book it") are not claims either.

A booking stays true after the turn that confirmed it. So a later claim is fine
when it names the kind, day, time and practitioner of a change confirmed in this
call that still stands (:func:`claims_only_confirmed_changes`). A claim that
leaves one of them out, or names another, stays blocked.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from typing import Final

from duplex.asr.normalize import normalize_en
from duplex.tools.french import claim_in_english
from duplex.tools.policy import ConfirmedChange

__all__ = [
    "UNCONFIRMED_CLAIM_TEXT",
    "claims_only_confirmed_changes",
    "claims_only_kinds",
    "is_completion_claim",
]

#: What the session says instead of an unconfirmed completion claim.
UNCONFIRMED_CLAIM_TEXT: Final = "Just to be sure — that isn't done yet. Shall I go ahead?"

_MONTHS: Final = (
    "january|february|march|april|may|june|july|august|september|october|november|december"
)
#: Up to a dozen words between the appointment and what happened to it.
_DETAILS: Final = r"(?:(?!(?:is|was|has|can|could|will|would)\b)[\w':,-]+\s+){0,12}?"
_JUST: Final = r"(?:(?:now|all|just|already|successfully)\s+)?"
_IS_DONE: Final = (
    rf"(?:is|has\s+{_JUST}been|was)\s+{_JUST}(?:booked|confirmed|reserved|scheduled|cancelled"
    r"|canceled|moved|rescheduled|changed|complete|completed|done|processed)\b"
)

#: Completed forms: the caller is told the booking/cancellation already happened.
_COMPLETION_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"\b(?:you're|you are|we're|we are)\s+(?:all\s+|now\s+)?"
        r"(?:booked|confirmed|all set|set|good to go)\b"
    ),
    re.compile(
        r"\b(?:your|the)\s+(?:appointment|booking|slot|cancellation)"
        rf"(?:\s+(?:is|has\s+{_JUST}been|was)|'s\s+{_JUST}been)\s+{_JUST}"
        r"(?:booked|confirmed|reserved|scheduled|cancelled|canceled|moved|rescheduled|changed|complete|completed|done"
        r"|processed)\b"
    ),
    re.compile(
        r"\b(?:it's|it is|that's|that is)\s+(?:now\s+)?"
        r"(?:booked|confirmed|done|cancelled|canceled|moved|rescheduled|changed|all set|sorted)\b"
    ),
    re.compile(
        r"\b(?:i've|i have|we've|we have)\s+(?:now\s+|just\s+)?"
        r"(?:booked|confirmed|reserved|scheduled|cancelled|canceled|moved|rescheduled|changed)\b"
    ),
    re.compile(
        r"\b(?:i|we)\s+(?:just\s+)?"
        r"(?:booked|confirmed|reserved|scheduled|cancelled|canceled|moved|rescheduled|changed)\s+"
        r"(?:it|that|you|your|the)\b"
    ),
    re.compile(
        r"\b(?:i've|i have|we've|we have)\s+(?:got\s+)?you\s+"
        r"(?:down|booked|confirmed|scheduled)\b"
    ),
    re.compile(
        r"\b(?:booked|confirmed|cancelled|canceled|moved|rescheduled|changed|reserved|scheduled)\s+"
        r"(?:it|that|you|your appointment|the appointment|the booking)\b"
    ),
    re.compile(r"\b(?:all\s+)?booked\s+(?:in|for|and)\b"),
    re.compile(r"\b(?:all\s+)?(?:done|sorted|set)\b[^.!?]{0,40}\bsee you\b"),
    re.compile(
        r"\bconsider it\s+(?:booked|confirmed|done|cancelled|canceled|moved|rescheduled|changed)\b"
    ),
    re.compile(
        r"\b(?:booking|appointment|cancellation|reservation)\s+"
        r"(?:is\s+)?(?:confirmed|complete|completed|done|booked|cancelled|canceled|moved|rescheduled|changed)\b"
    ),
    re.compile(
        r"^\s*(?:booked|confirmed|cancelled|canceled|moved|rescheduled|changed|done|all set)\s*[.!]*\s*$"
    ),
    re.compile(r"\b(?:you're|you are|we're|we are)\s+(?:all\s+)?(?:sorted|set)\b"),
    # "Your appointment with Dana Whitfield on Tuesday is booked."
    re.compile(
        r"\b(?:your|the)\s+(?:[\w-]+\s+){0,2}"
        r"(?:appointment|booking|cancellation|reservation|assessment|follow-up|treatment"
        rf"|massage|acupuncture)\s+{_DETAILS}{_IS_DONE}"
    ),
    # The rest of such a sentence, when its start was already spoken as a chunk.
    # Not "booked": "Tuesday at two is booked" can also mean that the slot is taken.
    re.compile(
        rf"^\s*(?:with|on|at|for|{_MONTHS})\s+{_DETAILS}(?!(?:is|was)\s+(?:now\s+)?booked)"
        rf"{_IS_DONE}"
    ),
)

#: Language that makes a sentence a proposal, a question or a negation instead.
_NON_CLAIM_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\b(?:shall|should|can|could|may|would|will|do|does|did)\s+(?:i|we|you)\b"),
    re.compile(r"\b(?:would you like|do you want|shall i|can i|may i|how about)\b"),
    re.compile(
        r"\b(?:i can|i could|i'll|i will|we can|we'll|let me|i'd be happy to|happy to)\b"
        r"[^.!?]{0,50}\b(?:book|confirm|cancel|reserve|schedule|move|reschedule|change)\b"
    ),
    re.compile(
        r"\b(?:to confirm|just to confirm|let me confirm|once you confirm|after you confirm"
        r"|when you confirm|if you confirm|please confirm|before i|until you)\b"
    ),
    re.compile(
        r"\b(?:if you'd like|if you would like|would that work|does that work"
        r"|does that suit|is that okay|is that ok|ready to|about to|going to|planning to)\b"
    ),
    re.compile(
        r"\b(?:not|never|no longer|n't)\b[^.!?]{0,30}"
        r"\b(?:booked|confirmed|cancelled|canceled|moved|rescheduled|changed|reserved|scheduled)\b"
    ),
    re.compile(
        r"\b(?:couldn't|cannot|can't|wasn't able|unable to)\b[^.!?]{0,30}\b(?:book|confirm|cancel)\b"
    ),
    re.compile(
        r"\b(?:i've|i have|we've|we have)\s+(?:found|got)\s+(?:a|the)\s+(?:slot|opening|time)\b"
    ),
)

_WH_WORDS: Final[frozenset[str]] = frozenset(
    {"what", "when", "where", "which", "who", "whom", "whose", "why", "how", "is", "are", "was"}
)
_BOOKED_RE: Final = re.compile(r"\b(?:booked|confirmed|reserved|scheduled)\b")
_BOOKED_ONLY_RE: Final = re.compile(r"\b(?:booked|reserved|scheduled)\b")
_CANCELLED_RE: Final = re.compile(r"\bcancel")
#: Changes whose result a sentence like "it's done" or "it's moved" doesn't say.
_OTHER_CHANGE_RE: Final = re.compile(r"\b(?:moved|rescheduled|changed|switched)\b")
_SERVICE_RE: Final = re.compile(
    r"\b(?:assessment|follow up|treatment|massage|acupuncture|initial|sports|vestibular"
    r"|therapeutic)\b"
)
#: A date that isn't "month day", such as "the tenth" or "next week".
_LOOSE_DATE_RE: Final = re.compile(
    r"\b(?:the (?:\w+ )?(?:first|second|third|\w+th)|today|tomorrow|tonight|weeks?|months?)\b"
)
_APOSTROPHE_RE: Final = re.compile(r"[\u2018\u2019\u02bc]")
#: Dots that don't end a sentence: "Dr. Whitfield", "at 2 p.m. is".
_INNER_DOT_RE: Final = re.compile(r"\b(?:([Dd]r)\.|([AaPp])\.\s?[Mm]\.(?=\s+[a-z]))")
_SENTENCE_SPLIT_RE: Final = re.compile(r"(?<=[.!?])\s+")


def _normalise(text: str) -> str:
    whole = _INNER_DOT_RE.sub(lambda dot: dot[1] or f"{dot[2]}m", text)
    return _APOSTROPHE_RE.sub("'", whole).strip().lower()


def _sentences(normalised: str) -> list[str]:
    """The sentences, each in English: a French claim is judged by the same rules."""
    return [claim_in_english(sentence) for sentence in _SENTENCE_SPLIT_RE.split(normalised)]


def _is_question(sentence: str) -> bool:
    if sentence.rstrip().endswith("?"):
        return True
    first = re.split(r"[\s,]+", sentence.lstrip(), maxsplit=1)[0]
    return first in _WH_WORDS


def _sentence_claims_completion(sentence: str) -> bool:
    if _is_question(sentence):
        return False
    if any(pattern.search(sentence) for pattern in _NON_CLAIM_PATTERNS):
        return False
    return any(pattern.search(sentence) for pattern in _COMPLETION_PATTERNS)


def is_completion_claim(text: str) -> bool:
    """Whether ``text`` claims that a booking or cancellation is already done.

    Any one sentence claiming completion makes the whole chunk a claim (the
    caller would hear it), while a chunk made only of questions, proposals,
    negations or facts is not a claim.
    """
    normalised = _normalise(text)
    if not normalised:
        return False
    return any(
        _sentence_claims_completion(sentence)
        for sentence in _sentences(normalised)
        if sentence.strip()
    )


def claims_only_kinds(text: str, kinds: Collection[str]) -> bool:
    """Whether every claim in ``text`` is of a kind in ``kinds``.

    ``kinds`` holds "booking" and "cancellation" as they were confirmed in this
    turn. A new booking doesn't make "the old one is cancelled" true, and a
    move is done only when both are. "You're all set" fits either.
    """
    return bool(kinds) and all(
        _claimed_kinds(sentence) <= set(kinds)
        for sentence in _sentences(_normalise(text))
        if _sentence_claims_completion(sentence)
    )


def _claimed_kinds(sentence: str) -> set[str]:
    if _OTHER_CHANGE_RE.search(sentence):
        return {"booking", "cancellation"}
    cancels = _CANCELLED_RE.search(sentence) is not None
    # "Your cancellation is confirmed" is about the cancellation alone.
    books = (_BOOKED_ONLY_RE if cancels else _BOOKED_RE).search(sentence) is not None
    return {kind for kind, said in (("booking", books), ("cancellation", cancels)) if said}


def claims_only_confirmed_changes(text: str, confirmed: Iterable[ConfirmedChange]) -> bool:
    """Whether every "it is done" claim in ``text`` is one of the ``confirmed`` changes.

    Each claiming sentence must name the kind, day, time and practitioner of one
    change, and nothing that differs from it.
    """
    changes = tuple(confirmed)
    claims = [
        sentence
        for sentence in _sentences(_normalise(text))
        if _sentence_claims_completion(sentence)
    ]
    return bool(claims) and all(
        any(_is_about(sentence, change) for change in changes) for sentence in claims
    )


def _is_about(sentence: str, confirmed: ConfirmedChange) -> bool:
    said = normalize_en(sentence)
    cancels, books = _CANCELLED_RE.search(said) is not None, _BOOKED_RE.search(said) is not None
    kind = "cancellation" if cancels else "booking"
    if cancels == books or kind != confirmed.kind or _OTHER_CHANGE_RE.search(said):
        return False
    if any(word not in confirmed.service for word in _SERVICE_RE.findall(said)):
        return False
    dates = re.sub(rf"\b{re.escape(confirmed.date)}\b", " ", said) if confirmed.date else said
    if re.search(rf"\b(?:{_MONTHS})\b", dates) or _LOOSE_DATE_RE.search(dates):
        return False
    return confirmed.change.named_in(said)
