"""Deterministic detection of "it is done" claims in agent speech (K35).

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
"""

from __future__ import annotations

import re
from typing import Final

__all__ = ["UNCONFIRMED_CLAIM_TEXT", "is_completion_claim"]

#: What the session says instead of an unconfirmed completion claim.
UNCONFIRMED_CLAIM_TEXT: Final = "Just to be sure — that isn't done yet. Shall I go ahead?"

#: Completed forms: the caller is told the booking/cancellation already happened.
_COMPLETION_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"\b(?:you're|you are|we're|we are)\s+(?:all\s+|now\s+)?"
        r"(?:booked|confirmed|all set|set|good to go)\b"
    ),
    re.compile(
        r"\b(?:your|the)\s+(?:appointment|booking|slot|cancellation)"
        r"(?:\s+(?:is|has been|was)|'s been)\s+(?:now\s+|all\s+)?"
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
_APOSTROPHE_RE: Final = re.compile(r"[\u2018\u2019\u02bc]")
_SENTENCE_SPLIT_RE: Final = re.compile(r"(?<=[.!?])\s+")


def _normalise(text: str) -> str:
    return _APOSTROPHE_RE.sub("'", text).strip().lower()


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
        for sentence in _SENTENCE_SPLIT_RE.split(normalised)
        if sentence.strip()
    )
