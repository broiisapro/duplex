"""Affirmation classification for the confirmation gate (PRD FR-1.17c).

``classify_affirmation`` is a deterministic rule engine over the normalized
caller turn.  The gate that guards ``confirm_booking``/``confirm_cancellation``
only accepts :attr:`Affirmation.YES`; everything else blocks the tool call, so
the rules deliberately prefer ``UNCLEAR`` over guessing.

Precedence, strongest first:

1. an empty turn, or a turn that is a question (ends with "?"), is ``UNCLEAR``;
2. a change request or a hedge ("instead", "can we", "maybe", "i think") makes
   the turn ``UNCLEAR`` even when it starts with "yes";
3. a few phrases that contain "no" but mean assent ("no problem") are ``YES``;
4. negation ("no", "not", "wait", "hold on") beats affirmation: the turn is
   ``NO``;
5. a bare qualifier ("yes, but ...") without a clear change or negation is
   ``UNCLEAR``;
6. otherwise, an affirmative cue ("yes", "sure", "that works", "go ahead",
   "perfect") makes the turn ``YES``;
7. anything else is ``UNCLEAR``.
"""

from __future__ import annotations

import enum
import re
from typing import Final

from duplex.asr.normalize import normalize_en

__all__ = ["Affirmation", "classify_affirmation"]


class Affirmation(enum.Enum):
    """Result of classifying a caller turn for the confirmation gate."""

    YES = "yes"
    NO = "no"
    UNCLEAR = "unclear"


_HEDGES: Final = (
    "maybe",
    "perhaps",
    "possibly",
    "probably",
    "i think",
    "i guess",
    "i suppose",
    "i believe",
    "not sure",
    "unsure",
    "might",
    "if you can",
    "if you could",
    "if possible",
    "hopefully",
    "kind of",
    "sort of",
)

_CHANGES: Final = (
    "instead",
    "rather",
    "change",
    "different",
    "another",
    "reschedule",
    "cancel",
    "can we",
    "could we",
    "how about",
    "what about",
    "move it",
    "move the",
)

# A bare "yes, but ..." is a qualification, not a clear yes; it is checked
# after negation so "sure, but no" stays a NO.
_QUALIFIERS: Final = ("but",)

_NEGATIONS: Final = (
    "no",
    "nope",
    "not",
    "don't",
    "do not",
    "doesn't",
    "does not",
    "didn't",
    "did not",
    "can't",
    "cannot",
    "won't",
    "will not",
    "wouldn't",
    "never",
    "wait",
    "hold on",
    "hang on",
    "stop",
    "later",
    "neither",
    "nor",
    "no thanks",
)

_SPECIAL_YES: Final = (
    "no problem",
    "no worries",
    "i don't mind",
)

_AFFIRMATIONS: Final = (
    "yes",
    "yeah",
    "sure",
    "okay",
    "alright",
    "correct",
    "right",
    "fine",
    "perfect",
    "great",
    "absolutely",
    "definitely",
    "agreed",
    "confirm",
    "confirmed",
    "of course",
    "i do",
    "please do",
    "that works",
    "that works for me",
    "works for me",
    "sounds good",
    "sounds great",
    "sounds like a plan",
    "go ahead",
    "book it",
    "book me",
    "do it",
    "let's do it",
    "that is fine",
    "that's fine",
    "that is right",
    "that's right",
)


def _has(text: str, phrase: str) -> bool:
    return re.search(rf"\b{re.escape(phrase)}\b", text) is not None


def _has_any(text: str, phrases: tuple[str, ...]) -> bool:
    return any(_has(text, phrase) for phrase in phrases)


def classify_affirmation(text: str) -> Affirmation:
    """Classify a caller turn as YES, NO or UNCLEAR for the confirmation gate."""
    stripped = text.strip()
    if not stripped:
        return Affirmation.UNCLEAR
    if stripped.endswith("?"):
        return Affirmation.UNCLEAR
    normalized = normalize_en(stripped)
    if not normalized:
        return Affirmation.UNCLEAR
    if _has_any(normalized, _HEDGES) or _has_any(normalized, _CHANGES):
        return Affirmation.UNCLEAR
    if _has_any(normalized, _SPECIAL_YES):
        return Affirmation.YES
    if _has_any(normalized, _NEGATIONS):
        return Affirmation.NO
    if _has_any(normalized, _QUALIFIERS):
        return Affirmation.UNCLEAR
    if _has_any(normalized, _AFFIRMATIONS):
        return Affirmation.YES
    return Affirmation.UNCLEAR
