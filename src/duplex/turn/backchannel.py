"""Backchannel classification (PRD FR-1.12).

Utterances of at most 1.2 s whose normalized text consists entirely of
backchannel items never cancel the agent's turn and never become a user turn.
The text is normalized with :func:`duplex.asr.normalize.normalize_en`, so the
lexicon only needs the canonical forms: "mm-hm", "mhm", "mm hmm" all normalize
to "mm hm", "uh-huh" to "uh huh", "okay"/"ok" to "okay" and "yep" to "yeah".
"""

from __future__ import annotations

from typing import Final

from duplex.asr.normalize import normalize_en

__all__ = ["BackchannelClassifier"]

_LEXICON_TWO: Final = frozenset(
    {
        ("mm", "hm"),
        ("uh", "huh"),
        ("got", "it"),
        ("i", "see"),
    }
)
#: "uh" and "um" are left out: people say them when they are about to speak.
_LEXICON_ONE: Final = frozenset(
    {"yeah", "okay", "right", "sure", "mm", "hm", "aha", "ah", "oui", "ouais", "d'accord"}
)


class BackchannelClassifier:
    """Decide whether a caller utterance is a backchannel, not a turn.

    ``is_backchannel(text, duration_s)`` is true when ``duration_s`` is at most
    ``max_duration_s`` and the normalized text consists solely of lexicon
    items (repeats and mixes allowed: "yeah yeah", "mm hm okay").  An empty
    transcript shorter than :attr:`empty_max_duration_s` is also treated as a
    non-turn (a cough or a noise, documented in FR-1.12): it must neither
    cancel the agent nor open a user turn.
    """

    empty_max_duration_s: Final = 0.4

    def __init__(self, max_duration_s: float = 1.2) -> None:
        self._max_duration_s = max_duration_s

    def is_backchannel(self, text: str, duration_s: float) -> bool:
        if duration_s > self._max_duration_s:
            return False
        normalized = normalize_en(text)
        if not normalized:
            return duration_s < self.empty_max_duration_s
        return self._is_lexicon_only(normalized.split())

    @staticmethod
    def _is_lexicon_only(tokens: list[str]) -> bool:
        index = 0
        while index < len(tokens):
            if index + 1 < len(tokens) and (tokens[index], tokens[index + 1]) in _LEXICON_TWO:
                index += 2
                continue
            if tokens[index] in _LEXICON_ONE:
                index += 1
                continue
            return False
        return True
