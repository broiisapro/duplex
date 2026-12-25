"""Barge-in helpers: pause-then-decide state and backchannel prefix logic.

FR-1.11/FR-1.12 (pause, decide within 600 ms, resume or cancel) live mostly in
:class:`~duplex.agent.session.AgentSession`, because the decision needs the
playback pacer, the state machine and the in-flight turn. This module holds the
pure parts:

* :class:`BargeIn` — the state of one pause (speech onset, latest partial,
  measured pause latency);
* :func:`may_still_be_backchannel` — whether a streaming partial could still
  become a lexicon backchannel ("mm" may still become "mm hm", so it must not
  confirm an interruption on its own);
* :func:`decide_at_speech_end` — the resume/confirm verdict when the caller's
  speech segment ends, using the shared :class:`BackchannelClassifier`.

The lexicon itself stays in :mod:`duplex.turn.backchannel`; its private
frozensets are imported so the prefix table cannot drift from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Final, Literal

from duplex.asr.normalize import normalize_en
from duplex.turn.backchannel import _LEXICON_ONE, _LEXICON_TWO, BackchannelClassifier

__all__ = [
    "BargeIn",
    "decide_at_speech_end",
    "may_still_be_backchannel",
    "whose_words",
]

#: An echo of fewer words is often heard as others ("How you?" for "Hi, you've").
_ECHO_MIN_WORDS: Final = 3
#: Words that answer or stop the agent. Said over "Shall I book it?", "Yes, book
#: it." and "Don't book it." differ from it by just this word.
_ANSWER_WORDS: Final = frozenset(
    [
        "yes",
        "yeah",
        "yep",
        "no",
        "nope",
        "not",
        "don't",
        "stop",
        "wait",
        "cancel",
        "oui",
        "ouais",
        "non",
        "pas",
        "ne",
        "attendez",
        "annulez",
    ]
)

#: Every word that can appear in a backchannel, and every prefix of one.
_ALL_WORDS = frozenset(_LEXICON_ONE) | {word for pair in _LEXICON_TWO for word in pair}
_WORD_PREFIXES = frozenset(
    word[:length] for word in _ALL_WORDS for length in range(1, len(word) + 1)
)


@dataclass(slots=True)
class BargeIn:
    """The caller-speech episode that paused the agent."""

    start_ns: int
    last_text: str = ""
    pause_latency_ms: float = 0.0
    #: The agent goes on speaking until the caller is known to say words.
    needs_words: bool = False


def may_still_be_backchannel(text: str) -> bool:
    """True when ``text`` is a prefix-compatible sequence of backchannel words.

    An empty transcript returns True (nothing has been heard yet, so text
    cannot confirm an interruption). A trailing token that is a prefix of a
    lexicon word ("mm" for "mm hm", "i" for "i see") also returns True: the
    decision waits for the next partial or for the caller to stop speaking.
    """
    tokens = normalize_en(text).split()
    if not tokens:
        return True
    index = 0
    while index < len(tokens):
        if index + 1 < len(tokens) and (tokens[index], tokens[index + 1]) in _LEXICON_TWO:
            index += 2
            continue
        if tokens[index] in _LEXICON_ONE:
            index += 1
            continue
        last = index == len(tokens) - 1
        return bool(last and tokens[index] in _WORD_PREFIXES)
    return True


def whose_words(
    said: str, own: str, *, one_word_at_most: bool = False
) -> Literal["nobody", "agent", "unclear", "caller"]:
    """Who said ``said`` while the agent was saying ``own``.

    The recogniser gets a word of an echo wrong now and then, mostly the last
    one, which is cut off, so one word may differ, or three in ten. One or two words are unclear
    if the agent said any of them, because callers repeat a word too. A yes, no
    or stop that the agent isn't saying is always the caller's.

    With ``one_word_at_most`` a second word that differs makes it the caller's:
    "Mon mari est en danger en ce moment" repeats most of the question about danger.
    """
    words, own_words = normalize_en(said).split(), normalize_en(own).split()
    if not words:
        return "nobody"
    if (_ANSWER_WORDS & set(words)) - set(own_words):
        return "caller"
    if len(words) < _ECHO_MIN_WORDS:
        return "unclear" if set(words) & set(own_words) else "caller"
    blocks = SequenceMatcher(None, words, own_words, autojunk=False).get_matching_blocks()
    matched = sum(block.size for block in blocks)
    # Four in six is "we have an opening no Wednesday", the caller's own answer.
    is_echo = len(words) - matched <= 1 or (matched >= 0.7 * len(words) and not one_word_at_most)
    return "agent" if is_echo else "caller"


def decide_at_speech_end(
    classifier: BackchannelClassifier, text: str, duration_s: float
) -> Literal["resume", "confirm"]:
    """Resume for a backchannel (or a sub-400 ms noise), confirm otherwise."""
    if classifier.is_backchannel(text, duration_s):
        return "resume"
    return "confirm"
