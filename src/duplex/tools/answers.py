"""Whether a caller's answer is a yes to exactly the change that was read back.

:func:`duplex.turn.affirm.classify_affirmation` reads an answer on its own. It
can't know what was asked, which goes wrong in two ways:

* "Yes, cancel it please." agrees to a cancellation, but "cancel" usually marks
  a change of mind, so it isn't a yes. When a cancellation (or a move) was read
  back, a clause that only repeats it is left out before the rest is judged.
  The rest must still be a clear yes: "Cancel it." alone is not.
* "Four thirty works. Yes." sounds like a yes, but not to two o'clock. An answer
  that names another day, time or practitioner never counts.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

from duplex.asr.normalize import normalize_en
from duplex.turn.affirm import Affirmation, classify_affirmation

__all__ = ["Change", "agrees"]

type _Time = tuple[str, str, str]  # hour, minute and "am", "pm" or "" when not said

_WEEKDAY: Final = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_HOUR: Final = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_ONES: Final = r"(?:one|two|three|four|five|six|seven|eight|nine)"
_MINUTE: Final = (
    rf"(?:oh {_ONES}|(?:twenty|thirty|forty|fifty) {_ONES}|fifteen|twenty|thirty|forty|fifty"
    r"|ten|eleven|twelve|thirteen|fourteen|sixteen|seventeen|eighteen|nineteen)"
)
_SUITS: Final = r"(?:works|sounds|would|is (?:fine|good|great|perfect|okay))\b"
#: Spoken times. A bare hour counts only after "at" or before "works" and the
#: like, so neither "that's the one" nor "the first one works" is one o'clock.
_TIMES: Final = tuple(
    re.compile(pattern)
    for pattern in (
        rf"\b(?P<past>half|quarter) (?P<side>past|to) (?P<hour>{_HOUR})\b",
        rf"\b(?P<hour>{_HOUR}) (?P<minute>{_MINUTE})(?: (?P<half>am|pm)\b)?",
        rf"\b(?P<hour>{_HOUR})(?: o'clock)? (?P<half>am|pm)\b",
        rf"\b(?P<hour>{_HOUR}) o'clock\b",
        rf"\bat (?P<hour>{_HOUR})\b",
        rf"(?:^|\b(?:yes|yeah|okay|sure) )(?P<hour>{_HOUR}) {_SUITS}",
        rf"\b(?P<hour>(?!one\b){_HOUR}) {_SUITS}",
    )
)
_HOURS: Final = _HOUR[3:-1].split("|")
#: "with me" is about the caller, not about a practitioner.
_NOT_A_NAME: Final = frozenset(
    {"me", "that", "this", "it", "you", "us", "the", "my", "a", "an", "pleasure"}
)

_LEAD: Final = r"(?P<yes>(?:yes|yeah|yep|sure|okay|correct|right) )?(?:please )?(?:go ahead and )?"
_TAIL: Final = r"(?: (?:please|thanks|thank you|for me|now))*"
_OBJECT: Final = r"(?:it|that|this|(?:the|my|that|this) (?:appointment|booking))"
_CANCEL_ECHO: Final = re.compile(rf"{_LEAD}cancel {_OBJECT}{_TAIL}")
_MOVE_ECHO: Final = re.compile(
    rf"{_LEAD}(?:move|change|switch|reschedule) {_OBJECT}"
    rf"(?: from (?P<origin>.+?)(?= to ))?(?: to (?P<target>.+?))?{_TAIL}"
)
#: What may be left of "to Wednesday at one" once its day and time are gone.
_TARGET_WORDS: Final = frozenset({"on", "at", "next", "this"})


@dataclass(frozen=True, slots=True)
class Change:
    """The day, time and practitioner of one appointment, as normalised words."""

    weekday: str
    time: str
    practitioner: str

    def differs(self, said: str) -> bool:
        """Whether ``said`` names a day, time or practitioner that isn't this one."""
        if any(day != self.weekday for day in re.findall(rf"\b{_WEEKDAY}\b", said)):
            return True
        own = next(_times(self.time), None)
        if any(own is None or not _same_time(time, own) for time in _times(said)):
            return True
        names = {*self.practitioner.split(), *_NOT_A_NAME}
        return any(name not in names for name in re.findall(r"\bwith (?:dr )?(\w+)", said))

    def named_in(self, said: str) -> bool:
        """Whether ``said`` names this day, time and practitioner, and no other."""
        return (
            re.search(rf"\b{self.weekday}\b", said) is not None
            and re.search(rf"\b{re.escape(self.practitioner)}\b", said) is not None
            and next(_times(said), None) is not None
            and not self.differs(said)
        )


def agrees(answer: str, change: Change, *, cancels: bool, moves_from: Change | None) -> bool:
    """Whether ``answer`` is a clear yes to ``change``.

    ``cancels`` says that a cancellation, and nothing else, was read back. For a
    move, ``change`` is the new appointment and ``moves_from`` the old one.
    """
    kept: list[str] = []
    repeated = False
    for clause in _clauses(answer):
        echo = None
        if moves_from is not None:
            echo = _MOVE_ECHO.fullmatch(clause)
            if echo is not None and not _is_this_move(echo, change, moves_from):
                return False
        elif cancels:
            echo = _CANCEL_ECHO.fullmatch(clause)
        if echo is not None:
            repeated = True
            if echo["yes"]:
                kept.append(echo["yes"].strip())
            continue
        if change.differs(clause):
            return False
        kept.append(clause)
    if repeated:
        # Judge what's left without the repeated change, and never accept a question.
        return "?" not in answer and _is_yes(", ".join(kept))
    return _is_yes(answer)


def _is_yes(text: str) -> bool:
    return classify_affirmation(text) is Affirmation.YES


def _is_this_move(echo: re.Match[str], new: Change, old: Change) -> bool:
    if echo["origin"] and old.differs(echo["origin"]):
        return False
    target = echo["target"]
    if not target:
        return True
    if new.differs(f"at {target}" if target in _HOURS else target):
        return False
    rest = re.sub(rf"\b{_WEEKDAY}\b", " ", target)
    for pattern in _TIMES:
        rest = pattern.sub(" ", rest)
    return set(rest.split()) <= _TARGET_WORDS | set(new.practitioner.split()) | {"with"}


def _clauses(text: str) -> list[str]:
    """The answer's clauses, normalised; "2 p.m." and "2:30" stay whole."""
    whole = re.sub(r"\b([ap])\.\s?m\b\.?", r"\1m", text, flags=re.IGNORECASE)
    parts = (normalize_en(part) for part in re.split(r"[.,;!?]+", whole))
    return [part for part in parts if part]


def _times(text: str) -> Iterator[_Time]:
    """Every spoken time in normalised ``text``."""
    rest = text
    for pattern in _TIMES:
        for match in pattern.finditer(rest):
            groups = match.groupdict()
            hour, minute = match["hour"], groups.get("minute") or ""
            if groups.get("past"):
                minute = {"half": "thirty", "quarter": "fifteen"}[match["past"]]
                if match["side"] == "to":
                    hour = _HOURS[_HOURS.index(hour) - 1]
                    minute = "forty five"
            yield hour, minute, groups.get("half") or ""
        rest = pattern.sub(" . ", rest)


def _same_time(said: _Time, own: _Time) -> bool:
    return said[:2] == own[:2] and said[2] in ("", own[2])
