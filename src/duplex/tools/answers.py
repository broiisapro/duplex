"""Whether a caller's answer is a yes to exactly the change that was read back.

:func:`duplex.turn.affirm.classify_affirmation` reads an answer on its own. It
can't know what was asked, which goes wrong in three ways:

* "Yes, cancel it please." agrees to a cancellation, but "cancel" usually marks
  a change of mind, so it isn't a yes. When a cancellation (or a move) was read
  back, a clause that only repeats it is left out before the rest is judged.
  The rest must still be a clear yes: "Cancel it." alone is not.
* "Four thirty works. Yes." sounds like a yes, but not to two o'clock. An answer
  that names another service, date, day, time or practitioner never counts, and
  neither does one that asks for "next week" or "the other one".
* "My right knee hurts more." has a yes-word in it. So a yes may hold nothing but
  agreement and the words of the appointment; any other word means asking again.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final

from duplex.asr.normalize import normalize_en
from duplex.turn.affirm import Affirmation, classify_affirmation

__all__ = [
    "Change",
    "agrees",
    "count_times",
    "picks_and_agrees",
    "says_it_works",
    "spoken_day",
    "spoken_time",
]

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
#: The ones that are a time when every other word is understood too: "at one", but
#: not "one works", which may be "the second one works".
_WHOLE_TIMES: Final = _TIMES[:5]
_HOURS: Final = _HOUR[3:-1].split("|")
_NUMBERS: Final = {
    word: number
    for number, word in enumerate(
        [
            *_HOURS,
            *["thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"],
        ],
        1,
    )
} | {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_FIRST_MORNING_HOUR: Final = 7
_MONTH: Final = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
)
_NTH: Final = r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)"
_DAY_OF_MONTH: Final = (
    rf"(?:(?:twenty|thirty) {_NTH}|{_NTH}|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth"
    r"|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|thirtieth)"
)
#: Spoken dates. A day without its month counts only after "on" or a weekday, or
#: when it can't be the place in a list: "the first one works" is no date.
_DATES: Final = tuple(
    re.compile(pattern)
    for pattern in (
        rf"\b(?P<month>{_MONTH}) (?:the )?(?P<day>{_DAY_OF_MONTH})\b",
        rf"\b(?:the )?(?P<day>{_DAY_OF_MONTH}) of (?P<month>{_MONTH})\b",
        rf"\b(?:on|{_WEEKDAY}) the (?P<day>{_DAY_OF_MONTH})\b",
        rf"\bthe (?P<day>(?!(?:first|second|third)\b){_DAY_OF_MONTH})\b",
    )
)
_MONTHS: Final = _MONTH[3:-1].split("|")
_WEEKDAYS: Final = _WEEKDAY[3:-1].split("|")
_SHORT_WEEKDAYS: Final = [day[:3] for day in _WEEKDAYS]
_SHORT_WEEKDAY: Final = re.compile(rf"\b({'|'.join(_SHORT_WEEKDAYS)})(?:s|r|rs)?\b")
_UNITS: Final = _NTH[3:-1].split("|")
_DAY_NUMBERS: Final = {
    word: number
    for number, word in enumerate(
        [
            *_UNITS,
            *["tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth"],
            *["sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth"],
            *[f"twenty {unit}" for unit in _UNITS],
            *["thirtieth", "thirty first"],
        ],
        1,
    )
}
_NAMED_DAYS: Final = {
    "today": 0,
    "tomorrow": 1,
    "day after tomorrow": 2,
    "the day after tomorrow": 2,
}
_IN_NEXT_WEEK: Final = re.compile(
    rf"(?P<before>{_WEEKDAY}) next week|next week (?:on )?(?P<after>{_WEEKDAY})"
)
_WHOLE_DATE: Final = re.compile(
    rf"(?:(?P<weekday>{_WEEKDAY}) )?(?:(?P<month>{_MONTH}) (?:the )?(?P<day>{_DAY_OF_MONTH})"
    rf"|the (?P<day_first>{_DAY_OF_MONTH})(?: of (?P<month_after>{_MONTH}))?)"
)
_FIRST_EVENING_HOUR: Final = 5
#: What callers call the clinic's services.
_SERVICES: Final = re.compile(
    r"\b(?:(?:(?:initial|vestibular) )?assessment|(?:(?:sports|therapeutic) )?massage"
    r"|follow up|acupuncture)\b"
)
#: Asking for something else without naming a day or a time.
_SOMETHING_ELSE: Final = re.compile(
    r"\b(?:(?:next|following) week|week after|tomorrow|earlier|sooner"
    r"|other (?:one|day|time|slot|week)|forget (?:it|that|about))\b"
)
#: Said about an appointment that was going to be cancelled or moved.
_KEEP_IT: Final = re.compile(
    r"\b(?:keep|keeping|leave|leaving|as (?:it|they) (?:is|are)|let it (?:stand|be)|stays?"
    r"|(?:i'll|i will|i'm|i am)(?: still)? (?:come|coming|be there))\b"
)
#: All the words that a yes to a cancellation or a move may have, besides the change itself.
_AGREEMENT: Final = frozenset(
    [
        "yes",
        "yeah",
        "yep",
        "yup",
        "sure",
        "okay",
        "alright",
        "right",
        "correct",
        "absolutely",
        "definitely",
        "agreed",
        "confirm",
        "confirmed",
        "of",
        "course",
        "please",
        "do",
        "go",
        "ahead",
        "so",
        "that",
        "that's",
        "this",
        "it",
        "it's",
        "is",
        "the",
        "one",
        "i",
        "for",
        "me",
        "with",
        "and",
        "now",
        "let's",
        "fine",
        "good",
        "great",
        "perfect",
        "works",
        "sounds",
        "would",
        "be",
        "all",
        "thanks",
        "thank",
        "you",
        "very",
        "much",
    ]
)
#: What else a caller may say who takes one of two times.
_PICKING: Final = frozenset({"book", "i'd", "i'll", "take", "like", "slot", "appointment"})
#: What else a yes to a booking may have in it.
_BOOKING_WORDS: Final = _PICKING | frozenset(
    [
        "time",
        "date",
        "day",
        "um",
        "uh",
        "hmm",
        "well",
        "oh",
        "no",
        "problem",
        "worries",
        "wonderful",
        "awesome",
        "cool",
        "excellent",
        "lovely",
        "exactly",
        "agree",
        "schedule",
        "reserve",
        "booking",
        "that'd",
        "that'll",
    ]
)
_BOOKING_PHRASES: Final = re.compile(
    r"\bwith pleasure\b|\bi'll keep (?:it|that|this)(?: one)?$|\bthat's a good time$|\byou can book it$"
    r"|\bi'd (?:like|love) (?:(?:you )?to (?:book|take|have) (?:it|that)|that)$"
    r"|\bput me down(?: for (?:it|that))?$|\bsign me up$|^i'm sure$|\bi want that$|(?<=the one )i want$|^why not$|\b(?:that'll|that would|that should) work$"
    r"|\beverything(?: is|'s) (?:right|correct|good|fine)$"
    r"|^(?:yes )?(?:ma'am|sir)$|\bthat suits me$|^(?:yes )?you can$"
)
#: "is that right" has only words of a yes, but it asks.
_ASKS: Final = re.compile(r"(?:(?:okay|so|and|yes|right) )*(?:is|are|do (?:i|you|we)|would)\b")
#: Made of the words of a yes as well, and no yes: "that's all", "good for you".
_NO_YES: Final = re.compile(
    r"(?<!thank )\byou\b|\b(?:that's|it's|is) all\b|\bthis is (?:me|it)\b|\bthat's me\b|\bso that's\b|\bi'll book\b|^(?:oh )?yeah right$|\bwell$"
)
#: A clause that ends here was cut off: "Yes, and ..."
_CUT_OFF: Final = re.compile(
    r"\b(?:i want|i'd like|and|(?<!do )so|the|for|with|i|i'd|i'll|would|on|at|(?<!me )in|is|it's|that's|let's|very)$"
)
#: May come before a yes to a booking, as a sentence of its own.
_OPENER: Final = re.compile(
    r"(?:just )?(?:one|a) (?:second|moment|minute)(?: please)?"
    r"|let me (?:just )?(?:check|look at) my (?:calendar|schedule)"
    r"|the first (?:one|option|slot|time)(?: you have)? (?:works|is (?:fine|good|great|perfect))"
)
#: Said about the appointment itself: "Thursday works for me." keeps it.
#: So does "Thursday is okay." or "Go ahead with Dana.".
_FITS: Final = re.compile(
    r"\b(?:works|fine|good|great|perfect|right|okay|alright|sounds|do|go|confirm|confirmed|absolutely|definitely)\b"
)
#: "Confirm it" may mean the appointment.
_CONFIRMS: Final = re.compile(r"\bconfirm(?:ed)?\b(?! the cancellation)")
_THAT_ONE: Final = re.compile(r"\b(?:that|this|the) (?:one|appointment|time)\b|\bnow\b")
#: "with me" is about the caller, not about a practitioner.
_NOT_A_NAME: Final = frozenset(
    {"me", "that", "this", "it", "you", "us", "the", "my", "a", "an", "pleasure"}
)

_LISTENING: Final = re.compile(r"(?:mm hm|uh huh)(?: |$)")
_LEAD: Final = r"(?P<yes>(?:yes|yeah|yep|sure|okay|correct|right) )?(?:please )?(?:go ahead and )?"
_TAIL: Final = r"(?: (?:please|thanks|thank you|for me|now))*"
_OBJECT: Final = r"(?:it|that|this|(?:the|my|that|this) (?:appointment|booking))"
_CANCEL_ECHO: Final = re.compile(
    rf"{_LEAD}(?:i(?:'d like| would like| want) to )?cancel(?: {_OBJECT})?{_TAIL}"
)
#: "No, I don't want to rebook. Just cancel it.": the no is about something else by
#: name. This is the whole answer; one word more or less and it's an ordinary no.
_ONLY_CANCELS: Final = re.compile(
    r"(?:no(?: thanks| thank you)? )?i (?:don't|do not) (?:want|need)"
    r" (?:to (?:rebook|reschedule|book (?:another|a new) (?:one|appointment|time))"
    r"|(?:another|a new) (?:appointment|booking|time))"
    rf" (?:please )?(?:just )?cancel {_OBJECT}{_TAIL}"
)
_MOVE_ECHO: Final = re.compile(
    rf"{_LEAD}(?:move|change|switch|reschedule) {_OBJECT}"
    rf"(?: from (?P<origin>.+?)(?= to ))?(?: to (?P<target>.+?))?{_TAIL}"
)
#: What may stand around the day and time in "Wednesday afternoon at one works".
_AROUND_A_TIME: Final = frozenset({"on", "at", "in", "the", "morning", "afternoon", "evening"})
#: What may be left of "to Wednesday at one" once its day and time are gone.
_TARGET_WORDS: Final = frozenset({"on", "at", "next", "this"})


@dataclass(frozen=True, slots=True)
class Change:
    """The day, time and practitioner of one appointment, as normalised words.

    ``date`` is its month and day ("november third"). It and ``service`` are ""
    when they aren't known.
    """

    weekday: str
    time: str
    practitioner: str
    date: str = ""
    service: str = ""

    def differs(self, said: str) -> bool:
        """Whether ``said`` names something about the appointment that isn't this one."""
        if any(day != self.weekday for day in re.findall(rf"\b{_WEEKDAY}\b", said)):
            return True
        own = next(_times(self.time), None)
        if any(own is None or not _same_time(time, own) for time in _times(said)):
            return True
        if self.service and any(name not in self.service for name in _SERVICES.findall(said)):
            return True
        if _another_date(self.date, said) or (own is not None and _in_another_part(own, said)):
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
    if cancels and "?" not in answer and _ONLY_CANCELS.fullmatch(" ".join(_clauses(answer))):
        return True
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
        if change.differs(clause) or _SOMETHING_ELSE.search(clause):
            return False
        if (cancels or moves_from is not None) and _KEEP_IT.search(clause):
            return False
        if cancels and moves_from is None:
            fits = _FITS.search(clause) and _is_about(clause, change)
            if fits or _CONFIRMS.search(clause):
                return False
        kept.append(clause)
    if repeated or cancels or moves_from is not None:
        # What's left without the repeated change must still be a yes.
        return "?" not in answer and _is_clear(kept, change)
    if len(kept) > 1 and _OPENER.fullmatch(kept[0]):
        kept = kept[1:]
    kept = [" ".join(_BOOKING_PHRASES.sub(" ", clause).split()) for clause in kept]
    return "?" not in answer and _is_clear(kept, change, _BOOKING_WORDS)


def _is_about(clause: str, change: Change) -> bool:
    """Whether ``clause`` names something of ``change``, or calls it "that one"."""
    names = {*change.practitioner.split(), *change.service.split()} & set(clause.split())
    patterns = (*_DATES, *_TIMES, re.compile(rf"\b{_WEEKDAY}\b"), _THAT_ONE)
    return bool(names) or any(pattern.search(clause) for pattern in patterns)


def _is_clear(clauses: list[str], change: Change, others: frozenset[str] = frozenset()) -> bool:
    """Whether ``clauses`` are a yes and nothing else.

    A lone "right" only shows that the caller is listening: "Right, Tuesday at two."
    """
    clauses = [clause for clause in clauses if clause]
    if _NO_YES.search(" ".join(clauses)) or clauses[-1:] in (["um"], ["uh"], ["hmm"]):
        return False
    for clause in clauses:
        if _CUT_OFF.search(clause) or _ASKS.match(clause):
            return False
        if not _only_agrees(clause, change, others):
            return False
    return _is_yes(", ".join(clause for clause in clauses if clause != "right"))


def _only_agrees(clause: str, change: Change, others: frozenset[str] = frozenset()) -> bool:
    """Whether ``clause`` holds nothing but agreement, ``others`` and the words of ``change``."""
    for pattern in (*_DATES, *_TIMES, re.compile(rf"\b{_WEEKDAY}\b")):
        clause = pattern.sub(" ", clause)
    named = {*change.practitioner.split(), *change.service.split(), *_AROUND_A_TIME}
    return set(clause.split()) <= _AGREEMENT | named | others


def count_times(text: str) -> int:
    """How many different times ``text``, in normalised words, names."""
    return len(set(_times(text)))


def picks_and_agrees(answer: str, change: Change) -> bool:
    """Whether ``answer`` names the time of ``change`` and is a clear yes as well.

    For two times that were offered together: "Two o'clock, yes." picks one, "Yes."
    alone doesn't. Only a whole time counts ("two o'clock", "two pm", "at two"),
    since "one" and "two" have other uses. Any word besides the time, the yes and the
    offer's own day and names means asking again: "after two o'clock" is another wish.
    """
    clauses = _clauses(answer)
    said = " . ".join(clauses)
    rest = said
    for pattern in _WHOLE_TIMES:
        rest = pattern.sub(" ", rest)
    if "?" in answer or rest == said or not any(_is_yes(clause) for clause in clauses):
        return False
    understood = all(_only_agrees(clause, change, _PICKING) for clause in rest.split(" . "))
    return understood and agrees(answer, change, cancels=False, moves_from=None)


def says_it_works(answer: str, change: Change) -> bool:
    """Whether ``answer`` only names the day or time of ``change`` and says it works.

    "Wednesday at one works." is a yes when that slot was just read back with a
    question; the caller of this function has to make sure of that. One word more
    ("... works better", "maybe ...", "next Wednesday ...") and it isn't.
    """
    clauses = _clauses(answer)
    if len(clauses) != 1 or "?" in answer or change.differs(clauses[0]):
        return False
    rest, named = clauses[0], 0
    for pattern in (*_DATES, *_TIMES, re.compile(rf"\b{_WEEKDAY}\b")):
        # "works" is part of some times: it tells "two works" from "two of us".
        rest, found = pattern.subn(lambda m: " works" if m[0].endswith("works") else " ", rest)
        named += found
    words = rest.split()
    return named > 0 and words[-1:] == ["works"] and set(words[:-1]) <= _AROUND_A_TIME


def spoken_time(text: str) -> str | None:
    """One spoken time as HH:MM ("half past ten"), or ``None`` if there isn't exactly one.

    Without "am", "pm" or a part of the day, an hour before seven is in the
    afternoon: the clinic opens at eight.
    """
    said = normalize_en(text)
    if re.fullmatch(r"(?:at )?(?:noon|midday)", said):
        return "12:00"
    times = set(_times(said if said.startswith("at ") else f"at {said}"))
    if len(times) != 1:
        return None
    word, minute, half = times.pop()
    if not half and re.search(r"\bin the morning$", said):
        half = "am"
    elif not half and re.search(r"\b(?:in the (?:afternoon|evening)|at night)$", said):
        half = "pm"
    hour = _HOURS.index(word) + 1
    if half:
        hour = hour % 12 + (12 if half == "pm" else 0)
    elif hour < _FIRST_MORNING_HOUR:
        hour += 12
    return f"{hour:02d}:{_minutes(minute):02d}"


def spoken_day(text: str, *, today: date) -> date | None:
    """The day that ``text`` names ("next Wednesday"), or ``None`` if there isn't exactly one.

    A weekday is the next one there is, today included; "next Monday" on a Monday
    is a week later. A date is never in the past, unless it is an ISO date.
    """
    try:
        return date.fromisoformat(text.strip())
    except ValueError:
        said = re.sub(r"^on |(?: in the)? (?:morning|afternoon|evening)$", "", normalize_en(text))
        said = _SHORT_WEEKDAY.sub(lambda m: _WEEKDAYS[_SHORT_WEEKDAYS.index(m[1])], said)
    if said in _NAMED_DAYS:
        return today + timedelta(days=_NAMED_DAYS[said])
    if later := re.fullmatch(r"(?:a|one) week from (.+)", said):
        start = spoken_day(later[1], today=today)
        return None if start is None else start + timedelta(weeks=1)
    if match := _IN_NEXT_WEEK.fullmatch(said):
        monday = today + timedelta(days=7 - today.weekday())
        return monday + timedelta(days=_WEEKDAYS.index(match["before"] or match["after"]))
    if match := re.fullmatch(rf"(?P<next>next )?(?:this )?(?:coming )?(?P<day>{_WEEKDAY})", said):
        ahead = (_WEEKDAYS.index(match["day"]) - today.weekday()) % len(_WEEKDAYS)
        return today + timedelta(days=ahead or (len(_WEEKDAYS) if match["next"] else 0))
    return _spoken_date(said, today)


def _spoken_date(said: str, today: date) -> date | None:
    """The next day with this date ("wednesday november fourth", "the fourth")."""
    match = _WHOLE_DATE.fullmatch(said)
    if match is None:
        return None
    number = _DAY_NUMBERS[match["day"] or match["day_first"]]
    month = match["month"] or match["month_after"]
    for ahead in range(13):
        year, zero_based = divmod(today.year * 12 + today.month - 1 + ahead, 12)
        if month and _MONTHS[zero_based] != month:
            continue
        try:
            found = date(year, zero_based + 1, number)
        except ValueError:
            continue
        if found >= today:
            weekday = match["weekday"]
            return found if weekday in (None, _WEEKDAYS[found.weekday()]) else None
    return None


def _minutes(words: str) -> int:
    """ "forty five" as 45; "oh five" and "" work too."""
    return sum(_NUMBERS.get(word, 0) for word in words.split())


def _is_yes(text: str) -> bool:
    return classify_affirmation(text) is Affirmation.YES


def _is_this_move(echo: re.Match[str], new: Change, old: Change) -> bool:
    if echo["origin"] and old.differs(f"on {echo['origin']}"):
        return False
    target = echo["target"]
    if not target:
        return True
    if new.differs(f"at {target}" if target in _HOURS else f"on {target}"):
        return False
    rest = re.sub(rf"\b{_WEEKDAY}\b", " ", target)
    for pattern in (*_DATES, *_TIMES):
        rest = pattern.sub(" ", rest)
    return set(rest.split()) <= _TARGET_WORDS | set(new.practitioner.split()) | {"with"}


def _clauses(text: str) -> list[str]:
    """The answer's clauses, normalised; "2 p.m." and "2:30" stay whole.

    Without the "mm-hm" of a caller who was still listening: it's no yes, but no reason
    to doubt the one after it either.
    """
    whole = re.sub(r"\b([ap])\.\s?m\b\.?", r"\1m", text, flags=re.IGNORECASE)
    parts = [part for part in map(normalize_en, re.split(r"[.,;!?]+", whole)) if part]
    while parts and (listening := _LISTENING.match(parts[0])):
        parts[0] = parts[0][listening.end() :]
        parts = parts if parts[0] else parts[1:]
    return parts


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


def _another_date(own: str, said: str) -> bool:
    """Whether ``said`` names a date that isn't ``own``; never when that isn't known."""
    month, _, day = own.partition(" ")
    return bool(own) and any(
        match["day"] != day or match.groupdict().get("month", month) != month
        for pattern in _DATES
        for match in pattern.finditer(said)
    )


def _in_another_part(own: _Time, said: str) -> bool:
    """Whether ``said`` names a part of the day that ``own`` isn't in."""
    hour, _, half = own
    evening = half == "pm" and _FIRST_EVENING_HOUR <= _HOURS.index(hour) + 1 < len(_HOURS)
    return (
        (half == "pm" and re.search(r"\bmorning\b", said) is not None)
        or (half == "am" and re.search(r"\bafternoon\b", said) is not None)
        or (not evening and re.search(r"\b(?:evening|tonight)\b", said) is not None)
    )


def _same_time(said: _Time, own: _Time) -> bool:
    return said[:2] == own[:2] and said[2] in ("", own[2])
