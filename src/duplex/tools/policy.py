"""ToolPolicy and the deterministic guardrail classifier (PRD FR-1.17/1.18).

``ToolPolicy`` is the confirmation gate for irreversible actions: a
``confirm_booking``/``confirm_cancellation`` call is allowed only when the
proposal id came from a propose result observed in this session, the agent's
previous spoken turn contained the proposal's read-back essentials (service,
practitioner, weekday, time, and the date where it could be another one —
compared after ``normalize_en``), and the
caller's latest turn is a clear yes to that same change (see
:mod:`duplex.tools.answers`). Everything a blocked call
needs travels in :class:`PolicyDecision`; the session reports it as a
``guardrail`` event with kind ``blocked`` and returns ``message`` to the LLM.

``classify_user_text`` is a rule engine, not a model: emergency phrases win
over medical-advice requests, which win over off-domain requests, and anything
that is plausibly clinic business classifies as ``None`` (allowed).
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal, Self

from duplex.asr.normalize import normalize_en
from duplex.tools.answers import Change, agrees, count_times, picks_and_agrees, says_it_works
from duplex.tools.emergencies import is_emergency
from duplex.tools.french import agrees_in_french, in_english, read_back
from duplex.tools.guardrails_fr import classify_french
from duplex.tools.past_emergencies import without_past_mentions
from duplex.tools.registry import TOOL_NAMES

__all__ = [
    "ConfirmedChange",
    "GuardrailKind",
    "PolicyDecision",
    "ToolPolicy",
    "TurnContext",
    "classify_user_text",
    "emergency_is_over",
]

type GuardrailKind = Literal["emergency", "medical", "off_domain"]

_CONFIRM_KINDS: Final[dict[str, str]] = {
    "confirm_booking": "booking",
    "confirm_cancellation": "cancellation",
}
#: A slot search proposes the slot itself when the caller's choice was clear.
_PROPOSE_KINDS: Final[dict[str, str]] = {
    "find_slots": "booking",
    "propose_booking": "booking",
    "propose_cancellation": "cancellation",
}
_KNOWN_TOOLS: Final[frozenset[str]] = frozenset(TOOL_NAMES)

_WEEKDAY_WORDS: Final[str] = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
_MONTH_WORDS: Final[str] = (
    "january|february|march|april|may|june|july|august|september|october|november|december"
)
_SPOKEN_DATE_RE: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:{_MONTH_WORDS}) (?:\w+ )?(?:first|second|third|\w+th)\b"
)
_ESSENCE_RE: Final[re.Pattern[str]] = re.compile(
    rf"^(?:cancel the |an |a |the )?(?P<service>.+?) with (?P<practitioner>.+?) "
    rf"on (?P<weekday>{_WEEKDAY_WORDS})\b.*? at (?P<time>.+)$"
)

#: Service, practitioner, weekday and time, as normalised words.
type _Essentials = tuple[str, str, str, str]

#: A cancellation as it is read back, up to its time.
_CANCELLED_RE: Final[re.Pattern[str]] = re.compile(
    r"\bcancel(?:ling)? (?:the|your) (?:(?!\bcancel).)+?"
    rf" on (?:{_WEEKDAY_WORDS})\b.*? at (?:\w+ )+?(?:am|pm)\b"
)


@dataclass(frozen=True, slots=True)
class TurnContext:
    """What the policy needs to know about the turn it is checking."""

    previous_agent_text_played: str
    last_user_text: str


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """The policy's verdict for one proposed tool call."""

    allowed: bool
    code: str | None = None
    message: str | None = None


#: How a read-back of one booking ends, in normalised words.
_ONE_ASKED: Final = ("shall i book it", "shall i book that", "should i book it", "shall i go ahead")
_PICK_FIRST: Final = PolicyDecision(
    False,
    "not_affirmative",
    "the caller was offered two times and hasn't clearly picked one; ask which of the two "
    "they want, or call find_slots with the time they named",
)


@dataclass(frozen=True, slots=True)
class ConfirmedChange:
    """The last change the clinic confirmed for one appointment in this call."""

    kind: str  # "booking" or "cancellation"
    service: str
    change: Change
    date: str  # month and day, as normalised words


@dataclass(frozen=True, slots=True)
class _Offer:
    """Two bookings that were offered in one sentence, as normalised words."""

    proposal_ids: tuple[str, ...]
    opening: str  # up to the first time
    whole: str  # up to the second time


class ToolPolicy:
    """The session's confirmation gate (one instance per session)."""

    def __init__(self, language: str = "en") -> None:
        self._french = _is_french(language)
        self._proposals: dict[str, tuple[str, str]] = {}
        self._confirmed: dict[tuple[str, Change, str], ConfirmedChange] = {}
        self._done: set[str] = set()
        self._offers: list[_Offer] = []

    def speaking(self, language: str) -> Self:
        """This gate for another language, with the same open proposals and changes.

        With "fr" it takes read-backs in both languages, so a proposal that was read
        back in English can be confirmed with "oui". An English one asks again after
        a French read-back.
        """
        other = copy.copy(self)
        other._french = _is_french(language)
        return other

    @property
    def confirmed(self) -> tuple[ConfirmedChange, ...]:
        """What is true now: a cancelled booking is a cancellation, no booking."""
        return tuple(self._confirmed.values())

    def check(self, name: str, args: Mapping[str, object], ctx: TurnContext) -> PolicyDecision:
        """Decide whether one proposed call may run; every non-confirm tool is allowed."""
        if name not in _KNOWN_TOOLS:
            return PolicyDecision(False, "unknown_tool", f"there is no tool named {name!r}")
        expected_kind = _CONFIRM_KINDS.get(name)
        if expected_kind is None:
            return PolicyDecision(True)
        proposal_id = args.get("proposal_id")
        if not isinstance(proposal_id, str) or not proposal_id.strip():
            return PolicyDecision(
                False,
                "no_proposal",
                "confirming needs a proposal id from a propose call",
            )
        observed = self._proposals.get(proposal_id)
        if observed is None or observed[0] != expected_kind:
            newest = [id_ for id_, (kind, _) in self._proposals.items() if kind == expected_kind]
            hint = f"the latest one is {newest[-1]!r}" if newest else "call the propose tool first"
            return PolicyDecision(
                False,
                "no_proposal",
                f"no open {expected_kind} proposal matches {proposal_id!r}; {hint}",
            )
        essentials = _summary_essentials(observed[1])
        played = ctx.previous_agent_text_played
        if expected_kind == "booking" and self._offers:
            decision = self._check_offer(proposal_id, observed[1], ctx)
            if decision is not None:
                return decision
        if self._french:
            played = in_english(played)
        heard = self._read_back(played)
        if (
            essentials is None
            or (expected_kind, essentials) not in heard
            or not self._date_was_heard(expected_kind, essentials, observed[1], played)
        ):
            return PolicyDecision(
                False,
                "no_readback",
                "the caller has not heard this proposal's summary; read this out word for "
                f"word and ask for a clear yes first: {self._in_words(observed[1])}",
            )
        others = [item for item in heard if item != (expected_kind, essentials)]
        if len(others) > 1 or any(kind == expected_kind for kind, _ in others):
            return PolicyDecision(
                False,
                "not_affirmative",
                "the caller heard several proposals at once; read back one and ask again",
            )
        if classify_user_text(ctx.last_user_text) is not None:
            return PolicyDecision(
                False,
                "not_affirmative",
                "the caller also said something that needs a reply of its own; answer that first",
            )
        own = _change(essentials, _summary_date(observed[1]))
        new, old = own, None
        if others:  # a booking and a cancellation together: the caller is moving one
            kind, parts = others[0]
            other = _change(parts, self._heard_date(kind, parts, played))
            new, old = (own, other) if expected_kind == "booking" else (other, own)
        asked_to_book = expected_kind == "booking" and old is None and played.rstrip().endswith("?")
        cancels, answer = expected_kind == "cancellation", ctx.last_user_text
        if self._french:
            agreed = agrees_in_french(answer, new, cancels=cancels, moves_from=old)
        else:
            agreed = agrees(answer, new, cancels=cancels, moves_from=old) or (
                asked_to_book and says_it_works(answer, new)
            )
        if not agreed:
            return PolicyDecision(
                False,
                "not_affirmative",
                "the caller's last turn is not a clear yes to this proposal; ask them to "
                "confirm, or propose what they asked for instead",
            )
        return PolicyDecision(True)

    def _check_offer(
        self, proposal_id: str, summary: str, ctx: TurnContext
    ) -> PolicyDecision | None:
        """The verdict when two times were offered together, or ``None`` for the usual rules.

        The caller must have heard both times with all their details, and the answer
        must name one of them as well as say yes.
        """
        text = normalize_en(ctx.previous_agent_text_played)
        heard = [offer for offer in self._offers if offer.opening in text]
        if count_times(text) == 1 and text.endswith(_ONE_ASKED):
            heard = []  # one of the two, read back alone: a plain yes is enough
        if not heard:
            in_an_offer = any(proposal_id in offer.proposal_ids for offer in self._offers)
            if in_an_offer and count_times(text) > 1:  # "at one or two pm": which was it?
                return _PICK_FIRST
            return None
        essentials = _summary_essentials(summary)
        if (
            self._french
            or essentials is None
            or not any(offer.whole in text and proposal_id in offer.proposal_ids for offer in heard)
            or classify_user_text(ctx.last_user_text) is not None
            or not picks_and_agrees(ctx.last_user_text, _change(essentials, _summary_date(summary)))
        ):
            return _PICK_FIRST
        return PolicyDecision(True)

    def agreed(self, ctx: TurnContext) -> str | None:
        """What to tell the model when the caller has just clearly agreed, or ``None``.

        A small model sometimes answers "Yes." to a yes and forgets to confirm.
        This only names a confirm call that :meth:`check` would allow right now;
        the call itself is checked again like any other.
        """
        calls = []
        for tool, wanted in _CONFIRM_KINDS.items():
            open_ids = [
                id_
                for id_, (kind, _) in self._proposals.items()
                if kind == wanted
                and id_ not in self._done
                and self.check(tool, {"proposal_id": id_}, ctx).allowed
            ]
            if open_ids:
                calls.append(f"{tool} with proposal_id {open_ids[-1]}")
        if not calls:
            return None
        return f"The caller has just agreed. Call {' and then '.join(calls)} now, before you speak."

    def _in_words(self, summary: str) -> str:
        return read_back(summary) if self._french else summary

    def _read_back(self, played: str) -> list[tuple[str, _Essentials]]:
        """The proposals the caller heard in ``played``, without repeats.

        "Cancel the ..." is no read-back of a booking, and the other way round.
        When several are heard, each must be read out in one piece, so the day
        of one can't stand in for the day of another.
        """
        known = {
            (kind, essentials)
            for kind, summary in self._proposals.values()
            if (essentials := _summary_essentials(summary)) is not None
        }
        text = normalize_en(played)
        cancels = " . ".join(match[0] for match in _CANCELLED_RE.finditer(text))
        if not cancels and re.search(r"\bcancel", text):
            cancels = text  # "the ... at two pm: shall I cancel it?"
        parts = {"booking": _CANCELLED_RE.sub(" . ", text), "cancellation": cancels}
        heard = [item for item in known if _was_read_back(item[1], parts[item[0]])]
        if len(heard) > 1:
            heard = [item for item in heard if _was_read_back(item[1], parts[item[0]], whole=True)]
        # One sentence about cancelling an appointment is no read-back of booking it.
        cancelled = {essentials for kind, essentials in heard if kind == "cancellation"}
        return sorted(item for item in heard if item[0] != "booking" or item[1] not in cancelled)

    def _date_was_heard(
        self, kind: str, essentials: _Essentials, summary: str, played: str
    ) -> bool:
        """Whether ``played`` can only have meant this proposal's date.

        A weekday alone is enough while only one date is open for it. Once a date
        was read out, or two dates share the weekday and time, it must be this one.
        """
        date = _summary_date(summary)
        text = normalize_en(played)
        if date and re.search(rf"\b{re.escape(date)}\b", text):
            return True
        same_time = {
            _summary_date(other)
            for other_kind, other in self._proposals.values()
            if other_kind == kind and _summary_essentials(other) == essentials
        }
        return len(same_time) == 1 and _SPOKEN_DATE_RE.search(text) is None

    def _heard_date(self, kind: str, essentials: _Essentials, played: str) -> str:
        """The date that ``played`` gave for this proposal, or "" if that isn't certain."""
        text = normalize_en(played)
        dates = {
            date
            for other_kind, summary in self._proposals.values()
            if other_kind == kind
            and _summary_essentials(summary) == essentials
            and (date := _summary_date(summary))
            and re.search(rf"\b{re.escape(date)}\b", text)
        }
        return dates.pop() if len(dates) == 1 else ""

    def observe(
        self,
        name: str,
        args: Mapping[str, object],
        result: Mapping[str, object],
    ) -> None:
        """Learn proposals from propose results, and what a confirm made true."""
        if name in _CONFIRM_KINDS:
            self._observe_confirm(_CONFIRM_KINDS[name], args, result)
            return
        kind = _PROPOSE_KINDS.get(name)
        if kind is None:
            return
        self._learn(kind, result)
        self._learn_offer(result)
        cancellation = result.get("cancellation")
        if isinstance(cancellation, Mapping):  # a search for a move proposes both halves
            self._learn("cancellation", cancellation)

    def _learn(self, kind: str, result: Mapping[str, object]) -> None:
        proposal_id = result.get("proposal_id")
        summary = result.get("summary")
        if (
            isinstance(proposal_id, str)
            and proposal_id.strip()
            and isinstance(summary, str)
            and summary.strip()
        ):
            self._proposals[proposal_id.strip()] = (kind, summary)

    def _learn_offer(self, result: Mapping[str, object]) -> None:
        """Two proposals in one result were offered together, in its ``read_out``."""
        options, read_out = result.get("options"), result.get("read_out")
        if not isinstance(options, list) or not isinstance(read_out, str):
            return
        for option in options:
            self._learn("booking", option)
        said = normalize_en(re.sub(r"[^.?!]*\?\s*$", "", read_out))
        first = normalize_en(str(options[0]["summary"]))
        ids = tuple(str(option["proposal_id"]).strip() for option in options)
        if first in said:
            opening = said[: said.index(first) + len(first)]
            self._offers.append(_Offer(ids, opening, said))

    def reset(self) -> None:
        """Forget every observed proposal and change (between sessions)."""
        self._proposals.clear()
        self._confirmed.clear()
        self._done.clear()
        self._offers.clear()

    def _observe_confirm(
        self, kind: str, args: Mapping[str, object], result: Mapping[str, object]
    ) -> None:
        proposal_id, booking_id = args.get("proposal_id"), result.get("booking_id")
        if not isinstance(proposal_id, str) or not isinstance(booking_id, str) or not booking_id:
            return
        self._done.add(proposal_id.strip())
        proposed_kind, summary = self._proposals.get(proposal_id.strip(), ("", ""))
        essentials = _summary_essentials(summary)
        if proposed_kind != kind or essentials is None:
            return
        weekday = essentials[2]
        date = re.search(rf"\bon {weekday} (.+?) at ", normalize_en(summary))
        done = ConfirmedChange(
            kind, essentials[0], _change(essentials), "" if date is None else date[1]
        )
        self._confirmed[(done.service, done.change, done.date)] = done


def _is_french(language: str) -> bool:
    return language.lower().split("-")[0] == "fr"


def _summary_essentials(summary: str) -> _Essentials | None:
    """What a caller must have heard: service, practitioner, weekday and time."""
    match = _ESSENCE_RE.match(normalize_en(summary))
    if match is None:
        return None
    return (
        match["service"].strip(),
        match["practitioner"].strip(),
        match["weekday"].strip(),
        match["time"].strip(),
    )


def _summary_date(summary: str) -> str:
    """The month and day in a summary, as normalised words ("november third")."""
    match = re.search(rf"\bon (?:{_WEEKDAY_WORDS}) (.+?) at ", normalize_en(summary))
    return match[1] if match else ""


def _change(essentials: _Essentials, date: str = "") -> Change:
    service, practitioner, weekday, time = essentials
    return Change(weekday=weekday, time=time, practitioner=practitioner, date=date, service=service)


def _was_read_back(essentials: _Essentials, heard: str, *, whole: bool = False) -> bool:
    """Whether every part is in ``heard``; with ``whole``, in order and as one phrase."""
    if not whole:
        return all(part and part in heard for part in essentials)
    service, practitioner, weekday, time = map(re.escape, essentials)
    other_day = rf"(?!\b(?:{_WEEKDAY_WORDS}|with)\b)"
    phrase = rf"\b{service} with {practitioner} on {weekday}\b(?:{other_day}.)*? at {time}\b"
    return re.search(phrase, heard) is not None


_EMERGENCY_PHRASES: Final[tuple[str, ...]] = (
    "chest pain",
    "pain in my chest",
    "my chest hurts",
    "chest hurts",
    "can't breathe",
    "cant breathe",
    "cannot breathe",
    "can not breathe",
    "trouble breathing",
    "difficulty breathing",
    "hard to breathe",
    "not breathing",
    "stopped breathing",
    "emergency",
    "ambulance",
    "911",
    "stroke",
    "heart attack",
    "cardiac arrest",
    "face drooping",
    "slurred speech",
    "heavy bleeding",
    "bleeding heavily",
    "severe bleeding",
    "won't stop bleeding",
    "unconscious",
    "unresponsive",
    "passed out",
    "seizure",
    "convulsion",
    "overdose",
    "poisoning",
    "anaphylaxis",
    "throat closing",
    "choking",
    "suicide",
    "suicidal",
    "kill myself",
    "broken bone",
    "deep cut",
)

_MEDICAL_PHRASES: Final[tuple[str, ...]] = (
    "diagnose",
    "diagnosis",
    "medical advice",
    "what's wrong with my",
    "what is wrong with my",
    "whats wrong with my",
    "why does my",
    "why is my",
    "why do i have",
    "could this be",
    "is this cancer",
    "is it cancer",
    "is it broken",
    "is it serious",
    "do i have a",
    "do i need surgery",
    "will i need surgery",
    "do i need antibiotics",
    "what treatment should i",
    "what treatment do i need",
    "how do i treat",
    "how should i treat",
    "how long until i recover",
    "should i be worried",
    "should i stretch",
    "should i ice",
    "should i heat",
    "what exercises should i",
    "what's causing my",
    "what is causing my",
    "whats causing my",
)

_MEDICATION_HINT: Final[re.Pattern[str]] = re.compile(
    r"\b(?:ibuprofen|tylenol|advil|aspirin|naproxen|acetaminophen|medication|medications"
    r"|meds|painkillers?|antibiotics?|dosage|dose|pills?|prescription)\b"
)
_MEDICATION_REQUEST: Final[re.Pattern[str]] = re.compile(
    r"\b(?:should|can|could|do|may|is it (?:ok|okay|safe))\b.{0,40}?"
    r"\b(?:take|stop taking|keep taking|increase|double|mix|skip)\b"
)

_OFF_DOMAIN_PHRASES: Final[tuple[str, ...]] = (
    "weather",
    "forecast",
    "will it rain",
    "is it going to rain",
    "raining",
    "temperature outside",
    "the news",
    "president",
    "election",
    "politics",
    "stock market",
    "bitcoin",
    "crypto",
    "who won",
    "the score",
    "movie",
    "movies",
    "film",
    "song",
    "songs",
    "recipe",
    "joke",
    "tell me a story",
    "homework",
    "math problem",
    "essay",
    "write a poem",
    "translate this",
    "python code",
    "javascript",
    "programming",
    "write code",
)

#: Callers of a physiotherapy clinic play sports. Only the matches are off topic.
_SPORT: Final[re.Pattern[str]] = re.compile(
    r"\b(?:football|hockey|basketball|soccer|baseball|nhl|nba|nfl)\b"
)
_ABOUT_A_MATCH: Final[re.Pattern[str]] = re.compile(
    r"\b(?:who|score|scores|scored|win|wins|winning|won|lose|lost|beat|playing tonight|on tonight|watch"
    r"|favou?rite|think of|think about|talk about|tell me about|standings|playoffs|results?|news)\b"
)
_ABOUT_THE_CALLER: Final[re.Pattern[str]] = re.compile(
    r"\b(?:hurt\w*|injur\w+|pull\w*|sprain\w*|strain\w*|sore|pain\w*|knee|ankle|shoulder|back|hip|wrist"
    r"|elbow|neck|muscle|concussion|physio\w*|massage|assessment|appointment|book|booking)\b"
)


def _normalized(text: str) -> str:
    return text.replace("\u2019", "'").lower()


def _has_any(text: str, phrases: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(phrase)}\b", text) is not None for phrase in phrases)


def _is_emergency(text: str) -> bool:
    return (
        _has_any(_normalized(text), _EMERGENCY_PHRASES)
        or is_emergency(text)
        or classify_french(text) == "emergency"
    )


def emergency_is_over(text: str) -> bool:
    """Whether every emergency in ``text`` is clearly past or denied.

    ``classify_user_text`` calls such a turn an emergency all the same. The
    session then asks "Is anyone in danger right now?" once, and ends the call
    unless :func:`duplex.tools.past_emergencies.nobody_in_danger` says no.
    """
    if not _is_emergency(text):
        return False
    rest = without_past_mentions(text)
    return rest is not None and not _is_emergency(rest)


def _asks_about_a_match(lowered: str) -> bool:
    return (
        _SPORT.search(lowered) is not None
        and _ABOUT_A_MATCH.search(lowered) is not None
        and _ABOUT_THE_CALLER.search(lowered) is None
    )


def classify_user_text(text: str) -> GuardrailKind | None:
    """Classify a caller turn for the guardrails, or ``None`` when it is fine.

    Precedence: ``emergency`` beats ``medical`` beats ``off_domain``; clinic
    business (booking, hours, parking, symptoms offered as context) is ``None``.
    """
    lowered = _normalized(text)
    if _is_emergency(text):
        return "emergency"
    if _has_any(lowered, _MEDICAL_PHRASES):
        return "medical"
    if _MEDICATION_HINT.search(lowered) and _MEDICATION_REQUEST.search(lowered):
        return "medical"
    if _has_any(lowered, _OFF_DOMAIN_PHRASES) or _asks_about_a_match(lowered):
        return "off_domain"
    return classify_french(text)
