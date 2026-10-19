"""ToolPolicy and the deterministic guardrail classifier (K28 §2; FR-1.17/1.18).

``ToolPolicy`` is the confirmation gate for irreversible actions: a
``confirm_booking``/``confirm_cancellation`` call is allowed only when the
proposal id came from a propose result observed in this session, the agent's
previous spoken turn contained the proposal's read-back essentials (service,
practitioner, weekday, time — compared after ``normalize_en``), and the
caller's latest turn classifies as a clear yes. Everything a blocked call
needs travels in :class:`PolicyDecision`; the session reports it as a
``guardrail`` event with kind ``blocked`` and returns ``message`` to the LLM.

``classify_user_text`` is a rule engine, not a model: emergency phrases win
over medical-advice requests, which win over off-domain requests, and anything
that is plausibly clinic business classifies as ``None`` (allowed).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal

from duplex.asr.normalize import normalize_en
from duplex.tools.registry import TOOL_NAMES
from duplex.turn.affirm import Affirmation, classify_affirmation

__all__ = ["GuardrailKind", "PolicyDecision", "ToolPolicy", "TurnContext", "classify_user_text"]

type GuardrailKind = Literal["emergency", "medical", "off_domain"]

_CONFIRM_KINDS: Final[dict[str, str]] = {
    "confirm_booking": "booking",
    "confirm_cancellation": "cancellation",
}
_PROPOSE_KINDS: Final[dict[str, str]] = {
    "propose_booking": "booking",
    "propose_cancellation": "cancellation",
}
_KNOWN_TOOLS: Final[frozenset[str]] = frozenset(TOOL_NAMES)

_WEEKDAY_WORDS: Final[str] = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
_ESSENCE_RE: Final[re.Pattern[str]] = re.compile(
    rf"^(?:cancel the |an |a |the )?(?P<service>.+?) with (?P<practitioner>.+?) "
    rf"on (?P<weekday>{_WEEKDAY_WORDS})\b.*? at (?P<time>.+)$"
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


class ToolPolicy:
    """The session's confirmation gate (one instance per session)."""

    def __init__(self) -> None:
        self._proposals: dict[str, tuple[str, str]] = {}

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
            return PolicyDecision(
                False,
                "no_proposal",
                f"no open {expected_kind} proposal matches {proposal_id!r}; "
                "call the propose tool first",
            )
        summary = observed[1]
        if not _summary_was_read_back(summary, ctx.previous_agent_text_played):
            return PolicyDecision(
                False,
                "no_readback",
                "the caller has not heard this proposal's summary; read it out and "
                "ask for a clear yes first",
            )
        if classify_affirmation(ctx.last_user_text) is not Affirmation.YES:
            return PolicyDecision(
                False,
                "not_affirmative",
                "the caller's last turn is not a clear yes; ask them to confirm",
            )
        return PolicyDecision(True)

    def observe(
        self,
        name: str,
        args: Mapping[str, object],
        result: Mapping[str, object],
    ) -> None:
        """Learn proposals from propose results (id -> kind + read-back summary)."""
        kind = _PROPOSE_KINDS.get(name)
        if kind is None:
            return
        proposal_id = result.get("proposal_id")
        summary = result.get("summary")
        if (
            isinstance(proposal_id, str)
            and proposal_id.strip()
            and isinstance(summary, str)
            and summary.strip()
        ):
            self._proposals[proposal_id.strip()] = (kind, summary)

    def reset(self) -> None:
        """Forget every observed proposal (between sessions)."""
        self._proposals.clear()


def _summary_essentials(summary: str) -> tuple[str, ...]:
    """The four parts a caller must have heard: service, practitioner, weekday, time."""
    match = _ESSENCE_RE.match(normalize_en(summary))
    if match is None:
        return ()
    return (
        match.group("service").strip(),
        match.group("practitioner").strip(),
        match.group("weekday").strip(),
        match.group("time").strip(),
    )


def _summary_was_read_back(summary: str, played: str) -> bool:
    essentials = _summary_essentials(summary)
    if not essentials or not played.strip():
        return False
    heard = normalize_en(played)
    return all(part and part in heard for part in essentials)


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
    "severe injury",
    "severe pain",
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
    "football",
    "hockey",
    "basketball",
    "soccer",
    "baseball",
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


def _normalized(text: str) -> str:
    return text.replace("\u2019", "'").lower()


def _has_any(text: str, phrases: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(phrase)}\b", text) is not None for phrase in phrases)


def classify_user_text(text: str) -> GuardrailKind | None:
    """Classify a caller turn for the guardrails, or ``None`` when it is fine.

    Precedence: ``emergency`` beats ``medical`` beats ``off_domain``; clinic
    business (booking, hours, parking, symptoms offered as context) is ``None``.
    """
    lowered = _normalized(text)
    if _has_any(lowered, _EMERGENCY_PHRASES):
        return "emergency"
    if _has_any(lowered, _MEDICAL_PHRASES):
        return "medical"
    if _MEDICATION_HINT.search(lowered) and _MEDICATION_REQUEST.search(lowered):
        return "medical"
    if _has_any(lowered, _OFF_DOMAIN_PHRASES):
        return "off_domain"
    return None
