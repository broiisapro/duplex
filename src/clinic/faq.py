"""FAQ content and keyword/fuzzy matching for the fictional clinic line.

Every answer below is written for **Harbourview Physio (fictional demo
clinic)** and is invented for the Duplex demo — including the address, the
phone number and the prices. The matcher is deliberately small and
deterministic (no third-party search library): keyword phrases score highest,
whole-token overlap next, and close spelling variants (edit distance via
``difflib``) last, with ties broken by entry id so results are stable.
"""

from __future__ import annotations

import difflib
import re

from pydantic import BaseModel, ConfigDict

#: Maximum number of matches returned for a query.
FAQ_LIMIT = 5

#: Minimum score for a match to be returned at all.
MIN_SCORE = 1.0

#: Function words ignored when scoring token overlap.
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "at",
        "be",
        "can",
        "could",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "please",
        "the",
        "to",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "would",
        "you",
        "your",
    }
)

_WORDS_RE = re.compile(r"[a-z0-9$']+")


class FAQEntry(BaseModel):
    """One question/answer pair of the fictional clinic's FAQ."""

    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    answer: str
    keywords: tuple[str, ...] = ()


FAQ_ENTRIES: tuple[FAQEntry, ...] = (
    FAQEntry(
        id="hours",
        question="What are your opening hours?",
        answer=(
            "Harbourview Physio is open Monday to Friday 8 AM to 6 PM, with a "
            "lunch break from 12 to 1, and Saturday 9 AM to 1 PM. We are closed "
            "on Sundays."
        ),
        keywords=("hours", "open", "opening", "close", "closing", "what time", "weekend"),
    ),
    FAQEntry(
        id="location",
        question="Where are you located?",
        answer=(
            "The clinic is at Unit 3, 482 Harbourview Lane, Port Bellemere. "
            "That address is invented for this demo — Harbourview Physio is a "
            "fictional clinic."
        ),
        keywords=("location", "located", "address", "directions", "find you", "where are"),
    ),
    FAQEntry(
        id="parking",
        question="Is there parking at the clinic?",
        answer=(
            "Yes — parking is free in the lot behind the building, with two "
            "accessible spots beside the front door. The lot is fictional, like "
            "the rest of the clinic."
        ),
        keywords=("parking", "park", "lot", "car"),
    ),
    FAQEntry(
        id="prices",
        question="How much do treatments cost?",
        answer=(
            "Prices are in Canadian dollars before tax: initial assessment $145, "
            "follow-up treatment $85, sports massage $120, vestibular assessment "
            "$175, acupuncture $95 and therapeutic massage $105."
        ),
        keywords=("price", "prices", "cost", "how much", "fee", "fees", "rates", "charge"),
    ),
    FAQEntry(
        id="direct_billing",
        question="Do you offer direct billing to insurance?",
        answer=(
            "In general terms: the clinic offers direct billing to participating "
            "extended health insurers when your plan allows it. Bring your policy "
            "details and we will submit the claim for you; coverage always depends "
            "on your own plan."
        ),
        keywords=(
            "direct billing",
            "insurance",
            "extended health",
            "claim",
            "benefits",
            "coverage",
        ),
    ),
    FAQEntry(
        id="what_to_bring",
        question="What should I bring to my appointment?",
        answer=(
            "Bring photo ID, your insurance policy details if you plan to claim, "
            "comfortable clothing you can move in, and any referral or imaging "
            "reports you have."
        ),
        keywords=("bring", "what should i bring", "referral", "clothing", "paperwork", "id"),
    ),
    FAQEntry(
        id="cancellation_policy",
        question="What is your cancellation policy?",
        answer=(
            "Please give at least 24 hours notice to cancel or change an "
            "appointment. Late cancellations and missed visits may be charged a "
            "fee because that time is reserved for you."
        ),
        keywords=("cancellation", "cancel policy", "late", "no-show", "missed", "notice"),
    ),
    FAQEntry(
        id="first_visit",
        question="What happens at the first visit?",
        answer=(
            "The first visit is an initial assessment: the physiotherapist asks "
            "about your history, examines you and agrees a treatment plan with "
            "you. Plan for about an hour and arrive ten minutes early."
        ),
        keywords=("first visit", "first appointment", "initial", "what happens"),
    ),
    FAQEntry(
        id="accessibility",
        question="Is the clinic accessible?",
        answer=(
            "Yes: the clinic is on the ground floor with step-free access, "
            "automatic doors and an accessible washroom."
        ),
        keywords=("accessible", "accessibility", "wheelchair", "step-free", "stairs", "elevator"),
    ),
    FAQEntry(
        id="practitioners",
        question="Who works at the clinic?",
        answer=(
            "The team is Dana Whitfield and Priya Chandrasekhar "
            "(physiotherapists), Marcus Bellamy (registered massage therapist) "
            "and Yusuf Adeyemi (registered massage therapist and acupuncturist). "
            "All of them are fictional, like the clinic."
        ),
        keywords=("who works", "practitioner", "practitioners", "team", "staff", "therapist"),
    ),
    FAQEntry(
        id="services",
        question="What services do you offer?",
        answer=(
            "The clinic offers physiotherapy initial assessments and follow-ups, "
            "vestibular (dizziness and balance) assessments, sports and "
            "therapeutic massage, and acupuncture."
        ),
        keywords=(
            "services",
            "what do you offer",
            "treat",
            "treatment",
            "help with",
            "sports",
            "dizziness",
            "vertigo",
            "acupuncture",
            "massage",
        ),
    ),
    FAQEntry(
        id="real_clinic",
        question="Is this a real clinic?",
        answer=(
            "No — Harbourview Physio is a fictional demo clinic. The "
            "practitioners, prices, address and phone number are invented for a "
            "software demonstration."
        ),
        keywords=("real", "fictional", "actually exist", "does it exist", "demo", "fake"),
    ),
    FAQEntry(
        id="payment",
        question="How can I pay?",
        answer=(
            "You can pay by debit card, credit card or cash. If your extended "
            "health plan allows direct billing, the clinic can submit the claim "
            "for you."
        ),
        keywords=("pay", "payment", "debit", "credit", "cash", "card"),
    ),
    FAQEntry(
        id="contact",
        question="How do I contact the clinic?",
        answer=(
            "Call (555) 010-0134 or email hello@harbourviewphysio.example. Both "
            "are invented for this demo."
        ),
        keywords=("contact", "phone", "call", "email", "reach you", "phone number"),
    ),
)


def normalise(text: str) -> str:
    """Lowercase, strip punctuation and collapse whitespace."""
    cleaned = re.sub(r"[^a-z0-9\s$']", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize(text: str) -> list[str]:
    """Split normalised text into word tokens."""
    return _WORDS_RE.findall(normalise(text))


def _entry_tokens(entry: FAQEntry) -> list[str]:
    """Sorted token vocabulary of an entry (deterministic iteration order)."""
    return sorted(set(tokenize(entry.question) + tokenize(" ".join(entry.keywords))))


def score_entry(entry: FAQEntry, query: str, query_tokens: list[str]) -> float:
    """Score one entry against a query; higher is a better match."""
    normalised_query = f" {normalise(query)} "
    score = 0.0
    for keyword in entry.keywords:
        if f" {normalise(keyword)} " in normalised_query:  # "id" isn't in "Fridays"
            score += 3.0
    vocabulary = _entry_tokens(entry)
    for token in query_tokens:
        if token in vocabulary:
            score += 1.0
        elif len(token) >= 4:
            best = 0.0
            for candidate in vocabulary:
                if abs(len(candidate) - len(token)) > 2:
                    continue
                best = max(best, difflib.SequenceMatcher(None, token, candidate).ratio())
            if best >= 0.8:
                score += 1.0
    return score


def search(query: str, *, limit: int = FAQ_LIMIT) -> list[tuple[FAQEntry, float]]:
    """Rank FAQ entries for ``query``, best first; ties break on entry id."""
    query_tokens = [token for token in tokenize(query) if token not in _STOPWORDS]
    scored = [(entry, score_entry(entry, query, query_tokens)) for entry in FAQ_ENTRIES]
    scored = [(entry, score) for entry, score in scored if score >= MIN_SCORE]
    scored.sort(key=lambda item: (-item[1], item[0].id))
    return scored[:limit]


def top_answer(
    query: str, *, limit: int = FAQ_LIMIT
) -> tuple[str | None, list[tuple[FAQEntry, float]]]:
    """The best answer (or None) plus the ranked matches for ``query``."""
    matches = search(query, limit=limit)
    answer = matches[0][0].answer if matches else None
    return answer, matches
