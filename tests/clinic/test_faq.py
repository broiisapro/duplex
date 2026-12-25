"""FAQ content and matching, plus the ``GET /faq`` endpoint."""

from __future__ import annotations

import httpx

from clinic.faq import FAQ_ENTRIES, search


def test_at_least_twelve_entries_with_unique_ids() -> None:
    assert len(FAQ_ENTRIES) >= 12
    ids = [entry.id for entry in FAQ_ENTRIES]
    assert len(ids) == len(set(ids))
    for entry in FAQ_ENTRIES:
        assert entry.question.endswith("?")
        assert entry.answer
        assert entry.keywords


def test_entries_cover_the_required_topics() -> None:
    ids = {entry.id for entry in FAQ_ENTRIES}
    assert ids >= {
        "hours",
        "location",
        "parking",
        "prices",
        "direct_billing",
        "what_to_bring",
        "cancellation_policy",
        "first_visit",
        "accessibility",
        "practitioners",
        "services",
        "real_clinic",
    }


def test_real_clinic_answer_says_fictional() -> None:
    matches = search("is this a real clinic?")
    assert matches
    assert matches[0][0].id == "real_clinic"
    answer = matches[0][0].answer
    assert "No — Harbourview Physio is a fictional demo clinic." in answer
    assert "invented" in answer


def test_hours_location_and_prices_match() -> None:
    for question, expected in (
        ("What are your opening hours?", "hours"),
        ("where are you located?", "location"),
        ("how much does an initial assessment cost?", "prices"),
        ("do you offer direct billing to my insurance?", "direct_billing"),
        ("what should I bring to my first appointment?", "what_to_bring"),
        ("what is your cancellation policy?", "cancellation_policy"),
    ):
        matches = search(question)
        assert matches, question
        assert matches[0][0].id == expected, (question, matches[0][0].id)


def test_typo_is_matched_fuzzily() -> None:
    matches = search("do you have parkng")
    assert matches
    assert matches[0][0].id == "parking"


def test_unrelated_questions_match_nothing() -> None:
    assert search("what is the airspeed velocity of an unladen swallow") == []
    assert search("how are you") == []


def test_search_order_and_limit_are_stable() -> None:
    first = search("hours and parking and prices and insurance and massage")
    second = search("hours and parking and prices and insurance and massage")
    assert [entry.id for entry, _ in first] == [entry.id for entry, _ in second]
    assert len(first) <= 5
    scores = [score for _, score in first]
    assert scores == sorted(scores, reverse=True)


async def test_faq_endpoint_returns_best_answer_first(client: httpx.AsyncClient) -> None:
    response = await client.get("/faq", params={"q": "What are your opening hours?"})
    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "What are your opening hours?"
    assert body["answer"] is not None
    assert "Monday to Friday" in body["answer"]
    assert body["matches"][0]["id"] == "hours"
    assert body["matches"][0]["answer"] == body["answer"]
    assert body["matches"][0]["score"] >= 1.0


async def test_faq_endpoint_without_a_query_returns_nothing(client: httpx.AsyncClient) -> None:
    for params in ({}, {"q": "  "}):
        response = await client.get("/faq", params=params)
        assert response.status_code == 200
        body = response.json()
        assert body["answer"] is None
        assert body["matches"] == []


async def test_faq_endpoint_without_matches(client: httpx.AsyncClient) -> None:
    response = await client.get("/faq", params={"q": "quantum chromodynamics"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] is None
    assert body["matches"] == []


def test_the_french_answer_names_a_referral_the_way_callers_do() -> None:
    entry = next(entry for entry in FAQ_ENTRIES if entry.id == "what_to_bring")
    assert "ordonnance" in entry.answer_fr
    assert "demande de consultation" in entry.answer_fr
    assert "imagerie" in entry.answer_fr
    assert "références" not in entry.answer_fr
