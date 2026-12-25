"""Prompt constants and the Harbourview Physio system prompt."""

from __future__ import annotations

import re

import pytest

from duplex.agent.claims import UNCONFIRMED_CLAIM_TEXT, is_completion_claim
from duplex.agent.prompts import (
    _IN_FRENCH,
    _SYSTEM_PROMPT_TEMPLATE,
    DISCLOSURE_TEXT,
    EMERGENCY_TEXT,
    FILLER_TEXT,
    NO_REPLY_TEXT,
    RECORDING_NOTICE,
    fixed_texts,
    system_prompt,
)
from duplex.tools.read_outs import read_outs

#: The frozen tool registry (interfaces.md §3 / PRD FR-1.16).
TOOL_NAMES = (
    "get_services",
    "find_slots",
    "propose_booking",
    "confirm_booking",
    "get_booking",
    "propose_cancellation",
    "confirm_cancellation",
    "clinic_faq",
    "end_call",
)

TODAY = "2026-10-20"
PROMPT = system_prompt(TODAY)


def test_disclosure_text_is_exact() -> None:
    assert DISCLOSURE_TEXT == (
        "Hi, you've reached the Harbourview Physio demo line. I'm an AI assistant "
        "for this fictional clinic. How can I help you today?"
    )


def test_filler_and_recording_notice_are_exact() -> None:
    assert FILLER_TEXT == "One moment, let me check."
    assert RECORDING_NOTICE == "This call is now being recorded."


def test_no_reply_text_asks_again_and_claims_nothing() -> None:
    assert NO_REPLY_TEXT.endswith("?")
    assert len(NO_REPLY_TEXT.split()) <= 12
    assert not re.search(r"\b(book|confirm|cancel|appointment)", NO_REPLY_TEXT.lower())
    assert not is_completion_claim(NO_REPLY_TEXT)


def test_emergency_text_sends_the_caller_to_emergency_services() -> None:
    lowered = EMERGENCY_TEXT.lower()
    assert "hang up" in lowered
    assert "emergency" in lowered
    assert "911" in EMERGENCY_TEXT or "local emergency number" in lowered
    assert "medical advice" in lowered


def test_system_prompt_names_the_fictional_clinic_and_the_disclosure() -> None:
    assert "Harbourview Physio" in PROMPT
    assert "fictional demo clinic" in PROMPT
    assert "AI assistant" in PROMPT
    assert "already" in PROMPT


def test_system_prompt_pins_today_in_iso_and_spoken_form() -> None:
    assert "2026-10-20" in PROMPT
    assert "Tuesday, October 20, 2026" in PROMPT


def test_system_prompt_rejects_an_invalid_date() -> None:
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        system_prompt("20-10-2026")


def test_system_prompt_requires_readback_then_confirmation() -> None:
    assert "propose_booking" in PROMPT
    assert "confirm_booking" in PROMPT
    assert "word for word" in PROMPT
    assert "clear yes" in PROMPT
    assert "summary" in PROMPT


def test_system_prompt_requires_the_same_flow_for_cancellations() -> None:
    assert "propose_cancellation" in PROMPT
    assert "confirm_cancellation" in PROMPT


def test_system_prompt_carries_all_guardrails() -> None:
    lowered = PROMPT.lower()
    assert "medical advice" in lowered
    assert "diagnose" in lowered
    assert "emergency" in lowered
    assert "life-threatening" in lowered
    assert "decline" in lowered
    assert "not about harbourview physio" in lowered
    assert EMERGENCY_TEXT in PROMPT
    assert "end_call" in PROMPT


def test_system_prompt_is_a_spoken_style_prompt() -> None:
    lowered = PROMPT.lower()
    assert "one or two short sentences" in lowered
    assert "no lists" in lowered or "never use lists" in lowered
    assert "markdown" in lowered


def test_system_prompt_uses_tools_for_facts() -> None:
    assert "Never invent" in PROMPT
    assert "look every fact up with a tool" in PROMPT.lower()
    assert "prices" in PROMPT


def test_every_registry_tool_appears_with_the_right_spelling() -> None:
    for name in TOOL_NAMES:
        assert re.search(rf"\b{name}\b", PROMPT), f"tool {name!r} missing from the prompt"
        assert f'"{name}"' in PROMPT or f"`{name}`" in PROMPT or f"- {name}:" in PROMPT, (
            f"tool {name!r} is not marked as a tool in the prompt"
        )


def _edit_distance_at_most_one(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) <= 1
    shorter, longer = (a, b) if len(a) < len(b) else (b, a)
    i = 0
    while i < len(shorter) and shorter[i] == longer[i]:
        i += 1
    return shorter[i:] == longer[i + 1 :]


def test_no_tool_name_appears_misspelled() -> None:
    candidates = set(re.findall(r"\b[a-z][a-z_]*_[a-z]+\b", PROMPT))
    for candidate in candidates:
        if candidate in TOOL_NAMES:
            continue
        for name in TOOL_NAMES:
            if _edit_distance_at_most_one(candidate, name):
                raise AssertionError(f"{candidate!r} looks like a misspelling of {name!r}")


def test_system_prompt_has_few_shot_examples_of_the_tool_flow() -> None:
    assert PROMPT.count("Example ") >= 2
    assert "propose_booking(" in PROMPT
    assert "confirm_booking(" in PROMPT
    assert "find_slots(" in PROMPT
    assert "end_call({}" in PROMPT


def test_system_prompt_proposes_the_time_the_caller_named() -> None:
    assert "caller's own words" in PROMPT
    assert "requested_time_free" in PROMPT
    assert "read_out" in PROMPT


def test_system_prompt_teaches_moving_a_booking() -> None:
    move = PROMPT[PROMPT.index("# Moving") :]
    steps = ["find_slots", "moving_booking_id", "confirm_booking", "confirm_cancellation"]
    assert [move.index(step) for step in steps] == sorted(move.index(step) for step in steps)


def test_system_prompt_uses_the_reference_from_this_call() -> None:
    assert "Never ask for the reference of a booking you made in this call" in PROMPT


def test_system_prompt_sends_clinic_facts_to_the_faq_tool() -> None:
    assert "always call clinic_faq" in PROMPT


def test_system_prompt_holds_no_scenario_answers() -> None:
    """The examples use another service, day and time than the evaluation calls."""
    for scenario_line in ("Wednesday at one", "Tuesday at two", "two o'clock works"):
        assert scenario_line.lower() not in PROMPT.lower()


def test_system_prompt_holds_no_ids_the_model_could_copy() -> None:
    """The model once passed an example's booking id to a tool as if it were real."""
    assert re.search(r"\b(?:bk|prop)_[0-9a-f]{4,}|\bslot_[a-z]+_", PROMPT) is None


def test_system_prompt_says_a_search_can_return_a_proposal() -> None:
    choosing = PROMPT[PROMPT.index("# Choosing a time") : PROMPT.index("# Booking and")]
    assert "proposal_id" in choosing
    assert "already proposed" in choosing


def test_system_prompt_puts_the_confirm_before_the_good_news() -> None:
    assert "call the confirm tool first, before you say a word" in " ".join(PROMPT.split())
    assert "Never speak for the caller" in PROMPT


def test_system_prompt_holds_no_facts_the_model_could_repeat() -> None:
    """The model quoted an example price and example free times as if they were real."""
    assert "dollars" not in PROMPT
    assert re.search(r"I have (?:\d|a quarter|half|noon|one|two|ten)", PROMPT) is None


def test_system_prompt_shows_a_move() -> None:
    examples = PROMPT[PROMPT.index("# Examples") :]
    assert '"moving_booking_id": the booking_id' in " ".join(examples.split())


def test_system_prompt_takes_the_price_from_the_search() -> None:
    assert "about_service" in PROMPT
    assert "get_services" in PROMPT[PROMPT.index("# Facts") : PROMPT.index("# Tools")]


def test_the_english_fixed_sentences_are_the_constants() -> None:
    texts = fixed_texts()
    assert texts.disclosure == DISCLOSURE_TEXT
    assert texts.filler == FILLER_TEXT
    assert texts.no_reply == NO_REPLY_TEXT
    assert texts.emergency == EMERGENCY_TEXT
    assert texts.recording_notice == RECORDING_NOTICE
    assert texts.unconfirmed_claim == UNCONFIRMED_CLAIM_TEXT
    assert fixed_texts("en-US") == fixed_texts("de") == texts


def test_the_french_caller_hears_that_this_is_an_ai_first() -> None:
    texts = fixed_texts("fr")
    assert fixed_texts("fr-CA") == texts
    assert "assistante IA" in texts.disclosure
    assert "fictive" in texts.disclosure
    assert texts.disclosure.endswith("?")


def test_the_french_emergency_text_sends_the_caller_to_emergency_services() -> None:
    text = fixed_texts("fr").emergency
    for part in ("Raccrochez", "911", "urgence", "conseil médical"):
        assert part in text


def test_every_french_passage_replaces_exactly_one_english_one() -> None:
    for english, _ in _IN_FRENCH:
        assert _SYSTEM_PROMPT_TEMPLATE.count(english) == 1, english


def test_the_french_prompt_has_the_same_rules_and_french_examples() -> None:
    french = system_prompt(TODAY, language="fr")
    assert "Today is mardi 20 octobre 2026 (2026-10-20)" in french
    assert fixed_texts("fr").emergency in french
    assert EMERGENCY_TEXT not in french
    assert all(tool in french for tool in TOOL_NAMES)
    say = read_outs("fr")
    booking = "an Acupuncture with Yusuf Adeyemi on Thursday, October 22 at 3:30 PM"
    later = "an Acupuncture with Yusuf Adeyemi on Friday, October 23 at 12:00 PM"
    cancellation = f"cancel the{booking.removeprefix('an')}"
    for sentence in (
        say.book(booking),
        say.done(booking, cancelled=False),
        say.cancel(cancellation),
        say.move(later, cancellation),
    ):
        assert sentence is not None
        assert sentence in french


def test_other_languages_get_the_english_prompt() -> None:
    assert system_prompt(TODAY, language="de") == system_prompt(TODAY, language="en") == PROMPT


def test_the_danger_question_is_one_short_question() -> None:
    assert fixed_texts().danger_question == "Is anyone in danger right now?"
    assert fixed_texts("fr").danger_question.endswith("en danger en ce moment ?")
