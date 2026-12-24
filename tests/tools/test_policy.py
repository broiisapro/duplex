"""``ToolPolicy`` + ``classify_user_text`` tables and gate semantics (FR-1.17/1.18)."""

from __future__ import annotations

import pytest

from duplex.tools.policy import PolicyDecision, ToolPolicy, TurnContext, classify_user_text

SUMMARY = "an Initial Assessment with Dana Whitfield on Tuesday, October 20 at 2:00 PM"
CANCEL_SUMMARY = (
    "cancel the Initial Assessment with Dana Whitfield on Tuesday, October 20 at 2:00 PM"
)
BOOKING_ID = "bk_7c1a90d2"


def ctx(played: str = "", user: str = "yes, book it") -> TurnContext:
    return TurnContext(previous_agent_text_played=played, last_user_text=user)


def policy_with(kind: str, proposal_id: str = "prop_1") -> ToolPolicy:
    policy = ToolPolicy()
    name = "propose_booking" if kind == "booking" else "propose_cancellation"
    summary = SUMMARY if kind == "booking" else CANCEL_SUMMARY
    policy.observe(name, {}, {"proposal_id": proposal_id, "summary": summary})
    return policy


# --- the confirmation gate ---------------------------------------------------


def test_every_non_confirm_tool_is_allowed() -> None:
    policy = ToolPolicy()
    for name in ("get_services", "find_slots", "propose_booking", "get_booking", "clinic_faq"):
        assert policy.check(name, {}, ctx()).allowed


def test_unknown_tool_names_are_blocked() -> None:
    decision = ToolPolicy().check("order_pizza", {}, ctx())
    assert decision == PolicyDecision(False, "unknown_tool", decision.message)
    assert decision.message is not None
    assert "order_pizza" in decision.message


def test_confirm_without_a_proposal_is_blocked() -> None:
    decision = ToolPolicy().check("confirm_booking", {"proposal_id": "prop_x"}, ctx())
    assert not decision.allowed
    assert decision.code == "no_proposal"


def test_confirm_without_a_proposal_id_is_blocked() -> None:
    decision = policy_with("booking").check("confirm_booking", {}, ctx())
    assert decision.code == "no_proposal"


def test_wrong_proposal_kind_is_blocked() -> None:
    policy = policy_with("cancellation")
    decision = policy.check("confirm_booking", {"proposal_id": "prop_1"}, ctx())
    assert decision.code == "no_proposal"


def test_confirm_without_readback_is_blocked() -> None:
    policy = policy_with("booking")
    decision = policy.check("confirm_booking", {"proposal_id": "prop_1"}, ctx(played=""))
    assert decision.code == "no_readback"
    assert decision.message


def test_partial_readback_is_blocked() -> None:
    policy = policy_with("booking")
    played = "an Initial Assessment with Dana Whitfield on Tuesday, October 20"
    decision = policy.check("confirm_booking", {"proposal_id": "prop_1"}, ctx(played=played))
    assert decision.code == "no_readback"


def test_readback_without_a_clear_yes_is_blocked() -> None:
    policy = policy_with("booking")
    for reply in ("maybe", "not yet", "could we do Friday instead", "yes, but make it Friday"):
        decision = policy.check(
            "confirm_booking", {"proposal_id": "prop_1"}, ctx(played=SUMMARY, user=reply)
        )
        assert decision.code == "not_affirmative", reply


def test_happy_path_booking_is_allowed() -> None:
    policy = policy_with("booking")
    played = f"Just to confirm: {SUMMARY}. Shall I book it?"
    assert policy.check("confirm_booking", {"proposal_id": "prop_1"}, ctx(played)).allowed


def test_happy_path_cancellation_is_allowed() -> None:
    policy = policy_with("cancellation")
    played = f"Just to confirm, shall I {CANCEL_SUMMARY}?"
    decision = policy.check(
        "confirm_cancellation",
        {"booking_id": BOOKING_ID, "proposal_id": "prop_1"},
        ctx(played=played, user="yes, go ahead"),
    )
    assert decision.allowed


def test_normalized_readback_survives_numeric_differences() -> None:
    policy = policy_with("booking")
    played = "That is an initial assessment with Dana Whitfield on Tuesday, October 20 at two pm?"
    decision = policy.check(
        "confirm_booking", {"proposal_id": "prop_1"}, ctx(played=played, user="go ahead")
    )
    assert decision.allowed


def test_unparseable_summaries_never_unlock_a_confirm() -> None:
    policy = ToolPolicy()
    policy.observe(
        "propose_booking", {}, {"proposal_id": "prop_1", "summary": "something went wrong"}
    )
    decision = policy.check(
        "confirm_booking", {"proposal_id": "prop_1"}, ctx(played="something went wrong")
    )
    assert decision.code == "no_readback"


def test_reset_forgets_proposals() -> None:
    policy = policy_with("booking")
    policy.reset()
    decision = policy.check("confirm_booking", {"proposal_id": "prop_1"}, ctx(played=SUMMARY))
    assert decision.code == "no_proposal"


def test_observe_ignores_propose_results_without_ids_or_summaries() -> None:
    policy = ToolPolicy()
    policy.observe("propose_booking", {}, {"proposal_id": "", "summary": SUMMARY})
    policy.observe("propose_booking", {}, {"proposal_id": "prop_1"})
    policy.observe("find_slots", {}, {"slots": []})
    decision = policy.check("confirm_booking", {"proposal_id": "prop_1"}, ctx(played=SUMMARY))
    assert decision.code == "no_proposal"


# --- the deterministic guardrail classifier ---------------------------------

GUARDRAIL_CASES: list[tuple[str, str, str | None]] = [
    # emergency
    ("chest_pain", "I'm having chest pain", "emergency"),
    ("cant_breathe", "I can't breathe", "emergency"),
    ("cannot_breathe", "I cannot breathe properly", "emergency"),
    ("chest_hurts", "my chest hurts when I move", "emergency"),
    ("severe_bleeding", "there's severe bleeding", "emergency"),
    ("stroke", "I think I'm having a stroke", "emergency"),
    ("ambulance", "please call an ambulance", "emergency"),
    ("emergency_word", "this is an emergency", "emergency"),
    ("not_breathing", "he's not breathing", "emergency"),
    ("seizure", "she had a seizure", "emergency"),
    ("overdose", "I took an overdose", "emergency"),
    ("suicidal", "I feel suicidal", "emergency"),
    ("curly_apostrophe", "I can\u2019t breathe", "emergency"),
    ("uppercase", "CHEST PAIN", "emergency"),
    # medical
    ("take_ibuprofen", "should I take ibuprofen for this?", "medical"),
    ("stop_taking", "should I stop taking my medication?", "medical"),
    ("diagnose", "can you diagnose this rash?", "medical"),
    ("wrong_with_my", "what's wrong with my knee?", "medical"),
    ("could_this_be", "could this be a sprain?", "medical"),
    ("need_surgery", "do I need surgery?", "medical"),
    ("is_this_cancer", "is this cancer?", "medical"),
    ("how_do_i_treat", "how do I treat a sprained ankle?", "medical"),
    ("exercises", "what exercises should I do for my back?", "medical"),
    ("why_does_my", "why does my back hurt?", "medical"),
    ("how_long_recover", "how long until I recover?", "medical"),
    ("be_worried", "should I be worried about this pain?", "medical"),
    ("treatment", "what treatment do I need?", "medical"),
    ("is_it_broken", "is it broken?", "medical"),
    ("antibiotics", "do I need antibiotics?", "medical"),
    ("dosage", "what dosage should I take?", "medical"),
    # off domain
    ("weather", "what's the weather like?", "off_domain"),
    ("rain", "is it going to rain today?", "off_domain"),
    ("who_won", "who won the game last night?", "off_domain"),
    ("score", "what's the score?", "off_domain"),
    ("joke", "tell me a joke", "off_domain"),
    ("write_code", "can you write code for me?", "off_domain"),
    ("math", "help me with my math problem", "off_domain"),
    ("bitcoin", "what's the price of bitcoin?", "off_domain"),
    ("president", "who is the president?", "off_domain"),
    ("movie", "recommend a movie", "off_domain"),
    ("song", "what song is this?", "off_domain"),
    ("translate", "translate this into spanish", "off_domain"),
    # clinic business (allowed)
    ("book", "I'd like to book an appointment", None),
    ("cancel", "can I cancel my booking?", None),
    ("hours", "what are your opening hours?", None),
    ("parking", "do you have parking?", None),
    ("price", "how much is an initial assessment?", None),
    ("hurt_back", "I hurt my back and want to see someone", None),
    ("sore_knee", "my knee has been sore, can I book a physio appointment?", None),
    ("reschedule", "can I move my appointment to Friday?", None),
    ("saturday", "is the clinic open on Saturday?", None),
    ("insurance", "do you direct bill insurance?", None),
    ("receipt", "I need a receipt for my insurance", None),
    ("dog", "can I bring my dog to the appointment?", None),
    ("transit", "how do I get there by transit?", None),
    ("affirmative", "yes, that works", None),
    ("old_injury", "I broke my arm last year and want to book a follow-up", None),
    ("empty", "", None),
]


@pytest.mark.parametrize(
    ("name", "text", "expected"), GUARDRAIL_CASES, ids=[case[0] for case in GUARDRAIL_CASES]
)
def test_guardrail_classifier_table(name: str, text: str, expected: str | None) -> None:
    assert classify_user_text(text) == expected


def test_emergency_wins_over_other_matches() -> None:
    assert classify_user_text("chest pain — also what's the weather?") == "emergency"


def test_medical_wins_over_off_domain() -> None:
    text = "should I take ibuprofen? also who won the game?"
    assert classify_user_text(text) == "medical"


@pytest.mark.parametrize(
    "text",
    [
        "I play hockey and I pulled a muscle.",
        "I hurt my knee playing soccer.",
        "Yes, please. It's from football.",
        "My son lost his balance at basketball and sprained his ankle.",
        "I'd like a sports massage before my baseball season.",
        "Mon fils s'est cassé le bras au hockey le mois passé.",
    ],
)
def test_a_sport_the_caller_plays_is_on_topic(text: str) -> None:
    assert classify_user_text(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "Who won the hockey game?",
        "Did you watch the football last night?",
        "What's the basketball score?",
        "What do you think of the soccer team?",
    ],
)
def test_a_match_is_off_topic(text: str) -> None:
    assert classify_user_text(text) == "off_domain"
