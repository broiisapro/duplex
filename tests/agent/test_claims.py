"""The completion-claim classifier (K35): a table of claims and non-claims.

Bias: a sentence that says a booking/cancellation already happened is a claim,
even when the wording is loose; a question, a proposal, a future promise or a
negation never is. The session guard depends on this table.
"""

from __future__ import annotations

import pytest

from duplex.agent.claims import (
    UNCONFIRMED_CLAIM_TEXT,
    claims_only_confirmed_changes,
    is_completion_claim,
)
from duplex.tools.policy import ToolPolicy

CLAIMS = [
    "You're all booked.",
    "You are confirmed for Tuesday at two.",
    "Your appointment is confirmed.",
    "Your booking has been confirmed for Tuesday.",
    "The cancellation is complete.",
    "I've cancelled it.",
    "I have confirmed the booking.",
    "Done, see you Tuesday.",
    "You're all set for Tuesday at two.",
    "We're all set.",
    "Okay — your booking is confirmed.",
    "Consider it booked.",
    "That's you booked in.",
    "We have you down for Tuesday at two.",
    "Booking confirmed.",
    "All booked for Tuesday at two.",
    "I've got you booked for Tuesday.",
    "Cancelled.",
    "Your appointment has been scheduled.",
    "The booking is done.",
    "I've reserved the slot for you.",
    "That's confirmed.",
    "It's cancelled.",
    "We've scheduled your appointment.",
    "Your reservation is confirmed.",
    "Good news, you're booked in for Tuesday.",
    "All sorted, see you Tuesday at two.",
    "The appointment's been processed.",
    "You're good to go for Tuesday.",
    "I just booked it.",
    "It's moved to Wednesday at one.",
    "I've moved your appointment.",
    "Your appointment has been rescheduled.",
    "I moved it to Wednesday.",
    "Your booking is now changed.",
]

NON_CLAIMS = [
    "Shall I book it?",
    "I can book that for you.",
    "To confirm, your appointment is Tuesday at two.",
    "Just to confirm — shall I cancel it?",
    "Would you like me to book it?",
    "I'll book it once you say yes.",
    "Do you want me to cancel it?",
    "Your appointment is not confirmed yet.",
    "I haven't booked anything yet.",
    "I've found a slot at two.",
    "There is a slot at two with Dana.",
    "Would that work for you?",
    "I couldn't confirm that.",
    "I can move it to Wednesday.",
    "Shall I move it?",
    "I haven't moved anything yet.",
    "I'll reschedule that for you.",
    "Is your appointment confirmed?",
    "Let me check the schedule.",
    "I can offer Tuesday at ten or two.",
    "Once you confirm, I'll book it.",
    "You're not booked yet.",
    "I'm ready to book it when you are.",
    "How about Tuesday at two?",
    "That's our cancellation policy, not a booking.",
    "I have a Tuesday slot for you. Does two o'clock work?",
    "I'm about to book it for you.",
    "We're going to reserve that for you.",
    "The appointment is at two on Tuesday.",
    "What name should I put on the booking?",
    "Could I get your booking reference?",
    "Please confirm your date of birth.",
    "I'd be happy to book that for you.",
    "Let me read that back: an Initial Assessment with Dana on Tuesday at two.",
    "",
    "   ",
]


@pytest.mark.parametrize("text", CLAIMS)
def test_completion_claims_are_detected(text: str) -> None:
    assert is_completion_claim(text) is True, text


@pytest.mark.parametrize("text", NON_CLAIMS)
def test_proposals_questions_and_negations_are_not_claims(text: str) -> None:
    assert is_completion_claim(text) is False, text


def test_a_chunk_with_a_claim_and_a_trailing_question_is_still_a_claim() -> None:
    assert is_completion_claim("You're all booked. Anything else?") is True


def test_a_chunk_with_only_a_proposal_and_a_readback_is_not_a_claim() -> None:
    text = (
        "Just to read that back: an Initial Assessment with Dana Whitfield on Tuesday, "
        "October 20 at 2:00 PM. Shall I book it?"
    )
    assert is_completion_claim(text) is False


def test_the_clarification_itself_is_not_a_claim() -> None:
    assert is_completion_claim(UNCONFIRMED_CLAIM_TEXT) is False


def test_the_clarification_is_true_of_a_cancellation_too() -> None:
    assert "book" not in UNCONFIRMED_CLAIM_TEXT.lower()


def test_curly_apostrophes_are_normalised() -> None:
    assert is_completion_claim("You\u2019re all booked.") is True
    assert is_completion_claim("I\u2019ve cancelled it.") is True


def test_case_and_whitespace_do_not_matter() -> None:
    assert is_completion_claim("   YOUR APPOINTMENT IS CONFIRMED.   ") is True


# -- claims about a change that was confirmed earlier in the call -------------

PRIYA_TUESDAY = "an Initial Assessment with Priya Chandrasekhar on Tuesday, November 3 at 2:00 PM"
DANA_WEDNESDAY = "an Initial Assessment with Dana Whitfield on Wednesday, November 4 at 1:00 PM"
TRUE_CLAIM = "Your appointment with Priya Chandrasekhar is booked for Tuesday at two."
CANCELLED_CLAIM = "I've cancelled your Tuesday two o'clock appointment with Priya Chandrasekhar."


def book(policy: ToolPolicy, summary: str, number: int = 1) -> None:
    proposal = {"proposal_id": f"prop_{number}", "summary": summary}
    policy.observe("propose_booking", {}, proposal)
    policy.observe(
        "confirm_booking", {"proposal_id": f"prop_{number}"}, {"booking_id": f"bk_{number}"}
    )


def cancel(policy: ToolPolicy, summary: str, number: int = 1) -> None:
    proposal = {"proposal_id": f"prop_c{number}", "summary": f"cancel the {summary[3:]}"}
    policy.observe("propose_cancellation", {"booking_id": f"bk_{number}"}, proposal)
    policy.observe(
        "confirm_cancellation",
        {"booking_id": f"bk_{number}", "proposal_id": f"prop_c{number}"},
        {"booking_id": f"bk_{number}", "status": "cancelled"},
    )


@pytest.fixture
def booked() -> ToolPolicy:
    policy = ToolPolicy()
    book(policy, PRIYA_TUESDAY)
    return policy


@pytest.mark.parametrize(
    "text",
    [
        TRUE_CLAIM,
        "You're booked with Priya Chandrasekhar on Tuesday at 2:00 PM.",
        "Your appointment is booked with Priya Chandrasekhar on Tuesday, November 3rd at two.",
        "Your Initial Assessment with Priya Chandrasekhar is booked for Tuesday at two PM.",
        f"{TRUE_CLAIM} Anything else?",
    ],
)
def test_a_claim_that_names_the_confirmed_booking_is_true(booked: ToolPolicy, text: str) -> None:
    assert is_completion_claim(text)
    assert claims_only_confirmed_changes(text, booked.confirmed)


@pytest.mark.parametrize(
    "text",
    [
        "Your appointment with Priya Chandrasekhar is booked for Wednesday at two.",
        "Your appointment with Priya Chandrasekhar is booked for Tuesday at four thirty.",
        "Your appointment with Priya Chandrasekhar is booked for Tuesday at two AM.",
        "Your appointment with Dana Whitfield is booked for Tuesday at two.",
        "Your appointment with Priya Sharma is booked for Tuesday at two.",
        "Your appointment with Priya Chandrasekhar is booked for Tuesday, November 10 at two.",
        "Your appointment with Priya Chandrasekhar is booked for Tuesday the tenth at two.",
        "Your appointment with Priya Chandrasekhar is booked for Tuesday at two next week.",
        "Your acupuncture with Priya Chandrasekhar is booked for Tuesday at two.",
        CANCELLED_CLAIM,
        "I've moved your appointment with Priya Chandrasekhar to Tuesday at two.",
        "It's done, your booking with Priya Chandrasekhar on Tuesday at two.",
        # Something is missing, also when a longer sentence was cut into chunks.
        "You're all booked.",
        "Your appointment is booked for Tuesday at two.",
        "Your appointment with Priya Chandrasekhar is booked for Tuesday,",
        "Your appointment with Priya Chandrasekhar is booked for two o'clock.",
        # One true claim doesn't cover a second one.
        f"{TRUE_CLAIM} It's cancelled.",
        f"{TRUE_CLAIM} Your appointment with Dana Whitfield is booked for Wednesday at one.",
        "Your appointments with Priya Chandrasekhar are on Tuesday at two, and I've booked "
        "Wednesday at one with Dana Whitfield.",
    ],
)
def test_any_other_claim_stays_blocked(booked: ToolPolicy, text: str) -> None:
    assert is_completion_claim(text)
    assert not claims_only_confirmed_changes(text, booked.confirmed)


def test_nothing_is_true_before_a_confirm() -> None:
    policy = ToolPolicy()
    assert not claims_only_confirmed_changes(TRUE_CLAIM, policy.confirmed)
    policy.observe("propose_booking", {}, {"proposal_id": "prop_1", "summary": PRIYA_TUESDAY})
    assert not claims_only_confirmed_changes(TRUE_CLAIM, policy.confirmed)


@pytest.mark.parametrize(
    ("args", "result"),
    [
        ({"proposal_id": "prop_1"}, {"error": {"code": "expired", "message": "expired"}}),
        ({"proposal_id": "prop_1"}, {}),
        ({"proposal_id": "prop_9"}, {"booking_id": "bk_9"}),
        ({}, {"booking_id": "bk_1"}),
    ],
)
def test_a_failed_confirm_makes_nothing_true(
    args: dict[str, object], result: dict[str, object]
) -> None:
    policy = ToolPolicy()
    policy.observe("propose_booking", {}, {"proposal_id": "prop_1", "summary": PRIYA_TUESDAY})
    policy.observe("confirm_booking", args, result)
    assert not claims_only_confirmed_changes(TRUE_CLAIM, policy.confirmed)


def test_a_cancelled_booking_is_no_longer_booked(booked: ToolPolicy) -> None:
    cancel(booked, PRIYA_TUESDAY)
    assert not claims_only_confirmed_changes(TRUE_CLAIM, booked.confirmed)
    assert claims_only_confirmed_changes(CANCELLED_CLAIM, booked.confirmed)


def test_after_a_move_only_the_new_time_is_booked(booked: ToolPolicy) -> None:
    book(booked, DANA_WEDNESDAY, 2)
    cancel(booked, PRIYA_TUESDAY)
    new = "Your appointment with Dana Whitfield is booked for Wednesday at one."
    assert claims_only_confirmed_changes(new, booked.confirmed)
    assert not claims_only_confirmed_changes(TRUE_CLAIM, booked.confirmed)


def test_booking_a_cancelled_time_again_makes_it_booked(booked: ToolPolicy) -> None:
    cancel(booked, PRIYA_TUESDAY)
    book(booked, PRIYA_TUESDAY, 2)
    assert claims_only_confirmed_changes(TRUE_CLAIM, booked.confirmed)
    assert not claims_only_confirmed_changes(CANCELLED_CLAIM, booked.confirmed)


def test_a_new_session_forgets_confirmed_changes(booked: ToolPolicy) -> None:
    booked.reset()
    assert not claims_only_confirmed_changes(TRUE_CLAIM, booked.confirmed)
