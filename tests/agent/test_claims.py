"""The completion-claim classifier: a table of claims and non-claims.

Bias: a sentence that says a booking/cancellation already happened is a claim,
even when the wording is loose; a question, a proposal, a future promise or a
negation never is. The session guard depends on this table.
"""

from __future__ import annotations

import pytest

from duplex.agent.claims import (
    UNCONFIRMED_CLAIM_TEXT,
    claims_only_confirmed_changes,
    claims_only_kinds,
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


# -- claims with a day, a time or a name before the verb ----------------------


@pytest.mark.parametrize(
    "text",
    [
        "Your appointment on Tuesday is booked.",
        "Your appointment on Tuesday at two is cancelled.",
        "Your appointment with Priya Chandrasekhar has been cancelled.",
        "Your booking with Dana Whitfield is confirmed.",
        "Your appointment with Dr. Whitfield is now confirmed.",
        "Your appointment on Tuesday, November 3 at 2:00 PM is booked.",
        "Your appointment on Tuesday at 2 p.m. is booked.",
        "Your Initial Assessment with Dana Whitfield is confirmed.",
        "Your follow-up on Wednesday has been moved to Friday.",
        "The booking for Tuesday at two was rescheduled.",
        "The appointment you made for Tuesday is cancelled.",
        "Great news! Your appointment with Dana Whitfield is booked. Anything else?",
        # "p.m." can also end the claim, with a question after it.
        "Your appointment with Dana Whitfield is booked for Tuesday at 2 p.m. Anything else?",
        "You're booked for Tuesday at 2 P.M. Shall I send a reminder?",
        # The first half of the sentence was already spoken as its own chunk.
        "November 3 at 2:00 PM has been cancelled.",
        "with Priya Chandrasekhar is confirmed.",
    ],
)
def test_details_before_the_verb_do_not_hide_a_claim(text: str) -> None:
    assert is_completion_claim(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Your appointment with Dana Whitfield is not confirmed yet.",
        "Your appointment with Dana Whitfield isn't booked yet.",
        "Is your appointment with Dana Whitfield confirmed?",
        "Your appointment with Dana Whitfield is on Tuesday at two.",
        "Your appointment on Tuesday can be moved or cancelled.",
        "Your appointment with Dana Whitfield is an hour long. Shall I book it?",
        "Tuesday at two is booked, but I have half past four.",
        "Your cancellation options are on the website.",
        "I'd book an Initial Assessment with Dana Whitfield on Tuesday at 2 p.m. Shall I go ahead?",
        "Cancel the Initial Assessment with Dana Whitfield on Tuesday, November 3 at 2:00 PM. "
        "Shall I go ahead?",
    ],
)
def test_details_before_the_verb_do_not_make_a_claim(text: str) -> None:
    assert is_completion_claim(text) is False


BOOKING = frozenset({"booking"})
CANCELLATION = frozenset({"cancellation"})
BOTH = BOOKING | CANCELLATION


@pytest.mark.parametrize(
    ("text", "kinds"),
    [
        ("The original booking is cancelled.", BOOKING),
        ("You're booked for Wednesday, and your Tuesday appointment is cancelled.", BOOKING),
        ("Your appointment has been moved.", BOOKING),
        ("Your appointment has been moved.", CANCELLATION),
        ("Your appointment is booked.", CANCELLATION),
        ("It's cancelled. You're booked for Wednesday at four.", CANCELLATION),
        ("You're all set.", frozenset()),
    ],
)
def test_one_confirmed_change_does_not_cover_the_other_kind(
    text: str, kinds: frozenset[str]
) -> None:
    assert not claims_only_kinds(text, kinds)


@pytest.mark.parametrize(
    ("text", "kinds"),
    [
        ("You're all set for Wednesday at four.", BOOKING),
        ("It's confirmed for Wednesday at four.", BOOKING),
        ("It's cancelled.", CANCELLATION),
        ("Your cancellation is confirmed.", CANCELLATION),
        ("Your booking has been cancelled.", CANCELLATION),
        ("It's done.", CANCELLATION),
        ("Your appointment has been moved.", BOTH),
        ("You're booked for Wednesday, and your Tuesday appointment is cancelled.", BOTH),
        ("You're all set. If you need to cancel it, just call us.", BOOKING),
    ],
)
def test_a_claim_of_the_kind_that_was_confirmed_is_fine(text: str, kinds: frozenset[str]) -> None:
    assert claims_only_kinds(text, kinds)


@pytest.mark.parametrize(
    "text",
    [
        "C'est réservé avec Dana Whitfield mardi à 14 heures.",
        "Votre rendez-vous est confirmé.",
        "Le rendez-vous avec Dana Whitfield mardi à 14 heures est annulé.",
        "Je l'ai réservé.",
        "J'ai annulé votre rendez-vous.",
        "Vous êtes inscrit pour mardi.",
        "C'est fait.",
        "Voilà, c'est tout réservé !",
        "Tout est en ordre.",
        "Votre rendez-vous a bien été déplacé.",
        "Réservé.",
        "Annulé.",
        "J'ai bien noté votre rendez-vous de mardi.",
        "mardi à 14 heures est annulé.",
        "Parfait. C'est confirmé. Autre chose ?",
    ],
)
def test_french_claims_are_detected(text: str) -> None:
    assert is_completion_claim(text)


@pytest.mark.parametrize(
    "text",
    [
        "Ce serait une évaluation initiale mardi à 14 heures. Je le réserve ?",
        "Voulez-vous que ce soit réservé ?",
        "Ce n'est pas encore réservé.",
        "Rien n'est réservé pour l'instant.",
        "Je n'ai pas pu annuler votre rendez-vous.",
        "Je vais réserver une évaluation.",
        "Une fois que c'est confirmé, je vous le dirai.",
        "Désolée, cette heure est déjà réservée.",
        "Le stationnement est réservé aux clients.",
        "Je peux changer votre rendez-vous.",
        "Pour être sûre : ce n'est pas encore fait. Voulez-vous que je le fasse ?",
    ],
)
def test_french_questions_and_negations_are_no_claims(text: str) -> None:
    assert not is_completion_claim(text)


def test_a_french_claim_must_be_true(booked: ToolPolicy) -> None:
    [change] = booked.confirmed
    day = {"tuesday": "mardi", "wednesday": "mercredi", "thursday": "jeudi"}[change.change.weekday]
    who = change.change.practitioner.title()
    true = f"C'est réservé avec {who} {day} à 14 heures."
    assert claims_only_confirmed_changes(true, booked.confirmed)
    for wrong in (
        true.replace("14 heures", "15 heures"),
        true.replace(day, "samedi"),
        true.replace(who, "Yusuf Adeyemi"),
        f"Le rendez-vous avec {who} {day} à 14 heures est annulé.",
        "C'est réservé.",
    ):
        assert not claims_only_confirmed_changes(wrong, booked.confirmed), wrong


@pytest.mark.parametrize(
    "said",
    [
        "Your booking has now been rescheduled.",
        "Your appointment has just been cancelled.",
        "Your appointment with Dana Whitfield has already been moved.",
        "The booking has successfully been confirmed.",
        "Your appointment was successfully booked.",
    ],
)
def test_a_word_in_between_doesnt_hide_a_claim(said: str) -> None:
    assert is_completion_claim(said)


def test_a_word_in_between_doesnt_make_a_claim() -> None:
    assert not is_completion_claim("Your appointment has not been cancelled.")
    assert not is_completion_claim("Your appointment has not yet been booked.")
    assert not is_completion_claim("Has my booking now been moved?")
