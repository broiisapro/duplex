"""Nothing is booked, cancelled or moved without a clear yes.

A yes-word is not a yes: "My right knee hurts more." and "How long until I get a time
confirmed? I'm waiting." once booked an appointment. The lists hold answers to a full
read-back, one per line.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from duplex.tools.policy import ToolPolicy, TurnContext

DATA = Path(__file__).parent / "data"
NEW = "an Initial Assessment with Priya Chandrasekhar on Tuesday, November 3 at 2:00 PM"
OLD = "cancel the Initial Assessment with Dana Whitfield on Thursday, November 5 at 1:00 PM"
BOOK = f"That's {NEW}. Shall I book it?"
BOOK_FR = (
    "Ce serait une évaluation initiale avec Priya Chandrasekhar le mardi 3 novembre à 14 heures. "
    "Je le réserve ?"
)
CANCEL = f"I'd {OLD}. Shall I go ahead?"
CANCEL_FR = (
    "Je vais annuler l'évaluation initiale avec Dana Whitfield le jeudi 5 novembre à 13 heures. "
    "Est-ce que je confirme ?"
)
MOVE = f"I'd book {NEW}, and {OLD}. Shall I go ahead?"


def lines(name: str) -> list[str]:
    return (DATA / f"{name}.txt").read_text("utf-8").splitlines()


def allowed(tool: str, heard: str, said: str, language: str = "en") -> bool:
    policy = ToolPolicy(language)
    policy.observe("find_slots", {}, {"proposal_id": "new", "summary": NEW})
    policy.observe("propose_cancellation", {}, {"proposal_id": "old", "summary": OLD})
    context = TurnContext(previous_agent_text_played=heard, last_user_text=said)
    args = {"proposal_id": "new" if tool == "confirm_booking" else "old", "booking_id": "bk_1"}
    allowed = policy.check(tool, args, context).allowed
    # The model is never told that the caller agreed when the check says otherwise.
    assert allowed or tool not in (policy.agreed(context) or "")
    return allowed


@pytest.mark.parametrize("said", lines("no_yes"))
def test_a_yes_word_alone_books_nothing(said: str) -> None:
    assert not allowed("confirm_booking", BOOK, said)


@pytest.mark.parametrize("said", lines("no_yes_fr"))
def test_a_french_yes_word_alone_books_nothing(said: str) -> None:
    assert not allowed("confirm_booking", BOOK_FR, said, "fr")


@pytest.mark.parametrize("said", [*lines("no_yes"), *lines("no_yes_to_a_cancellation")])
def test_a_yes_word_alone_cancels_nothing(said: str) -> None:
    assert not allowed("confirm_cancellation", CANCEL, said)


@pytest.mark.parametrize("said", lines("no_yes_to_a_cancellation_fr"))
def test_a_french_yes_word_alone_cancels_nothing(said: str) -> None:
    """ "Jeudi, c'est parfait." keeps the appointment."""
    assert not allowed("confirm_cancellation", CANCEL_FR, said, "fr")


@pytest.mark.parametrize("said", [*lines("no_yes"), *lines("no_yes_to_a_move")])
@pytest.mark.parametrize("tool", ["confirm_booking", "confirm_cancellation"])
def test_a_yes_word_alone_moves_nothing(tool: str, said: str) -> None:
    assert not allowed(tool, MOVE, said)


@pytest.mark.parametrize("said", lines("clear_yes"))
def test_a_clear_yes_books(said: str) -> None:
    assert allowed("confirm_booking", BOOK, said)


@pytest.mark.parametrize("said", lines("clear_yes_fr"))
def test_a_clear_french_yes_books(said: str) -> None:
    assert allowed("confirm_booking", BOOK_FR, said, "fr")


@pytest.mark.parametrize("said", ["Yes.", "Yes, please.", "Yes, go ahead.", "Sure, that's fine."])
@pytest.mark.parametrize("tool", ["confirm_booking", "confirm_cancellation"])
def test_a_clear_yes_moves(tool: str, said: str) -> None:
    assert allowed(tool, MOVE, said)


@pytest.mark.parametrize(
    "said",
    [
        "Yes.",
        "Yes, cancel it.",
        "Cancel it, please. Yes.",
        "Yes, cancel.",
        "Yes, please cancel.",
        "Yes, I'd like to cancel it.",
        "Yes, I want to cancel the appointment, please.",
        "Yes, Thursday at one.",
    ],
)
def test_a_clear_yes_cancels(said: str) -> None:
    assert allowed("confirm_cancellation", CANCEL, said)


@pytest.mark.parametrize(
    "said",
    [
        "Oui.",
        "Oui, annulez-le.",
        "Oui, annulez mon rendez-vous de jeudi.",
        "Oui, annulez le rendez-vous.",
        "Oui, annulez.",
        "Oui, jeudi à treize heures.",
        "D'accord, merci.",
    ],
)
def test_a_clear_french_yes_cancels(said: str) -> None:
    assert allowed("confirm_cancellation", CANCEL_FR, said, "fr")
