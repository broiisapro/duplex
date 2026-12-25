"""What a caller hears who says "cancel" where the model has lost the thread."""

from __future__ import annotations

import json
from typing import Any

import pytest

from duplex.agent.claims import is_completion_claim
from duplex.core.types import Message, ToolCall
from duplex.llm.lookup import clinic_answer
from duplex.tools.policy import ToolPolicy, TurnContext

SUMMARY = (
    "cancel the Follow-up Treatment with Priya Chandrasekhar on Thursday, November 5 at 2:00 PM"
)
PROPOSED = {"proposal_id": "prop_1", "summary": SUMMARY}
OFFERED = {"proposal_id": "prop_2", "summary": "a Follow-up Treatment", "read_out": "That's ..."}
TWO = {"options": [OFFERED, OFFERED], "read_out": "I have ..."}
BOOKED = {"booking_id": "bk_1", "read_out": "You're booked."}


def user(said: str) -> Message:
    return Message(role="user", content=said)


def agent(said: str) -> Message:
    return Message(role="assistant", content=said)


def used(name: str, result: dict[str, Any]) -> tuple[Message, Message]:
    call = ToolCall(id=f"call_{name}", name=name, args_json='{"booking_id": "bk_1"}')
    return (
        Message(role="assistant", content="", tool_calls=(call,)),
        Message(role="tool", content=json.dumps(result), tool_call_id=call.id),
    )


def answer(*messages: Message) -> str | None:
    return clinic_answer([Message(role="system", content="You are the clinic."), *messages])


@pytest.mark.parametrize(
    "said",
    [
        "Please cancel the Thursday appointment.",
        "Cancel it.",
        "I have to cancel it.",
    ],
)
def test_a_repeated_wish_to_cancel_gets_the_read_back_again(said: str) -> None:
    """The model answered "yes", and the caller's next words had no read-back to agree to."""
    again = answer(
        user("Cancel it."), *used("propose_cancellation", PROPOSED), agent(SUMMARY), user(said)
    )
    assert again == f"I'd {SUMMARY}. Shall I go ahead?"
    policy = ToolPolicy()
    policy.observe("propose_cancellation", {}, PROPOSED)
    args = {"booking_id": "bk_1", "proposal_id": "prop_1"}
    assert policy.check("confirm_cancellation", args, TurnContext(again, "Yes.")).allowed


def test_the_french_read_back_is_said_again_as_it_was() -> None:
    proposed = {**PROPOSED, "read_out": "Je vais annuler ... jeudi ... Est-ce que je confirme ?"}
    asked = [*used("propose_cancellation", proposed), agent("...")]
    assert answer(*asked, user("Annulez-le, s'il vous plaît.")) == proposed["read_out"]
    assert answer(*asked, user("Annulez le rendez-vous de jeudi.")) == proposed["read_out"]
    assert answer(*asked, user("Annulez le rendez-vous de mardi.")) is None


@pytest.mark.parametrize(
    "said",
    [
        "Yes, cancel it.",
        "Cancel it, please. Yes.",
        "Okay, cancel it.",
        "No, I don't want to rebook. Just cancel it.",
        "Don't cancel it.",
        "Move it instead.",
        "Cancel the Friday appointment.",
        "Cancel my other appointment.",
        "Oui, annulez-le.",
        "Yes.",
        "What does it cost to cancel?",
    ],
)
def test_every_other_answer_goes_to_the_model(said: str) -> None:
    assert answer(*used("propose_cancellation", PROPOSED), agent(SUMMARY), user(said)) is None


def test_a_cancellation_that_is_done_or_failed_is_not_read_again() -> None:
    proposed = used("propose_cancellation", PROPOSED)
    done = used("confirm_cancellation", {"booking_id": "bk_1", "status": "cancelled"})
    assert answer(*proposed, *done, agent("..."), user("Cancel it.")) is None
    failed = used("propose_cancellation", {"error": "unknown_booking", "message": "..."})
    assert answer(*failed, agent("..."), user("Cancel it.")) is None


@pytest.mark.parametrize("offer", [OFFERED, TWO])
@pytest.mark.parametrize(
    ("said", "said_back"),
    [
        (
            "Hmm, actually I'm not sure I can make it. Can you cancel that?",
            "Nothing is booked yet, so there's nothing to cancel. "
            "Is there anything else I can help with?",
        ),
        (
            "Finalement, annulez ça.",
            "Rien n'est encore réservé, il n'y a donc rien à annuler. "
            "Puis-je vous aider avec autre chose ?",
        ),
    ],
)
def test_there_is_nothing_to_cancel_before_a_booking(
    offer: dict[str, Any], said: str, said_back: str
) -> None:
    """The model made up a reference, and then asked the caller for theirs."""
    assert answer(*used("find_slots", offer), agent("..."), user(said)) == said_back
    assert not is_completion_claim(said_back)


@pytest.mark.parametrize(
    "before",
    [
        [],
        [*used("find_slots", {"slots": [], "read_out": "There's nothing free then."})],
        [*used("find_slots", OFFERED), *used("confirm_booking", BOOKED)],
        [*used("get_booking", BOOKED), *used("find_slots", OFFERED)],
    ],
)
def test_a_booking_there_may_be_is_left_to_the_model(before: list[Message]) -> None:
    assert answer(*before, agent("..."), user("Can you cancel that?")) is None


@pytest.mark.parametrize(
    "said",
    ["I need to cancel my appointment.", "Don't cancel that.", "Cancel my other appointment too."],
)
def test_another_appointment_is_left_to_the_model(said: str) -> None:
    assert answer(*used("find_slots", OFFERED), agent("..."), user(said)) is None


@pytest.mark.parametrize(
    "said",
    [
        "I have a booking on Friday. Can you cancel that?",
        "There's an appointment I already made. Cancel it.",
        "My reference is B K seed. Cancel it.",
        "J'ai déjà un rendez-vous vendredi. Annulez-le.",
    ],
)
def test_an_appointment_from_before_the_call_is_left_to_the_model(said: str) -> None:
    offered = [*used("find_slots", OFFERED), agent("...")]
    assert answer(*offered, user(said)) is None
    first, then = said.split(". ")
    assert answer(user(f"{first}."), *offered, user(then)) is None


def test_asking_for_an_appointment_is_not_having_one() -> None:
    asked = user("Bonjour, je voudrais un rendez-vous mardi.")
    said = answer(asked, *used("find_slots", OFFERED), agent("..."), user("Annulez ça."))
    assert said is not None
    assert said.startswith("Rien n'est encore réservé")
