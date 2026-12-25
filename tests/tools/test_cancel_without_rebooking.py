""" "No, I don't want to rebook. Just cancel it." agrees to a cancellation."""

from __future__ import annotations

import pytest

from duplex.tools.policy import ToolPolicy, TurnContext

SUMMARY = (
    "cancel the Follow-up Treatment with Priya Chandrasekhar on Thursday, November 5 at 2:00 PM"
)


def cancels(said: str, heard: str = f"{SUMMARY}. Shall I go ahead?") -> bool:
    policy = ToolPolicy()
    policy.observe(
        "propose_cancellation", {"booking_id": "bk_1"}, {"proposal_id": "p", "summary": SUMMARY}
    )
    context = TurnContext(previous_agent_text_played=heard, last_user_text=said)
    args = {"booking_id": "bk_1", "proposal_id": "p"}
    return policy.check("confirm_cancellation", args, context).allowed


@pytest.mark.parametrize(
    "said",
    [
        "No, I don't want to rebook. Just cancel it.",
        "No, I don't want another appointment. Please cancel it.",
        "No thanks, I don't need to reschedule, just cancel it please.",
        "I don't want to book another one. Just cancel the appointment.",
    ],
)
def test_a_no_to_something_else_by_name_still_cancels(said: str) -> None:
    assert cancels(said)


@pytest.mark.parametrize(
    "said",
    [
        "No.",
        "No, I don't want to.",
        "No, I don't want to rebook.",
        "No. Just cancel it.",
        "No, I don't want that. Just cancel it.",
        "No, don't cancel it.",
        "No, I don't want to cancel. I want to rebook.",
        "No, I don't want to rebook. Don't cancel it.",
        "No, I don't want to rebook. Just cancel it, or wait.",
        "No, I don't want to rebook. Just cancel it?",
        "No, I don't want to rebook. Just cancel the Friday one.",
        "No, I don't want to rebook. Just keep it.",
        "No, I don't want to rebook. Just cancel it if there's a fee.",
        "I don't want to rebook. Can you cancel it?",
    ],
)
def test_any_other_no_still_refuses(said: str) -> None:
    assert not cancels(said)


def test_it_needs_the_whole_read_back() -> None:
    said = "No, I don't want to rebook. Just cancel it."
    assert not cancels(said, "cancel the Follow-up Treatment with Priya")
    assert not cancels(said, "")


def test_it_never_books() -> None:
    policy = ToolPolicy()
    summary = SUMMARY.replace("cancel the", "a")
    policy.observe("propose_booking", {}, {"proposal_id": "p", "summary": summary})
    context = TurnContext(
        previous_agent_text_played=f"That's {summary}. Shall I book it?",
        last_user_text="No, I don't want to rebook. Just cancel it.",
    )
    assert not policy.check("confirm_booking", {"proposal_id": "p"}, context).allowed
