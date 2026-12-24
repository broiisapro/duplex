"""The agent only says that a change is done when the clinic confirmed that change."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from agent.test_conversation_booking import (
    BOOK_TUESDAY_AT_TWO,
    confirm_cancellation,
    converse,
    propose_cancellation,
    read_back,
    say,
)
from duplex.agent.claims import UNCONFIRMED_CLAIM_TEXT

BOOKED = "Your appointment with Priya Chandrasekhar is booked for Tuesday at two."


@pytest.mark.parametrize(
    ("claim", "true"),
    [
        (BOOKED, True),
        (BOOKED.replace("two", "four"), False),
        (BOOKED.replace("Tuesday", "Wednesday"), False),
        ("I've cancelled your appointment with Priya Chandrasekhar for Tuesday at two.", False),
        (f"{BOOKED} It's cancelled.", False),
    ],
)
async def test_only_the_confirmed_booking_can_be_named_later(
    make_harness: Callable[..., Any], claim: str, true: bool
) -> None:
    done = await converse(
        make_harness,
        [
            "I'd like an initial assessment next Tuesday at two o'clock.",
            "Yes, please book that.",
            "Sorry, what time was that again?",
        ],
        [*BOOK_TUESDAY_AT_TWO, say(claim)],
    )
    assert done.held("booked") == ["2026-11-03T14:00"]
    assert (UNCONFIRMED_CLAIM_TEXT not in done.said(3)) is true
    assert (claim in done.said(3)) is true


ASK_AND_AGREE = [
    "I'd like an initial assessment next Tuesday at two o'clock.",
    "Yes, please book that.",
]


async def test_a_new_booking_does_not_make_a_cancellation_true(
    make_harness: Callable[..., Any],
) -> None:
    """After a move where only the new booking went through."""
    done = await converse(
        make_harness,
        ASK_AND_AGREE,
        [
            *BOOK_TUESDAY_AT_TWO[:-1],
            say("It's confirmed for Tuesday at two. The original booking is cancelled."),
        ],
    )
    assert done.held("booked") == ["2026-11-03T14:00"]
    assert done.said(2) == f"It's confirmed for Tuesday at two. {UNCONFIRMED_CLAIM_TEXT}"
    assert done.guardrails == ["unconfirmed_claim"]


async def test_a_cancellation_does_not_make_a_new_booking_true(
    make_harness: Callable[..., Any],
) -> None:
    done = await converse(
        make_harness,
        [*ASK_AND_AGREE, "Actually, please cancel that appointment.", "Yes, cancel it."],
        [
            *BOOK_TUESDAY_AT_TWO,
            propose_cancellation,
            read_back("Shall I go ahead?"),
            confirm_cancellation,
            say(
                "Your old appointment is cancelled. Your new appointment is booked for Friday at three."
            ),
        ],
    )
    assert done.held("cancelled") == ["2026-11-03T14:00"]
    assert done.said(4) == f"Your old appointment is cancelled. {UNCONFIRMED_CLAIM_TEXT}"
    assert done.guardrails == ["unconfirmed_claim"]
