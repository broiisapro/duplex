"""A booking confirmed in an earlier turn can be named again, and only that one."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from agent.test_conversation_booking import BOOK_TUESDAY_AT_TWO, converse, say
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
