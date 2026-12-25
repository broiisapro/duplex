"""Two free times offered with all their details, and a yes that names one of them."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import date
from typing import Any

import httpx
import pytest

from clinic.app import create_app
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy, TurnContext

THURSDAY = {"service": "initial_assessment", "day": "thursday", "after": "afternoon"}
OFFER = (
    "I have an Initial Assessment with Dana Whitfield on Thursday, November 5 at 1:00 PM or "
    "2:00 PM. Which one shall I book?"
)


@pytest.fixture
async def clinic() -> AsyncIterator[ClinicClient]:
    """Today is Monday, November 2."""
    transport = httpx.ASGITransport(app=create_app(seed=1234, today=date(2026, 11, 2)))
    async with httpx.AsyncClient(transport=transport, base_url="http://c.test") as http:
        yield ClinicClient("http://c.test", client=http)


async def offered(clinic: ClinicClient, **search: str) -> tuple[ToolPolicy, dict[str, Any]]:
    policy, args = ToolPolicy(), {**THURSDAY, **search}
    found = await clinic.call("find_slots", args)
    policy.observe("find_slots", args, found)
    return policy, found


def allows(policy: ToolPolicy, proposal_id: str, heard: str, said: str) -> bool:
    context = TurnContext(previous_agent_text_played=heard, last_user_text=said)
    allowed = policy.check("confirm_booking", {"proposal_id": proposal_id}, context).allowed
    # The hint to the model never says more than the check allows.
    assert not allowed or proposal_id in (policy.agreed(context) or "")
    return allowed


async def test_both_times_come_with_everything_there_is_to_know(clinic: ClinicClient) -> None:
    _, found = await offered(clinic)
    assert found["read_out"] == OFFER
    first, second = found["options"]
    assert first["summary"].endswith("at 1:00 PM")
    assert second["summary"].endswith("at 2:00 PM")
    assert first["proposal_id"] in found["next_step"]
    assert second["proposal_id"] in found["next_step"]
    assert "proposal_id" not in found  # neither is the one to confirm


async def test_two_practitioners_are_both_named(clinic: ClinicClient) -> None:
    search = {"service": "therapeutic_massage", "day": "wednesday", "after": "morning"}
    policy, found = await offered(clinic, **search)
    assert found["read_out"] == (
        "I have a Therapeutic Massage with Yusuf Adeyemi on Wednesday, November 4 at 8:45 AM, "
        "or with Marcus Bellamy at 9:00 AM. Which one shall I book?"
    )
    eight, nine = (option["proposal_id"] for option in found["options"])
    said = "Nine o'clock is fine. Yes, book it."
    assert allows(policy, nine, found["read_out"], said)
    assert not allows(policy, eight, found["read_out"], said)
    assert not allows(policy, nine, found["read_out"], "Nine o'clock with Yusuf, yes.")


@pytest.mark.parametrize(
    "said",
    [
        "Two o'clock, yes.",
        "Yes, two o'clock please.",
        "Yes, book the one at 2 PM.",
        "Thursday at two works. Yes, please.",
        "Yes, at two, please.",
    ],
)
async def test_a_yes_that_names_one_time_books_that_one(clinic: ClinicClient, said: str) -> None:
    policy, found = await offered(clinic)
    one, two = (option["proposal_id"] for option in found["options"])
    assert allows(policy, two, OFFER, said)
    assert not allows(policy, one, OFFER, said)


@pytest.mark.parametrize(
    "said",
    [
        "Yes.",
        "Yes, please book it.",
        "Yes, that works.",
        "Thursday is fine. Yes.",
        "Two o'clock.",
        "Is two o'clock really free?",
        "Two o'clock, yes?",
        "Yes, three o'clock.",
        "Yes, one or two o'clock.",
        "Yes, after two o'clock.",
        "Yes, before two o'clock.",
        "Around two o'clock, yes.",
        "Yes, anything but two o'clock.",
        "Yes, two thirty.",
        "Yes, the second one.",
        "Yes, that one.",
        "Yes, one moment.",
        "Yes, look at one of them.",
        "Yes, at two different places.",
        "Yes, at two thirty.",
        "Thursday at two works.",
        "Okay, you have two o'clock.",
        "Yes, I have two o'clock.",
        "Yes, I have two questions.",
        "Two o'clock, yes. No, one o'clock.",
        "Yes, two o'clock with Priya.",
        "Not two o'clock.",
        "No, two o'clock.",
        "Two o'clock, yes, but on Friday.",
        "Two o'clock, yes, but let me check first.",
        "Yes, two o'clock, and my chest hurts.",
        "",
    ],
)
async def test_anything_less_books_nothing(clinic: ClinicClient, said: str) -> None:
    policy, found = await offered(clinic)
    for option in found["options"]:
        assert not allows(policy, option["proposal_id"], OFFER, said)


@pytest.mark.parametrize(
    "heard",
    [
        "",
        "I have an Initial Assessment with Dana Whitfield on",
        "I have an Initial Assessment with Dana Whitfield on Thursday, November 5 at 1:00 PM",
        "I have an Initial Assessment with Dana Whitfield on Thursday, November 5 at 1:00 PM or",
        "I have an Initial Assessment on Thursday with Dana Whitfield at one or two PM. Which one?",
        "I have 1:00 PM or 2:00 PM. Which one shall I book?",
    ],
)
@pytest.mark.parametrize("said", ["Yes.", "Two o'clock, yes.", "One o'clock, yes."])
async def test_half_an_offer_books_nothing(clinic: ClinicClient, heard: str, said: str) -> None:
    policy, found = await offered(clinic)
    for option in found["options"]:
        assert not allows(policy, option["proposal_id"], heard, said)


async def test_an_earlier_proposal_isnt_confirmed_by_a_yes_to_two_times(
    clinic: ClinicClient,
) -> None:
    policy, _ = await offered(clinic)
    search = {"service": "initial_assessment", "day": "thursday", "time": "one"}
    alone = await clinic.call("find_slots", search)
    policy.observe("find_slots", search, alone)
    assert not allows(policy, alone["proposal_id"], OFFER, "Yes.")
    # Read back alone it's confirmed as ever.
    assert allows(policy, alone["proposal_id"], alone["read_out"], "Yes.")


async def test_a_view_in_the_other_language_knows_the_offer(clinic: ClinicClient) -> None:
    policy, found = await offered(clinic)
    for option in found["options"]:
        assert not allows(policy.speaking("fr"), option["proposal_id"], OFFER, "Oui.")


async def test_one_free_time_is_proposed_alone(clinic: ClinicClient) -> None:
    search = {"service": "sports_massage", "day": "friday", "after": "afternoon"}
    _, found = await offered(clinic, **search)
    assert found["read_out"].endswith("at 1:45 PM. Shall I book it?")
    assert found["proposal_id"]


async def test_a_confirmed_time_is_really_booked(clinic: ClinicClient) -> None:
    _, found = await offered(clinic)
    booked = await clinic.call(
        "confirm_booking", {"proposal_id": found["options"][1]["proposal_id"]}
    )
    assert booked["read_out"].startswith(
        "You're booked with Dana Whitfield on Thursday at 2:00 PM."
    )


async def test_times_far_apart_are_not_offered_together(clinic: ClinicClient) -> None:
    """1:00 and 3:30 PM: a plain yes to the first is worth more than the choice."""
    search = {"service": "initial_assessment", "day": "friday", "after": "afternoon"}
    policy, found = await offered(clinic, **search)
    assert found["read_out"].endswith("at 1:00 PM. Shall I book it?")
    assert allows(policy, found["proposal_id"], found["read_out"], "Yes, please.")


async def test_one_of_the_two_read_back_alone_needs_only_a_yes(clinic: ClinicClient) -> None:
    """The model may read one of them back in its own words, much like the offer."""
    policy, found = await offered(clinic)
    one, two = found["options"]
    for option, other in ((one, two), (two, one)):
        alone = f"I have {option['summary']}. Shall I book it?"
        assert allows(policy, option["proposal_id"], alone, "Yes, Thursday. Please book it.")
        assert not allows(policy, other["proposal_id"], alone, "Yes, Thursday. Please book it.")
    # This may be the offer of both, cut off before the second time.
    assert not allows(policy, one["proposal_id"], f"I have {one['summary']}", "Yes.")
