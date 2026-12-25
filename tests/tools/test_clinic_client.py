"""``ClinicClient`` against a live in-process clinic (httpx ASGI transport)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from datetime import date
from typing import Any

import httpx
import pytest

from clinic.app import create_app
from duplex.agent.claims import is_completion_claim
from duplex.core.types import ToolError
from duplex.tools.clinic_client import ClinicClient, _mask_phone, _two_of
from duplex.tools.read_outs import read_outs
from duplex.tts.chunker import SentenceChunker

SAY = read_outs("en")
TODAY = date(2026, 10, 18)  # a Sunday; Tuesday is the 20th
BASE = "http://clinic.test"


@pytest.fixture
async def http_client() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(seed=1234, today=TODAY, admin=True)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=BASE) as client:
        yield client


@pytest.fixture
async def clinic(http_client: httpx.AsyncClient) -> AsyncIterator[ClinicClient]:
    client = ClinicClient(BASE, client=http_client)
    yield client
    await client.aclose()


def test_mask_phone_masks_every_phone_like_sequence() -> None:
    assert _mask_phone("call +1 555 010 0134 now") == "call ***-***-0134 now"
    assert _mask_phone("(416) 555-0199") == "***-***-0199"
    assert _mask_phone("no phone here") == "no phone here"


async def test_get_services_returns_services_and_practitioners(
    clinic: ClinicClient,
) -> None:
    result = await clinic.call("get_services", {})
    service_ids = {service["id"] for service in result["services"]}
    assert {"initial_assessment", "follow_up", "sports_massage"} <= service_ids
    assert any(p["name"] == "Dana Whitfield" for p in result["practitioners"])


async def test_find_slots_resolves_a_weekday_against_the_clinic_today(
    clinic: ClinicClient,
) -> None:
    result = await clinic.call("find_slots", {"service": "initial_assessment", "day": "tuesday"})
    slots = result["slots"]
    assert slots
    assert all(slot["start"].startswith("2026-10-20") for slot in slots)


async def test_find_slots_accepts_an_iso_date_and_filters_by_time(
    clinic: ClinicClient,
) -> None:
    result = await clinic.call(
        "find_slots",
        {"service": "initial_assessment", "day": "2026-10-21", "after": "13:00"},
    )
    slots = result["slots"]
    assert slots
    assert all(slot["start"].startswith("2026-10-21T1") for slot in slots)
    assert all(int(slot["start"][11:13]) >= 13 for slot in slots)


async def test_find_slots_caps_the_number_of_options(clinic: ClinicClient) -> None:
    result = await clinic.call("find_slots", {"service": "follow_up", "day": "monday"})
    assert 0 < len(result["slots"]) <= 10


async def test_find_slots_rejects_an_unparseable_day(clinic: ClinicClient) -> None:
    with pytest.raises(ToolError) as excinfo:
        await clinic.call("find_slots", {"service": "follow_up", "day": "someday"})
    assert excinfo.value.code == "invalid_arguments"


async def test_find_slots_rejects_a_bad_time(clinic: ClinicClient) -> None:
    with pytest.raises(ToolError) as excinfo:
        await clinic.call(
            "find_slots", {"service": "follow_up", "day": "tuesday", "after": "25:99"}
        )
    assert excinfo.value.code == "invalid_arguments"


async def hours(clinic: ClinicClient, **args: str) -> list[str]:
    """Start times on Wednesday, which has 08:30, 10:30, 13:00 and 14:00 free."""
    found = await clinic.call(
        "find_slots", {"service": "initial_assessment", "day": "2026-11-04", **args}
    )
    return [slot["start"][11:16] for slot in found["slots"]]


@pytest.fixture
async def november() -> AsyncIterator[ClinicClient]:
    app = create_app(seed=1234, today=date(2026, 11, 2))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=BASE) as client:
        yield ClinicClient(BASE, client=client)


@pytest.mark.parametrize("time", ["13:00", "1:00 PM", "1 pm", "01:00"])
async def test_a_free_time_comes_back_alone(november: ClinicClient, time: str) -> None:
    assert await hours(november, time=time) == ["13:00"]


async def test_a_free_time_is_marked_as_free(november: ClinicClient) -> None:
    found = await november.call(
        "find_slots", {"service": "initial_assessment", "day": "wednesday", "time": "13:00"}
    )
    assert found["requested_time_free"] is True


@pytest.mark.parametrize(
    ("time", "nearby"),
    [("12:00", ["10:30", "13:00"]), ("08:00", ["08:30", "10:30"]), ("17:00", ["13:00", "14:00"])],
)
async def test_a_taken_time_comes_back_with_the_two_nearest(
    november: ClinicClient, time: str, nearby: list[str]
) -> None:
    found = await november.call(
        "find_slots", {"service": "initial_assessment", "day": "wednesday", "time": time}
    )
    assert found["requested_time_free"] is False
    assert [slot["start"][11:16] for slot in found["slots"]] == nearby


async def test_a_named_time_respects_the_practitioner(november: ClinicClient) -> None:
    assert await hours(november, time="13:00", practitioner="priya_chandrasekhar") == [
        "10:30",
        "14:00",
    ]


async def test_early_hours_mean_the_afternoon(november: ClinicClient) -> None:
    """The clinic opens at eight, so "after one" is never one in the morning."""
    assert await hours(november, after="01:00") == ["13:00", "14:00"]
    assert await hours(november, after="09:00") == ["10:30", "13:00"]


@pytest.mark.parametrize("args", [{"time": "13:00"}, {"after": "12:00"}])
async def test_a_clear_choice_comes_back_proposed(
    november: ClinicClient, args: dict[str, str]
) -> None:
    """A read-back without a proposal can't be confirmed, so the search makes it."""
    found = await november.call(
        "find_slots", {"service": "initial_assessment", "day": "wednesday", **args}
    )
    assert (
        found["summary"]
        == "an Initial Assessment with Dana Whitfield on Wednesday, November 4 at 1:00 PM"
    )
    assert found["read_out"] == f"That's {found['summary']}. Shall I book it?"
    confirmed = await november.call("confirm_booking", {"proposal_id": found["proposal_id"]})
    booking = await november.call("get_booking", {"booking_id": confirmed["booking_id"]})
    assert booking["slot"]["start"].startswith("2026-11-04T13:00")


async def test_searching_books_and_holds_nothing(november: ClinicClient) -> None:
    query = {"service": "initial_assessment", "day": "wednesday", "time": "13:00"}
    first, second = [await november.call("find_slots", query) for _ in range(2)]
    assert first["requested_time_free"] is second["requested_time_free"] is True
    assert first["proposal_id"] != second["proposal_id"]


@pytest.mark.parametrize("args", [{}, {"time": "12:00"}])
async def test_an_open_choice_offers_two_times(
    november: ClinicClient, args: dict[str, str]
) -> None:
    found = await november.call(
        "find_slots", {"service": "initial_assessment", "day": "wednesday", **args}
    )
    sorry = "That time isn't free. " if args else ""
    two = {"read_out": f"{sorry}I have 10:30 AM or 1:00 PM. Which suits you?"}
    earliest = {"read_out": "I have 8:30 AM or 1:00 PM. Which suits you?"}
    assert found["read_out"] == (two if args else earliest)["read_out"]
    assert "find_slots" in found["next_step"]
    assert "proposal_id" not in found


async def test_no_free_time_says_to_offer_another_day(november: ClinicClient) -> None:
    found = await november.call("find_slots", {"service": "initial_assessment", "day": "sunday"})
    assert found["slots"] == []
    assert "another day" in found["read_out"]


async def test_propose_then_confirm_creates_a_booking(clinic: ClinicClient) -> None:
    slots = (await clinic.call("find_slots", {"service": "follow_up", "day": "tuesday"}))["slots"]
    proposal = await clinic.call(
        "propose_booking",
        {
            "service": "follow_up",
            "slot_id": slots[0]["id"],
            "caller_name": "Alex Morgan",
            "phone": "+1 555 010 0134",
        },
    )
    assert set(proposal) == {"proposal_id", "summary", "expires_at"}
    assert "Tuesday" in proposal["summary"]
    confirmed = await clinic.call("confirm_booking", {"proposal_id": proposal["proposal_id"]})
    booking = await clinic.call("get_booking", {"booking_id": confirmed["booking_id"]})
    assert booking["status"] == "booked"
    assert booking["service"]["id"] == "follow_up"


async def test_cancellation_flow(clinic: ClinicClient) -> None:
    slots = (await clinic.call("find_slots", {"service": "follow_up", "day": "wednesday"}))["slots"]
    proposal = await clinic.call(
        "propose_booking", {"service": "follow_up", "slot_id": slots[0]["id"]}
    )
    confirmed = await clinic.call("confirm_booking", {"proposal_id": proposal["proposal_id"]})
    booking_id = confirmed["booking_id"]

    cancel_proposal = await clinic.call("propose_cancellation", {"booking_id": booking_id})
    assert cancel_proposal["summary"].startswith("cancel the")
    await clinic.call(
        "confirm_cancellation",
        {"booking_id": booking_id, "proposal_id": cancel_proposal["proposal_id"]},
    )
    booking = await clinic.call("get_booking", {"booking_id": booking_id})
    assert booking["status"] == "cancelled"


async def test_clinic_faq_returns_the_best_answer(clinic: ClinicClient) -> None:
    result = await clinic.call("clinic_faq", {"q": "is there parking at the clinic?"})
    assert result["read_out"] == (
        "Yes, parking is free in the lot behind the building, with two accessible spots "
        "beside the front door."
    )
    assert "no fact of your own" in result["next_step"]


async def test_clinic_faq_answers_two_questions_at_once(clinic: ClinicClient) -> None:
    asked = "Can you tell me about parking and opening hours?"
    said = (await clinic.call("clinic_faq", {"q": asked}))["read_out"]
    assert said.index("parking is free") < said.index("8 AM to 6 PM")


async def test_clinic_faq_searches_when_the_question_is_an_unusual_one(
    clinic: ClinicClient,
) -> None:
    result = await clinic.call("clinic_faq", {"q": "vertigo"})
    assert result["answer"]
    assert 0 < len(result["matches"]) <= 3


@pytest.mark.parametrize(
    "asked",
    [
        "Do you have a swimming pool?",
        "Do you offer discounts for students?",
        "Is there a waiting room?",
        "Is Dana there on Fridays?",
        "Can I bring my dog?",
    ],
)
async def test_clinic_faq_says_so_when_the_clinic_has_no_answer(
    clinic: ClinicClient, asked: str
) -> None:
    result = await clinic.call("clinic_faq", {"q": asked})
    assert result["answer"] is None
    assert result["matches"] == []
    assert result["read_out"] == "I'm sorry, I don't have any information about that."


async def test_clinic_domain_errors_keep_the_clinic_code(clinic: ClinicClient) -> None:
    with pytest.raises(ToolError) as excinfo:
        await clinic.call("propose_booking", {"service": "follow_up", "slot_id": "slot_nope"})
    assert excinfo.value.code == "unknown_slot"

    with pytest.raises(ToolError) as excinfo:
        await clinic.call("confirm_booking", {"proposal_id": "prop_nope"})
    assert excinfo.value.code == "proposal_not_found"


async def test_missing_arguments_raise_invalid_arguments(clinic: ClinicClient) -> None:
    with pytest.raises(ToolError) as excinfo:
        await clinic.call("find_slots", {"day": "tuesday"})
    assert excinfo.value.code == "invalid_arguments"
    with pytest.raises(ToolError) as excinfo:
        await clinic.call("clinic_faq", {})
    assert excinfo.value.code == "invalid_arguments"


async def test_unknown_tool_raises_unknown_tool(clinic: ClinicClient) -> None:
    with pytest.raises(ToolError) as excinfo:
        await clinic.call("order_pizza", {})
    assert excinfo.value.code == "unknown_tool"


async def test_end_call_is_handled_locally() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=BASE)
    client = ClinicClient(BASE, client=http)
    assert await client.call("end_call", {}) == {"ok": True, "status": "ending"}
    assert requests == []
    await client.aclose()


async def test_transport_failure_maps_to_clinic_unreachable() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=BASE)
    client = ClinicClient(BASE, client=http)
    with pytest.raises(ToolError) as excinfo:
        await client.call("get_services", {})
    assert excinfo.value.code == "clinic_unreachable"
    await client.aclose()


async def test_clinic_error_messages_are_phone_masked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/services":
            return httpx.Response(
                404,
                json={"error": {"code": "nope", "message": "call +1 555 010 0134"}},
            )
        return httpx.Response(200, json=[])

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=BASE)
    client = ClinicClient(BASE, client=http)
    with caplog.at_level(logging.WARNING), pytest.raises(ToolError) as excinfo:
        await client.call("get_services", {})
    assert "555 010 0134" not in str(excinfo.value)
    assert "***-***-0134" in str(excinfo.value)
    assert "555 010 0134" not in caplog.text
    await client.aclose()


async def book_acupuncture(clinic: ClinicClient) -> str:
    """Book acupuncture on the first free slot on Tuesday; returns its booking id."""
    found = await clinic.call(
        "find_slots", {"service": "acupuncture", "day": "tuesday", "after": "08:00"}
    )
    booked = await clinic.call("confirm_booking", {"proposal_id": found["proposal_id"]})
    return str(booked["booking_id"])


async def test_a_search_for_a_move_proposes_both_halves(clinic: ClinicClient) -> None:
    booking_id = await book_acupuncture(clinic)
    move = {"service": "acupuncture", "day": "friday", "moving_booking_id": booking_id}
    found = await clinic.call("find_slots", {**move, "after": "08:00"})
    old = found["cancellation"]
    assert old["booking_id"] == booking_id
    assert found["summary"].startswith("an Acupuncture with")
    assert old["summary"].startswith("cancel the Acupuncture with")
    assert found["read_out"] == (
        f"I'd book {found['summary']}, and {old['summary']}. Shall I go ahead?"
    )
    for id_ in (found["proposal_id"], old["proposal_id"], booking_id):
        assert id_ in found["next_step"]
    # Nothing has changed yet, and both proposals can be confirmed.
    assert (await clinic.call("get_booking", {"booking_id": booking_id}))["status"] != "cancelled"
    await clinic.call("confirm_booking", {"proposal_id": found["proposal_id"]})
    await clinic.call(
        "confirm_cancellation", {"booking_id": booking_id, "proposal_id": old["proposal_id"]}
    )
    assert (await clinic.call("get_booking", {"booking_id": booking_id}))["status"] == "cancelled"


async def test_a_move_without_a_clear_time_proposes_nothing_yet(clinic: ClinicClient) -> None:
    booking_id = await book_acupuncture(clinic)
    found = await clinic.call(
        "find_slots",
        {"service": "acupuncture", "day": "friday", "moving_booking_id": booking_id},
    )
    assert "cancellation" not in found
    assert "proposal_id" not in found
    assert booking_id in found["next_step"]
    assert "find_slots" in found["next_step"]


async def test_moving_an_unknown_booking_is_an_error(clinic: ClinicClient) -> None:
    with pytest.raises(ToolError, match="booking"):
        await clinic.call(
            "find_slots",
            {
                "service": "acupuncture",
                "day": "friday",
                "after": "08:00",
                "moving_booking_id": "bk_nope",
            },
        )


async def test_a_day_alone_brings_one_morning_and_one_afternoon_time(
    clinic: ClinicClient, http_client: httpx.AsyncClient
) -> None:
    day = {"service": "initial_assessment", "from": "2026-10-20", "to": "2026-10-20"}
    free = [slot["start"][11:16] for slot in (await http_client.get("/slots", params=day)).json()]
    assert len(free) > 2
    found = await clinic.call("find_slots", {"service": "initial_assessment", "day": "tuesday"})
    offered = [slot["start"][11:16] for slot in found["slots"]]
    assert offered == [free[0], next(time for time in free if time >= "12:00")]
    assert found["more_times_free"] is True
    assert "find_slots" in found["next_step"]


async def test_two_free_times_or_fewer_come_back_as_they_are(clinic: ClinicClient) -> None:
    clinic_slots = (
        {"id": "s", "start": "2026-10-20T09:00:00"},
        {"id": "t", "start": "2026-10-20T10:00:00"},
    )
    assert _two_of(list(clinic_slots)) == list(clinic_slots)
    assert _two_of([]) == []
    morning = [{"start": f"2026-10-20T{hour:02d}:00:00"} for hour in (8, 9, 10)]
    assert _two_of(morning) == morning[:2]


@pytest.mark.parametrize("said", ["half past ten", "10:30", "10:30 AM", "ten thirty"])
async def test_the_time_may_be_passed_on_as_the_caller_said_it(
    november: ClinicClient, said: str
) -> None:
    found = await november.call(
        "find_slots", {"service": "initial_assessment", "day": "wednesday", "time": said}
    )
    assert found["requested_time_free"] is True
    assert found["summary"].endswith("at 10:30 AM")


async def test_a_time_nobody_can_read_is_an_error(november: ClinicClient) -> None:
    with pytest.raises(ToolError, match="half past ten"):
        await november.call(
            "find_slots", {"service": "initial_assessment", "day": "wednesday", "time": "soon"}
        )


@pytest.mark.parametrize(
    ("part", "first"),
    [
        ("morning", "08:30"),
        ("afternoon", "13:00"),
        ("the afternoon", "13:00"),
        ("two in the afternoon", "14:00"),
    ],
)
async def test_after_takes_a_part_of_the_day(november: ClinicClient, part: str, first: str) -> None:
    assert (await hours(november, after=part))[0] == first


async def test_nothing_is_free_in_the_evening(november: ClinicClient) -> None:
    assert await hours(november, after="evening") == []


async def test_a_new_booking_says_how_to_move_or_cancel_it(clinic: ClinicClient) -> None:
    """The local model otherwise books the new time and forgets the old booking."""
    found = await clinic.call(
        "find_slots", {"service": "acupuncture", "day": "tuesday", "after": "morning"}
    )
    booked = await clinic.call("confirm_booking", {"proposal_id": found["proposal_id"]})
    assert f"moving_booking_id {booked['booking_id']}" in booked["next_step"]
    assert f"propose_cancellation with booking_id {booked['booking_id']}" in booked["next_step"]


@pytest.mark.parametrize("args", [{}, {"time": "one"}, {"time": "noon"}, {"day": "sunday"}])
async def test_a_search_brings_the_real_price(clinic: ClinicClient, args: dict[str, str]) -> None:
    """Asked for the price after a search, the local model made one up."""
    found = await clinic.call("find_slots", {"service": "acupuncture", "day": "tuesday", **args})
    assert found["about_service"] == "Acupuncture takes 45 minutes and costs 95 dollars."


async def test_the_price_list_is_read_once(
    november: ClinicClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="httpx"):
        for _ in range(2):
            await november.call("find_slots", {"service": "acupuncture", "day": "tuesday"})
    asked = [record.getMessage() for record in caplog.records]
    assert sum("/services" in message for message in asked) == 1


def test_a_price_with_cents_is_spoken_in_full() -> None:
    assert SAY.about({"name": "Massage", "duration_min": 30, "price_cents": 7250}) == (
        "Massage takes 30 minutes and costs 72 dollars and 50 cents."
    )


async def test_a_search_works_without_the_price_list(
    clinic: ClinicClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = clinic._request

    async def no_services(method: str, path: str, **kwargs: Any) -> Any:
        if path == "/services":
            raise ToolError("clinic_unreachable", "down")
        return await request(method, path, **kwargs)

    monkeypatch.setattr(clinic, "_request", no_services)
    found = await clinic.call("find_slots", {"service": "acupuncture", "day": "tuesday"})
    assert found["slots"]
    assert "about_service" not in found


async def test_a_cancellation_that_fails_says_what_still_stands(clinic: ClinicClient) -> None:
    """The new half of a move may be booked by then, so the old one must not sound cancelled."""
    booking_id = await book_acupuncture(clinic)
    with pytest.raises(ToolError) as failed:
        await clinic.call(
            "confirm_cancellation", {"booking_id": booking_id, "proposal_id": "prop_gone"}
        )
    assert "still stands" in failed.value.message
    assert "not moved" in failed.value.message
    assert (await clinic.call("get_booking", {"booking_id": booking_id}))["status"] != "cancelled"


async def test_a_cancellation_that_may_have_worked_says_so(
    clinic: ClinicClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def lost(*_args: Any, **_kwargs: Any) -> Any:
        raise ToolError("clinic_unreachable", "the clinic system is not reachable right now")

    monkeypatch.setattr(clinic, "_request", lost)
    with pytest.raises(ToolError) as failed:
        await clinic.call("confirm_cancellation", {"booking_id": "bk_1", "proposal_id": "prop_1"})
    assert failed.value.code == "clinic_unreachable"
    assert "not known" in failed.value.message
    assert "still stands" not in failed.value.message


ANYTHING_ELSE = "Is there anything else I can help with?"


def pieces(text: str) -> list[str]:
    """``text`` as it is cut up for the voice."""
    chunker = SentenceChunker()
    return [
        *(piece for word in text.split() for piece in chunker.push(f"{word} ")),
        *chunker.flush(),
    ]


async def test_a_new_booking_brings_the_sentence_to_say(november: ClinicClient) -> None:
    search = {"service": "initial_assessment", "day": "wednesday", "time": "one"}
    found = await november.call("find_slots", search)
    booked = await november.call("confirm_booking", {"proposal_id": found["proposal_id"]})
    done = "You're booked with Dana Whitfield on Wednesday at 1:00 PM."
    assert booked["read_out"] == f"{done} {ANYTHING_ELSE}"
    assert "again" in booked["next_step"]
    proposal = await november.call("propose_cancellation", {"booking_id": booked["booking_id"]})
    gone = await november.call(
        "confirm_cancellation",
        {"booking_id": booked["booking_id"], "proposal_id": proposal["proposal_id"]},
    )
    over = "The appointment with Dana Whitfield on Wednesday at 1:00 PM is cancelled."
    assert gone["read_out"] == f"{over} {ANYTHING_ELSE}"


async def test_the_sentences_are_spoken_in_one_piece(clinic: ClinicClient) -> None:
    """The claim guard judges each piece alone, so the details must not be cut off."""
    names = [p["name"] for p in (await clinic.call("get_services", {}))["practitioners"]]
    for name in names:
        when = f"an Initial Assessment with {name} on Wednesday, November 4 at 10:30 AM"
        booked, cancelled = SAY.done(when, cancelled=False), SAY.done(when, cancelled=True)
        assert pieces(f"{booked} {ANYTHING_ELSE}") == [booked, ANYTHING_ELSE]
        assert pieces(f"{cancelled} {ANYTHING_ELSE}") == [cancelled, ANYTHING_ELSE]


async def start_move(clinic: ClinicClient) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Book, search for the move, and confirm the new half."""
    booking_id = await book_acupuncture(clinic)
    found = await clinic.call(
        "find_slots",
        {
            "service": "acupuncture",
            "day": "friday",
            "after": "morning",
            "moving_booking_id": booking_id,
        },
    )
    return (
        booking_id,
        found,
        await clinic.call("confirm_booking", {"proposal_id": found["proposal_id"]}),
    )


async def test_the_first_half_of_a_move_says_to_go_on(clinic: ClinicClient) -> None:
    booking_id, found, first = await start_move(clinic)
    assert "read_out" not in first
    assert "before you say anything" in first["next_step"]
    old = found["cancellation"]
    assert old["proposal_id"] in first["next_step"]
    done = await clinic.call(
        "confirm_cancellation", {"booking_id": booking_id, "proposal_id": old["proposal_id"]}
    )
    new, before = (
        SAY.done(found["summary"], cancelled=False),
        SAY.done(old["summary"], cancelled=True),
    )
    assert done["read_out"] == f"{new} {before} {ANYTHING_ELSE}"


async def test_a_move_cut_off_halfway_still_says_to_go_on(clinic: ClinicClient) -> None:
    """The caller spoke before the second half, so the model confirms the first one again."""
    booking_id, found, first = await start_move(clinic)
    again = await clinic.call("confirm_booking", {"proposal_id": found["proposal_id"]})
    assert again == first
    old = {"booking_id": booking_id, "proposal_id": found["cancellation"]["proposal_id"]}
    await clinic.call("confirm_cancellation", old)
    after = await clinic.call("confirm_booking", {"proposal_id": found["proposal_id"]})
    assert after["read_out"].startswith("You're booked with")
    assert "confirm_cancellation" not in after["next_step"]


async def test_half_a_move_names_both_appointments(clinic: ClinicClient) -> None:
    booking_id, found, _ = await start_move(clinic)
    with pytest.raises(ToolError) as failed:
        await clinic.call(
            "confirm_cancellation",
            {"booking_id": booking_id, "proposal_id": "prop_gone"},
        )
    old = found["cancellation"]["summary"].removeprefix("cancel ")
    both = f"You now have both: {found['summary']}, and {old}. I couldn't cancel the old one."
    assert both in failed.value.message
    assert not is_completion_claim(both)


async def test_a_lost_connection_halfway_names_the_new_appointment(
    clinic: ClinicClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    booking_id, found, _ = await start_move(clinic)

    async def lost(*_args: Any, **_kwargs: Any) -> Any:
        raise ToolError("clinic_unreachable", "the clinic system is not reachable right now")

    monkeypatch.setattr(clinic, "_request", lost)
    with pytest.raises(ToolError) as failed:
        await clinic.call(
            "confirm_cancellation", {"booking_id": booking_id, "proposal_id": "prop_1"}
        )
    assert "not known" in failed.value.message
    assert SAY.done(found["summary"], cancelled=False) in failed.value.message
    assert "both" not in failed.value.message


async def test_a_failed_cancellation_alone_mentions_no_other(clinic: ClinicClient) -> None:
    booking_id = await book_acupuncture(clinic)
    with pytest.raises(ToolError) as failed:
        await clinic.call(
            "confirm_cancellation", {"booking_id": booking_id, "proposal_id": "prop_gone"}
        )
    assert "both" not in failed.value.message


# -- the day in the caller's words ---------------------------------------------


@pytest.mark.parametrize(
    ("said", "day"),
    [
        ("next wednesday", "2026-10-21"),
        ("a week from Wednesday", "2026-10-28"),
        ("tomorrow", "2026-10-19"),
        ("the twenty second", "2026-10-22"),
    ],
)
async def test_the_search_takes_the_day_in_the_callers_words(
    clinic: ClinicClient, said: str, day: str
) -> None:
    """Today is Sunday, October 18."""
    found = await clinic.call("find_slots", {"service": "initial_assessment", "day": said})
    assert found["slots"]
    assert {slot["start"][:10] for slot in found["slots"]} == {day}


async def test_an_unclear_day_is_asked_about_without_talk_of_formats(clinic: ClinicClient) -> None:
    with pytest.raises(ToolError) as failed:
        await clinic.call("find_slots", {"service": "follow_up", "day": "Tuesday or Wednesday"})
    assert failed.value.code == "invalid_arguments"
    assert "Ask the caller which day" in failed.value.message
    assert "ISO" not in failed.value.message


@pytest.mark.parametrize("said", ["morning", "in the morning", "Friday morning"])
async def test_a_part_of_the_day_is_no_mistake_in_time(november: ClinicClient, said: str) -> None:
    """The local model often passes "morning" as the time instead of as "after"."""
    search = {"service": "sports_massage", "day": "friday"}
    found = await november.call("find_slots", {**search, "time": said})
    after = await november.call("find_slots", {**search, "after": "morning"})
    assert found["summary"] == after["summary"]
    assert "at 8:00 AM" in found["summary"]
    assert found["proposal_id"]


async def test_a_part_of_the_day_in_french_is_no_mistake_in_time(november: ClinicClient) -> None:
    french = november.speaking("fr")
    search = {"service": "sports_massage", "day": "vendredi", "time": "le matin"}
    found = await french.call("find_slots", search)
    assert found["slots"][0]["start"][11:16] == "08:00"


@pytest.mark.parametrize(
    "named", ["Priya Chandrasekhar", "priya", "Dr. Chandrasekhar", "priya_chandrasekhar"]
)
async def test_a_practitioner_may_be_passed_by_name(november: ClinicClient, named: str) -> None:
    search = {"service": "vestibular_assessment", "day": "tuesday", "after": "morning"}
    found = await november.call("find_slots", {**search, "practitioner": named})
    assert "with Priya Chandrasekhar on Tuesday, November 3 at 8:00 AM" in found["summary"]
    # Dana is free on that day too, but wasn't asked for.
    assert {slot["practitioner_id"] for slot in found["slots"]} == {"priya_chandrasekhar"}


@pytest.mark.parametrize("named", ["Alex Morgan", "Dana Bellamy"])
async def test_an_unknown_practitioner_is_an_error_that_names_the_known(
    november: ClinicClient, named: str
) -> None:
    search = {"service": "vestibular_assessment", "day": "tuesday", "practitioner": named}
    with pytest.raises(ToolError) as failed:
        await november.call("find_slots", search)
    assert failed.value.code == "unknown_practitioner"
    assert "Priya Chandrasekhar" in failed.value.message


async def test_a_move_keeps_the_service_unless_told_otherwise(clinic: ClinicClient) -> None:
    booking_id = await book_acupuncture(clinic)
    found = await clinic.call(
        "find_slots", {"day": "friday", "after": "morning", "moving_booking_id": booking_id}
    )
    assert found["summary"].startswith("an Acupuncture with")
    assert found["cancellation"]["booking_id"] == booking_id


async def test_a_search_without_a_service_is_still_an_error(clinic: ClinicClient) -> None:
    with pytest.raises(ToolError, match="service"):
        await clinic.call("find_slots", {"day": "friday"})


async def test_moving_to_monday_on_a_monday_means_the_next_one(november: ClinicClient) -> None:
    """Today is Monday, November 2, and the booking is on Friday."""
    search = {"service": "follow_up", "day": "friday", "after": "morning"}
    held = await november.call("find_slots", search)
    booked = await november.call("confirm_booking", {"proposal_id": held["proposal_id"]})
    move = {"service": "follow_up", "time": "ten", "moving_booking_id": booked["booking_id"]}
    for day in ("monday", "Monday morning"):
        found = await november.call("find_slots", {**move, "day": day})
        assert "Monday, November 9 at 10:00 AM" in found["summary"]
    today = await november.call("find_slots", {**move, "day": "today"})
    assert {slot["start"][:10] for slot in today["slots"]} == {"2026-11-02"}


async def test_a_booking_id_nobody_gave_out_says_that_nothing_may_be_booked(
    clinic: ClinicClient,
) -> None:
    with pytest.raises(ToolError) as failed:
        await clinic.call("propose_cancellation", {"booking_id": "bk_7a2b3c4d5e6f"})
    assert failed.value.code == "unknown_booking"
    assert "confirm_booking has not run in this call, nothing is booked" in failed.value.message


async def test_a_made_up_booking_doesnt_hide_the_free_times(clinic: ClinicClient) -> None:
    search = {"service": "acupuncture", "day": "friday"}
    found = await clinic.call("find_slots", {**search, "moving_booking_id": "bk_nope"})
    assert found["slots"]


@pytest.mark.parametrize(
    "written", ["bk_seed_0001", "bk_seed0001", "BK seed 0001", "bkseed0001", "bk-seed-0001"]
)
async def test_a_dictated_reference_may_be_written_differently(
    november: ClinicClient, written: str
) -> None:
    booking = await november.call("get_booking", {"booking_id": written})
    assert booking["booking_id"] == "bk_seed_0001"
    asked = await november.call("propose_cancellation", {"booking_id": written})
    await november.call(
        "confirm_cancellation", {"booking_id": written, "proposal_id": asked["proposal_id"]}
    )
    booking = await november.call("get_booking", {"booking_id": "bk_seed_0001"})
    assert booking["status"] == "cancelled"


@pytest.mark.parametrize("written", ["bk_seed_1", "seed_0001", "bk_seed_00011", "0001"])
async def test_another_reference_is_not_guessed(november: ClinicClient, written: str) -> None:
    with pytest.raises(ToolError) as failed:
        await november.call("get_booking", {"booking_id": written})
    assert failed.value.code == "unknown_booking"


async def test_a_move_takes_a_dictated_reference(november: ClinicClient) -> None:
    search = {"service": "follow_up", "day": "wednesday", "after": "morning"}
    found = await november.call("find_slots", {**search, "moving_booking_id": "bk_seed0001"})
    assert found["cancellation"]["booking_id"] == "bk_seed_0001"
    assert "bk_seed0001" not in found["next_step"]


async def test_a_booking_that_was_looked_up_says_how_to_cancel_or_move_it(
    november: ClinicClient,
) -> None:
    """Left to itself, the model asks "Shall I cancel it?", and the yes confirms nothing."""
    booking = await november.call("get_booking", {"booking_id": "bk_seed0001"})
    next_step = booking["next_step"]
    assert "propose_cancellation with booking_id bk_seed_0001" in next_step
    assert "moving_booking_id bk_seed_0001" in next_step
    assert "before you say anything" in next_step


async def test_a_cancelled_booking_has_nothing_left_to_cancel(november: ClinicClient) -> None:
    asked = await november.call("propose_cancellation", {"booking_id": "bk_seed_0001"})
    ids = {"booking_id": "bk_seed_0001", "proposal_id": asked["proposal_id"]}
    await november.call("confirm_cancellation", ids)
    booking = await november.call("get_booking", {"booking_id": "bk_seed_0001"})
    assert booking["status"] == "cancelled"
    assert "next_step" not in booking
