"""Booking and cancellation: propose, read-back, confirm and idempotency.

The client fixture here builds the app on a mutable clock so proposal expiry
can be driven deterministically.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from datetime import date, datetime, timedelta
from typing import Any, cast

import httpx
import pytest
from fastapi import FastAPI

from clinic.app import create_app
from clinic.models import CLINIC_TZ

SEED = 1234
TODAY = date(2026, 10, 19)
NOW = datetime(2026, 10, 19, 8, 30, tzinfo=CLINIC_TZ)


class MutableClock:
    """A clock the tests advance by hand."""

    def __init__(self, start: datetime) -> None:
        self.current = start

    def __call__(self) -> datetime:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current = self.current + timedelta(seconds=seconds)


@pytest.fixture
def clock() -> MutableClock:
    return MutableClock(NOW)


@pytest.fixture
def app(clock: MutableClock) -> FastAPI:
    return create_app(seed=SEED, today=TODAY, admin=True, clock=clock)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://clinic.test") as http_client:
        yield http_client


async def _slots(client: httpx.AsyncClient, service: str) -> list[dict[str, Any]]:
    response = await client.get("/slots", params={"service": service})
    assert response.status_code == 200
    body = cast(list[dict[str, Any]], response.json())
    assert body, f"no free {service} slots"
    return body


async def _propose(
    client: httpx.AsyncClient,
    *,
    service: str = "initial_assessment",
    slot_id: str | None = None,
    caller_name: str | None = None,
    phone: str | None = None,
) -> tuple[dict[str, Any], str]:
    if slot_id is None:
        slot_id = str((await _slots(client, service))[0]["id"])
    payload: dict[str, Any] = {"service": service, "slot_id": slot_id}
    if caller_name is not None:
        payload["caller_name"] = caller_name
    if phone is not None:
        payload["phone"] = phone
    response = await client.post("/bookings/propose", json=payload)
    assert response.status_code == 200, response.text
    return cast(dict[str, Any], response.json()), slot_id


async def _book(client: httpx.AsyncClient, service: str = "initial_assessment") -> dict[str, Any]:
    proposal, _ = await _propose(client, service=service)
    response = await client.post("/bookings/confirm", json={"proposal_id": proposal["proposal_id"]})
    assert response.status_code == 200, response.text
    return cast(dict[str, Any], response.json())


async def _state(client: httpx.AsyncClient) -> dict[str, Any]:
    response = await client.get("/admin/state")
    assert response.status_code == 200
    return cast(dict[str, Any], response.json())


async def _booking_slot_id(client: httpx.AsyncClient, booking_id: str) -> str:
    response = await client.get(f"/bookings/{booking_id}")
    assert response.status_code == 200
    return str(response.json()["slot"]["id"])


async def test_propose_returns_a_readback_summary(client: httpx.AsyncClient) -> None:
    slots = await _slots(client, "initial_assessment")
    slot = slots[0]
    response = await client.post(
        "/bookings/propose", json={"service": "initial_assessment", "slot_id": slot["id"]}
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"proposal_id", "summary", "expires_at"}
    assert str(body["proposal_id"]).startswith("prop_")
    assert body["expires_at"] == "2026-10-19T08:35:00-04:00"

    summary = str(body["summary"])
    practitioners = {p["id"]: p["name"] for p in (await client.get("/practitioners")).json()}
    assert summary.startswith("an Initial Assessment with ")
    assert str(practitioners[slot["practitioner_id"]]) in summary
    start = datetime.fromisoformat(str(slot["start"]))
    assert start.strftime("%A") in summary
    assert start.strftime("%B") in summary
    assert f"{start.strftime('%B')} {start.day}" in summary
    meridiem = "AM" if start.hour < 12 else "PM"
    assert meridiem in summary


async def test_propose_rejects_unknown_ids_and_mismatches(client: httpx.AsyncClient) -> None:
    slot = (await _slots(client, "acupuncture"))[0]
    unknown_service = await client.post(
        "/bookings/propose", json={"service": "nope", "slot_id": slot["id"]}
    )
    assert unknown_service.status_code == 404
    assert unknown_service.json()["error"]["code"] == "unknown_service"

    unknown_slot = await client.post(
        "/bookings/propose", json={"service": "acupuncture", "slot_id": "nope"}
    )
    assert unknown_slot.status_code == 404
    assert unknown_slot.json()["error"]["code"] == "unknown_slot"

    mismatch = await client.post(
        "/bookings/propose", json={"service": "initial_assessment", "slot_id": slot["id"]}
    )
    assert mismatch.status_code == 422
    assert mismatch.json()["error"]["code"] == "slot_service_mismatch"


async def test_propose_validates_the_payload(client: httpx.AsyncClient) -> None:
    missing = await client.post("/bookings/propose", json={"service": "acupuncture"})
    assert missing.status_code == 422
    assert missing.json()["error"]["code"] == "invalid_request"

    extra = await client.post(
        "/bookings/propose",
        json={"service": "acupuncture", "slot_id": "x", "surprise": True},
    )
    assert extra.status_code == 422
    assert extra.json()["error"]["code"] == "invalid_request"


async def test_propose_on_a_taken_slot_is_409(client: httpx.AsyncClient) -> None:
    state = await _state(client)
    booked = next(slot for slot in state["slots"] if slot["status"] == "booked")
    response = await client.post(
        "/bookings/propose",
        json={"service": booked["service_ids"][0], "slot_id": booked["id"]},
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "slot_taken"


async def test_confirm_unknown_proposal_is_404(client: httpx.AsyncClient) -> None:
    response = await client.post("/bookings/confirm", json={"proposal_id": "prop_nope"})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "proposal_not_found"


async def test_confirm_rejects_a_cancel_proposal(client: httpx.AsyncClient) -> None:
    booking = await _book(client)
    cancel = await client.post(f"/bookings/{booking['booking_id']}/cancel/propose")
    assert cancel.status_code == 200
    response = await client.post(
        "/bookings/confirm", json={"proposal_id": cancel.json()["proposal_id"]}
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "wrong_proposal_kind"


async def test_proposal_is_valid_just_before_it_expires(
    client: httpx.AsyncClient, clock: MutableClock
) -> None:
    proposal, _ = await _propose(client)
    clock.advance(299)
    response = await client.post("/bookings/confirm", json={"proposal_id": proposal["proposal_id"]})
    assert response.status_code == 200


async def test_proposal_expires_after_five_minutes(
    client: httpx.AsyncClient, clock: MutableClock
) -> None:
    proposal, _ = await _propose(client)
    clock.advance(300)
    response = await client.post("/bookings/confirm", json={"proposal_id": proposal["proposal_id"]})
    assert response.status_code == 410
    assert response.json()["error"]["code"] == "proposal_expired"


async def test_confirming_twice_changes_nothing(client: httpx.AsyncClient) -> None:
    """PRD section 12 named test: confirming twice yields exactly one booking."""
    proposal, slot_id = await _propose(client)
    first = await client.post("/bookings/confirm", json={"proposal_id": proposal["proposal_id"]})
    second = await client.post("/bookings/confirm", json={"proposal_id": proposal["proposal_id"]})
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()
    booking_id = first.json()["booking_id"]

    state = await _state(client)
    assert sum(1 for booking in state["bookings"] if booking["booking_id"] == booking_id) == 1
    matching_slots = [slot for slot in state["slots"] if slot["id"] == slot_id]
    assert matching_slots[0]["status"] == "booked"


async def test_two_proposals_for_one_slot_first_confirm_wins(client: httpx.AsyncClient) -> None:
    slot = (await _slots(client, "follow_up"))[0]
    first, _ = await _propose(client, service="follow_up", slot_id=str(slot["id"]))
    second, _ = await _propose(client, service="follow_up", slot_id=str(slot["id"]))

    won = await client.post("/bookings/confirm", json={"proposal_id": first["proposal_id"]})
    assert won.status_code == 200
    lost = await client.post("/bookings/confirm", json={"proposal_id": second["proposal_id"]})
    assert lost.status_code == 409
    assert lost.json()["error"]["code"] == "slot_taken"


async def test_concurrent_confirms_of_one_proposal_create_one_booking(
    client: httpx.AsyncClient,
) -> None:
    proposal, slot_id = await _propose(client)
    responses = await asyncio.gather(
        *(
            client.post("/bookings/confirm", json={"proposal_id": proposal["proposal_id"]})
            for _ in range(20)
        )
    )
    assert all(response.status_code == 200 for response in responses)
    booking_ids = {response.json()["booking_id"] for response in responses}
    assert len(booking_ids) == 1

    state = await _state(client)
    assert (
        sum(
            1
            for booking in state["bookings"]
            if booking["slot"]["id"] == slot_id and booking["status"] == "booked"
        )
        == 1
    )


async def test_get_booking_roundtrip_and_unknown(client: httpx.AsyncClient) -> None:
    booking = await _book(client)
    booking_id = str(booking["booking_id"])
    response = await client.get(f"/bookings/{booking_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["booking_id"] == booking_id
    assert body["status"] == "booked"
    assert body["created_at"] == "2026-10-19T08:30:00-04:00"
    assert body["slot"]["id"]
    assert body["service"]["name"]
    assert body["practitioner"]["name"]

    missing = await client.get("/bookings/bk_nope")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "unknown_booking"


async def test_cancel_flow_frees_the_slot_and_is_idempotent(client: httpx.AsyncClient) -> None:
    booking = await _book(client)
    booking_id = str(booking["booking_id"])
    slot_id = await _booking_slot_id(client, booking_id)

    proposed = await client.post(f"/bookings/{booking_id}/cancel/propose")
    assert proposed.status_code == 200
    proposal = proposed.json()
    assert set(proposal) == {"proposal_id", "summary", "expires_at"}
    assert str(proposal["summary"]).startswith("cancel the Initial Assessment with ")

    payload = {"proposal_id": proposal["proposal_id"]}
    first = await client.post(f"/bookings/{booking_id}/cancel/confirm", json=payload)
    second = await client.post(f"/bookings/{booking_id}/cancel/confirm", json=payload)
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()
    assert first.json() == {"booking_id": booking_id, "status": "cancelled"}

    detail = await client.get(f"/bookings/{booking_id}")
    assert detail.json()["status"] == "cancelled"
    state = await _state(client)
    matching = [slot for slot in state["slots"] if slot["id"] == slot_id]
    assert matching[0]["status"] == "free"

    free_ids = {slot["id"] for slot in await _slots(client, "initial_assessment")}
    assert slot_id in free_ids


async def test_cancel_errors(client: httpx.AsyncClient, clock: MutableClock) -> None:
    booking = await _book(client)
    booking_id = str(booking["booking_id"])

    unknown_booking = await client.post("/bookings/bk_nope/cancel/propose")
    assert unknown_booking.status_code == 404
    assert unknown_booking.json()["error"]["code"] == "unknown_booking"

    unknown_proposal = await client.post(
        f"/bookings/{booking_id}/cancel/confirm", json={"proposal_id": "prop_nope"}
    )
    assert unknown_proposal.status_code == 404
    assert unknown_proposal.json()["error"]["code"] == "proposal_not_found"

    book_proposal, _ = await _propose(client)
    wrong_kind = await client.post(
        f"/bookings/{booking_id}/cancel/confirm",
        json={"proposal_id": book_proposal["proposal_id"]},
    )
    assert wrong_kind.status_code == 409
    assert wrong_kind.json()["error"]["code"] == "wrong_proposal_kind"

    other = await _book(client, service="follow_up")
    mismatch = await client.post(
        f"/bookings/{other['booking_id']}/cancel/confirm",
        json={
            "proposal_id": (await client.post(f"/bookings/{booking_id}/cancel/propose")).json()[
                "proposal_id"
            ]
        },
    )
    assert mismatch.status_code == 409
    assert mismatch.json()["error"]["code"] == "proposal_booking_mismatch"

    expiring = await client.post(f"/bookings/{booking_id}/cancel/propose")
    clock.advance(300)
    expired = await client.post(
        f"/bookings/{booking_id}/cancel/confirm",
        json={"proposal_id": expiring.json()["proposal_id"]},
    )
    assert expired.status_code == 410
    assert expired.json()["error"]["code"] == "proposal_expired"

    first = await client.post(f"/bookings/{booking_id}/cancel/propose")
    confirmed = await client.post(
        f"/bookings/{booking_id}/cancel/confirm",
        json={"proposal_id": first.json()["proposal_id"]},
    )
    assert confirmed.status_code == 200
    second_proposal = await client.post(f"/bookings/{booking_id}/cancel/propose")
    assert second_proposal.status_code == 409
    assert second_proposal.json()["error"]["code"] == "already_cancelled"


async def test_scenario_phone_is_never_returned_or_logged(
    client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    phone = "+1 555 010 0134"
    digits = "5550100134"
    with caplog.at_level(logging.DEBUG):
        proposal, _ = await _propose(client, caller_name="Alex Morgan", phone=phone)
        confirmed = await client.post(
            "/bookings/confirm", json={"proposal_id": proposal["proposal_id"]}
        )
        detail = await client.get(f"/bookings/{confirmed.json()['booking_id']}")
        state = await client.get("/admin/state")
    for response in (confirmed, detail, state):
        assert digits not in response.text
        assert phone not in response.text
    assert digits not in caplog.text
    assert phone not in caplog.text
