"""Read endpoints: health, services, practitioners, slots — and the error shape."""

from __future__ import annotations

from datetime import datetime

import httpx
from fastapi import FastAPI

from clinic.models import CLINIC_TZ


async def test_health(client: httpx.AsyncClient) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["name"] == "Harbourview Physio (fictional demo clinic)"
    assert body["seed"] == 1234
    assert body["today"] == "2026-10-19"


async def test_services(client: httpx.AsyncClient) -> None:
    response = await client.get("/services")
    assert response.status_code == 200
    services = response.json()
    assert {service["id"] for service in services} >= {
        "initial_assessment",
        "follow_up",
        "sports_massage",
        "vestibular_assessment",
        "acupuncture",
    }
    assert all(service["price_cents"] > 0 for service in services)
    assert all(service["duration_min"] > 0 for service in services)


async def test_practitioners(client: httpx.AsyncClient) -> None:
    response = await client.get("/practitioners")
    assert response.status_code == 200
    practitioners = response.json()
    assert len(practitioners) == 4
    assert all(practitioner["service_ids"] for practitioner in practitioners)


async def test_slots_default_to_free_sorted_and_capped(
    client: httpx.AsyncClient, app: FastAPI
) -> None:
    response = await client.get("/slots")
    assert response.status_code == 200
    slots = response.json()
    assert len(slots) == 50
    starts = [slot["start"] for slot in slots]
    assert starts == sorted(starts)
    store = app.state.store
    assert all(store.is_slot_free(slot["id"]) for slot in slots)
    assert all(datetime.fromisoformat(slot["start"]).tzinfo is not None for slot in slots)
    assert all(slot["start"].endswith(("-04:00", "-05:00")) for slot in slots)


async def test_slots_filter_by_service_on_one_day(client: httpx.AsyncClient) -> None:
    params = {"service": "acupuncture", "from": "2026-10-19", "to": "2026-10-19"}
    response = await client.get("/slots", params=params)
    assert response.status_code == 200
    slots = response.json()
    assert slots
    assert all(slot["service_ids"] == ["acupuncture"] for slot in slots)
    assert all(slot["start"].startswith("2026-10-19") for slot in slots)


async def test_slots_on_a_sunday_are_an_empty_list(client: httpx.AsyncClient) -> None:
    params = {"service": "acupuncture", "from": "2026-10-25", "to": "2026-10-25"}
    response = await client.get("/slots", params=params)
    assert response.status_code == 200
    assert response.json() == []


async def test_slots_filter_by_practitioner(client: httpx.AsyncClient) -> None:
    response = await client.get("/slots", params={"practitioner": "dana_whitfield"})
    assert response.status_code == 200
    slots = response.json()
    assert slots
    assert all(slot["practitioner_id"] == "dana_whitfield" for slot in slots)


async def test_slots_datetime_bounds_are_clinic_local(client: httpx.AsyncClient) -> None:
    params = {
        "practitioner": "dana_whitfield",
        "from": "2026-10-19T13:00:00",
        "to": "2026-10-19T18:00:00",
    }
    response = await client.get("/slots", params=params)
    assert response.status_code == 200
    slots = response.json()
    assert slots
    for slot in slots:
        start = datetime.fromisoformat(slot["start"])
        assert start >= datetime(2026, 10, 19, 13, 0, tzinfo=CLINIC_TZ)
        assert start <= datetime(2026, 10, 19, 18, 0, tzinfo=CLINIC_TZ)


async def test_slots_treats_blank_filters_as_absent(client: httpx.AsyncClient) -> None:
    response = await client.get("/slots", params={"service": "", "from": "", "to": ""})
    assert response.status_code == 200
    assert len(response.json()) == 50


async def test_unknown_service_is_a_404_with_the_error_shape(client: httpx.AsyncClient) -> None:
    response = await client.get("/slots", params={"service": "nope"})
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "unknown_service"
    assert "nope" in body["error"]["message"]


async def test_unknown_practitioner_is_a_404(client: httpx.AsyncClient) -> None:
    response = await client.get("/slots", params={"practitioner": "nope"})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_practitioner"


async def test_invalid_date_is_a_422(client: httpx.AsyncClient) -> None:
    response = await client.get("/slots", params={"from": "yesterday"})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "invalid_datetime"
    assert "yesterday" in body["error"]["message"]


async def test_unknown_route_and_method_use_the_error_shape(client: httpx.AsyncClient) -> None:
    missing = await client.get("/nope")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"
    wrong_method = await client.post("/services")
    assert wrong_method.status_code == 405
    assert wrong_method.json()["error"]["code"] == "method_not_allowed"
