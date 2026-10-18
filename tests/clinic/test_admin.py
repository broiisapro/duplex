"""Admin API gating and reset behaviour."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI

from clinic.app import create_app


async def test_admin_routes_are_hidden_on_the_public_app(public_client: httpx.AsyncClient) -> None:
    state = await public_client.get("/admin/state")
    assert state.status_code == 404
    assert state.json()["error"]["code"] == "not_found"
    reset = await public_client.post("/admin/reset")
    assert reset.status_code == 404
    assert reset.json()["error"]["code"] == "not_found"


async def test_admin_routes_exist_on_the_admin_app(client: httpx.AsyncClient) -> None:
    response = await client.get("/admin/state")
    assert response.status_code == 200
    body = response.json()
    assert body["seed"] == 1234
    assert body["today"] == "2026-10-19"
    assert body["counts"]["slots"] == len(body["slots"])
    assert body["counts"]["free_slots"] > 0


async def test_clinic_admin_env_of_one_enables_the_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLINIC_ADMIN", "1 ")
    application = create_app(seed=1234, today=None)
    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://clinic.test") as client:
        assert (await client.get("/admin/state")).status_code == 200


@pytest.mark.parametrize("value", ["0", "true", "yes", ""])
async def test_clinic_admin_env_other_values_keep_the_routes_hidden(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("CLINIC_ADMIN", value)
    application = create_app(seed=1234, today=None)
    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://clinic.test") as client:
        assert (await client.get("/admin/state")).status_code == 404


async def test_reset_with_seed_and_today_regenerates_the_state(client: httpx.AsyncClient) -> None:
    response = await client.post("/admin/reset", json={"seed": 99, "today": "2027-01-04"})
    assert response.status_code == 200
    body = response.json()
    assert body["seed"] == 99
    assert body["today"] == "2027-01-04"
    assert {slot["start"][:10] for slot in body["slots"]} >= {"2027-01-04"}
    assert body["counts"]["free_slots"] > 0


async def test_reset_without_a_body_keeps_seed_and_today(client: httpx.AsyncClient) -> None:
    response = await client.post("/admin/reset")
    assert response.status_code == 200
    body = response.json()
    assert body["seed"] == 1234
    assert body["today"] == "2026-10-19"


async def test_reset_with_an_empty_object_keeps_seed_and_today(client: httpx.AsyncClient) -> None:
    response = await client.post("/admin/reset", json={})
    assert response.status_code == 200
    body = response.json()
    assert body["seed"] == 1234
    assert body["today"] == "2026-10-19"


async def test_reset_rejects_a_bad_today(client: httpx.AsyncClient) -> None:
    response = await client.post("/admin/reset", json={"today": "someday"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


async def test_reset_rejects_unknown_fields(client: httpx.AsyncClient) -> None:
    response = await client.post("/admin/reset", json={"seed": 1, "everything": True})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


async def test_state_slot_status_matches_the_store(app: FastAPI, client: httpx.AsyncClient) -> None:
    body = (await client.get("/admin/state")).json()
    store = app.state.store
    for slot in body["slots"]:
        assert (slot["status"] == "free") is store.is_slot_free(slot["id"])
    assert body["counts"]["free_slots"] == sum(
        1 for slot in body["slots"] if slot["status"] == "free"
    )
