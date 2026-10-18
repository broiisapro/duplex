"""Shared fixtures for the clinic tests.

Harbourview Physio is a fictional demo clinic; every fixture uses the same
deterministic seed and a fixed "today" (2026-10-19, a Monday) so the expected
calendar is stable and independent of the machine's clock.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import date

import httpx
import pytest
from fastapi import FastAPI

from clinic.app import create_app

#: Fixed "today" for tests: Monday 2026-10-19.
TODAY = date(2026, 10, 19)

#: Fixed seed for tests, matching the product default.
SEED = 1234


@pytest.fixture
def seed() -> int:
    """The seed shared by clinic tests."""
    return SEED


@pytest.fixture
def today() -> date:
    """The fixed "today" shared by clinic tests."""
    return TODAY


def _client_for(application: FastAPI) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=application)
    return httpx.AsyncClient(transport=transport, base_url="http://clinic.test")


@pytest.fixture
def app() -> FastAPI:
    """The clinic app with admin routes enabled (the OpenAPI doc's shape)."""
    return create_app(seed=SEED, today=TODAY, admin=True)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    """An in-process HTTP client for the admin-enabled app (no real port)."""
    async with _client_for(app) as http_client:
        yield http_client


@pytest.fixture
def public_app() -> FastAPI:
    """The clinic app as it runs by default, with admin routes hidden."""
    return create_app(seed=SEED, today=TODAY, admin=False)


@pytest.fixture
async def public_client(public_app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    """An in-process HTTP client for the public app."""
    async with _client_for(public_app) as http_client:
        yield http_client
