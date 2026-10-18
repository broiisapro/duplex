"""Shared fixtures for the clinic tests.

Harbourview Physio is a fictional demo clinic; every fixture uses the same
deterministic seed and a fixed "today" (2026-10-19, a Monday) so the expected
calendar is stable and independent of the machine's clock.
"""

from __future__ import annotations

from datetime import date

import pytest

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
