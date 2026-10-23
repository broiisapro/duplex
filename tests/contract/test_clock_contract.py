"""Clock contract (frozen semantics: monotonic only, sleeps on its own time).

Every parameterized test runs against :data:`IMPLEMENTATIONS`. A manual clock
(``FakeClock``) additionally promises that time moves only when the test
advances it; the case supplies the driver for that, so no invariant test
type-checks the object under test. Exact fake-clock values live in the direct
test at the bottom.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import pytest

from duplex.core.clock import Clock, FakeClock, MonotonicClock


def _advance(clock: Clock, ms: float) -> int:
    """Advance a manual clock (raises ``TypeError`` for a real clock)."""
    if not isinstance(clock, FakeClock):
        raise TypeError("only a manual clock can be advanced")
    return clock.advance(ms)


async def _settle(clock: Clock) -> None:
    """Let a manual clock's woken tasks run (a no-op for a real clock)."""
    if not isinstance(clock, FakeClock):
        raise TypeError("only a manual clock can be settled")
    await clock.settle()


def _no_advance(clock: Clock, ms: float) -> int:
    raise AssertionError("this clock is not manual")


async def _no_settle(clock: Clock) -> None:
    raise AssertionError("this clock is not manual")


@dataclass(frozen=True)
class ClockCase:
    """One clock implementation plus the test driver it supports."""

    name: str
    make: Callable[[], Clock]
    manual: bool = False
    advance: Callable[[Clock, float], int] = _no_advance
    settle: Callable[[Clock], Awaitable[None]] = _no_settle


IMPLEMENTATIONS: list[ClockCase] = [
    ClockCase("monotonic", MonotonicClock),
    ClockCase("fake", FakeClock, manual=True, advance=_advance, settle=_settle),
]


@pytest.fixture(params=IMPLEMENTATIONS, ids=[case.name for case in IMPLEMENTATIONS])
def case(request: pytest.FixtureRequest) -> ClockCase:
    entry: ClockCase = request.param
    return entry


@pytest.fixture
def clock(case: ClockCase) -> Clock:
    return case.make()


def test_now_ns_is_an_int_and_non_decreasing(clock: Clock) -> None:
    first = clock.now_ns()
    second = clock.now_ns()
    assert isinstance(first, int)
    assert second >= first


async def test_sleep_zero_returns_immediately(clock: Clock) -> None:
    await asyncio.wait_for(clock.sleep(0), timeout=1.0)


async def test_sleep_until_a_past_deadline_returns_immediately(clock: Clock) -> None:
    await asyncio.wait_for(clock.sleep_until(clock.now_ns() - 1), timeout=1.0)


async def test_sleep_until_waits_for_the_deadline(case: ClockCase, clock: Clock) -> None:
    deadline = clock.now_ns() + 20_000_000
    done = False

    async def waiter() -> None:
        nonlocal done
        await clock.sleep_until(deadline)
        done = True

    task = asyncio.create_task(waiter())
    if case.manual:
        await case.settle(clock)
        assert done is False
        case.advance(clock, 10)
        await case.settle(clock)
        assert done is False
        case.advance(clock, 10)
        await case.settle(clock)
    else:
        await asyncio.wait_for(task, timeout=2.0)
    assert done is True
    assert clock.now_ns() >= deadline - 1_000_000
    await task


async def test_sleep_waits_for_the_duration(case: ClockCase, clock: Clock) -> None:
    start = clock.now_ns()
    if case.manual:
        task = asyncio.create_task(clock.sleep(0.02))
        await case.settle(clock)
        assert task.done() is False
        case.advance(clock, 19)
        await case.settle(clock)
        assert task.done() is False
        case.advance(clock, 1)
        await case.settle(clock)
        await asyncio.wait_for(task, timeout=1.0)
    else:
        await asyncio.wait_for(clock.sleep(0.02), timeout=2.0)
    assert clock.now_ns() - start >= 20_000_000 - 1_000_000


# -- per-implementation expectations (direct FakeClock test) -----------------


def test_fake_clock_advance_moves_time_exactly() -> None:
    clock = FakeClock()
    assert clock.advance(1500) == 0
    assert clock.now_ns() == 1_500_000_000
