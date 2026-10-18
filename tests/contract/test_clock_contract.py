"""Clock contract (frozen semantics: monotonic only, sleeps on its own time).

Every test is parameterized over :data:`IMPLEMENTATIONS`; real clocks added in
later workstreams append to that list behind their own marker.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest

from duplex.core.clock import Clock, FakeClock, MonotonicClock

IMPLEMENTATIONS: list[tuple[str, Callable[[], Clock]]] = [
    ("monotonic", MonotonicClock),
    ("fake", FakeClock),
]


@pytest.fixture(
    params=[factory for _, factory in IMPLEMENTATIONS], ids=[name for name, _ in IMPLEMENTATIONS]
)
def clock(request: pytest.FixtureRequest) -> Clock:
    factory: Callable[[], Clock] = request.param
    return factory()


def test_now_ns_is_an_int_and_non_decreasing(clock: Clock) -> None:
    first = clock.now_ns()
    second = clock.now_ns()
    assert isinstance(first, int)
    assert second >= first


async def test_sleep_zero_returns_immediately(clock: Clock) -> None:
    await asyncio.wait_for(clock.sleep(0), timeout=1.0)


async def test_sleep_until_a_past_deadline_returns_immediately(clock: Clock) -> None:
    await asyncio.wait_for(clock.sleep_until(clock.now_ns() - 1), timeout=1.0)


async def test_sleep_until_waits_for_the_deadline(clock: Clock) -> None:
    deadline = clock.now_ns() + 20_000_000
    done = False

    async def waiter() -> None:
        nonlocal done
        await clock.sleep_until(deadline)
        done = True

    task = asyncio.create_task(waiter())
    if isinstance(clock, FakeClock):
        await clock.settle()
        assert done is False
        clock.advance(10)
        await clock.settle()
        assert done is False
        clock.advance(10)
        await clock.settle()
    else:
        await asyncio.wait_for(task, timeout=2.0)
    assert done is True
    assert clock.now_ns() >= deadline - 1_000_000
    await task


async def test_sleep_waits_for_the_duration(clock: Clock) -> None:
    start = clock.now_ns()
    if isinstance(clock, FakeClock):
        task = asyncio.create_task(clock.sleep(0.02))
        await clock.settle()
        assert task.done() is False
        clock.advance(19)
        await clock.settle()
        assert task.done() is False
        clock.advance(1)
        await clock.settle()
        await asyncio.wait_for(task, timeout=1.0)
    else:
        await asyncio.wait_for(clock.sleep(0.02), timeout=2.0)
    assert clock.now_ns() - start >= 20_000_000 - 1_000_000


def test_fake_clock_advance_moves_time_exactly() -> None:
    clock = FakeClock()
    assert clock.advance(1500) == 0
    assert clock.now_ns() == 1_500_000_000
