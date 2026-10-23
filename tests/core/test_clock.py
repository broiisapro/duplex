"""Clock contract: FakeClock determinism and MonotonicClock's monotonic source."""

from __future__ import annotations

import asyncio
import time

import pytest

from duplex.core.clock import FakeClock, MonotonicClock


def test_fake_clock_starts_at_zero_and_advances_without_real_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``advance`` never reads the wall clock or sleeps (decision K32)."""
    clock = FakeClock()
    assert clock.now_ns() == 0
    assert clock.now_ms == 0.0

    def wall_clock(*_args: object, **_kwargs: object) -> int:
        raise AssertionError("FakeClock must never read the wall clock")

    monkeypatch.setattr(time, "monotonic", wall_clock)
    monkeypatch.setattr(time, "monotonic_ns", wall_clock)
    assert clock.advance(100) == 0
    assert clock.now_ns() == 100_000_000
    assert clock.now_ms == 100.0


def test_fake_clock_can_start_at_a_given_ns() -> None:
    clock = FakeClock(start_ns=5_000_000_000)
    assert clock.now_ms == 5000.0


async def test_advance_wakes_sleepers_in_deadline_order() -> None:
    clock = FakeClock()
    log: list[tuple[str, int]] = []

    async def sleeper(name: str, ms: float) -> None:
        await clock.sleep(ms / 1000)
        log.append((name, clock.now_ns()))

    async with asyncio.TaskGroup() as group:
        group.create_task(sleeper("b", 20))
        group.create_task(sleeper("a", 10))
        group.create_task(sleeper("c", 30))
        await clock.settle()
        assert log == []
        clock.advance(10)
        await clock.settle()
        assert log == [("a", 10_000_000)]
        clock.advance(10)
        await clock.settle()
        assert log == [("a", 10_000_000), ("b", 20_000_000)]
        clock.advance(10)
        await clock.settle()
        assert log == [("a", 10_000_000), ("b", 20_000_000), ("c", 30_000_000)]


async def test_equal_deadlines_wake_in_registration_order() -> None:
    clock = FakeClock()
    log: list[str] = []

    async def sleeper(name: str) -> None:
        await clock.sleep(0.01)
        log.append(name)

    async with asyncio.TaskGroup() as group:
        for name in ("x", "y", "z"):
            group.create_task(sleeper(name))
        await clock.settle()
        clock.advance(10)
        await clock.settle()
    assert log == ["x", "y", "z"]


async def test_nested_sleeps_advance_step_by_step() -> None:
    clock = FakeClock()
    wake_times: list[int] = []

    async def worker() -> None:
        await clock.sleep(0.01)
        await clock.sleep(0.02)
        wake_times.append(clock.now_ns())

    task = asyncio.create_task(worker())
    await clock.settle()
    assert clock.pending_sleepers == 1
    clock.advance(5)
    await clock.settle()
    assert wake_times == []
    clock.advance(5)
    await clock.settle()
    assert wake_times == []
    assert clock.pending_sleepers == 1
    clock.advance(20)
    await clock.settle()
    assert wake_times == [30_000_000]
    await task


async def test_many_concurrent_sleepers_wake_in_deadline_order() -> None:
    clock = FakeClock()
    log: list[int] = []
    deadlines = [(index * 37) % 200 + 1 for index in range(64)]

    async def sleeper(ms: int) -> None:
        await clock.sleep(ms / 1000)
        log.append(ms)

    async with asyncio.TaskGroup() as group:
        for ms in deadlines:
            group.create_task(sleeper(ms))
        await clock.settle()
        for _ in range(25):
            clock.advance(10)
            await clock.settle()
    assert log == sorted(deadlines)


async def test_advance_returns_the_number_of_sleepers_woken() -> None:
    clock = FakeClock()
    tasks = [asyncio.create_task(clock.sleep(ms / 1000)) for ms in (5, 10, 30)]
    await clock.settle()
    assert clock.advance(10) == 2
    await clock.settle()
    assert clock.advance(0) == 0
    assert clock.advance(20) == 1
    await asyncio.gather(*tasks)


async def test_sleep_until_in_the_past_returns_without_suspending() -> None:
    clock = FakeClock()
    clock.advance(100)
    await asyncio.wait_for(clock.sleep_until(50_000_000), timeout=0.5)
    await asyncio.wait_for(clock.sleep(-1), timeout=0.5)
    await asyncio.wait_for(clock.sleep(0), timeout=0.5)
    assert clock.now_ns() == 100_000_000
    assert clock.pending_sleepers == 0


async def test_settle_lets_a_new_task_reach_its_first_sleep() -> None:
    clock = FakeClock()
    reached = False

    async def worker() -> None:
        nonlocal reached
        reached = True
        await clock.sleep(1.0)

    task = asyncio.create_task(worker())
    await clock.settle()
    assert reached is True
    assert clock.pending_sleepers == 1
    clock.advance(1000)
    await clock.settle()
    await task


async def test_advancing_an_hour_resolves_the_sleeper_without_waiting() -> None:
    """``advance`` is synchronous: an hour passes before it returns (K32).

    No wall-clock measurement: the sleeper leaves the clock's own queue inside
    ``advance``, so nothing can be waiting for real time to pass.
    """
    clock = FakeClock()
    task = asyncio.create_task(clock.sleep(3600.0))
    await clock.settle()
    assert clock.pending_sleepers == 1
    clock.advance(3_600_000)
    assert clock.pending_sleepers == 0
    assert clock.now_ms == 3_600_000.0
    await clock.settle()
    await task


def test_monotonic_clock_uses_monotonic_ns_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "monotonic_ns", lambda: 123_456_789)
    monkeypatch.setattr(time, "time", lambda: 1.0)
    assert MonotonicClock().now_ns() == 123_456_789


async def test_monotonic_clock_past_deadlines_and_zero_sleeps_return_immediately() -> None:
    clock = MonotonicClock()
    await asyncio.wait_for(clock.sleep_until(clock.now_ns() - 1), timeout=0.5)
    await asyncio.wait_for(clock.sleep(0), timeout=0.5)


async def test_monotonic_clock_sleep_actually_sleeps() -> None:
    clock = MonotonicClock()
    start = clock.now_ns()
    await clock.sleep(0.02)
    assert clock.now_ns() - start >= 15_000_000
