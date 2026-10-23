"""Event-loop lag sampling on a fake clock: deterministic, no wall-clock bounds.

Every lateness value here comes from the injected clock, never from a real
sleep.  The "blocked loop" case simulates a synchronous block by advancing the
fake clock from another task that was scheduled on the same clock, which is
exactly what a blocked loop does to the monitor in production.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

from duplex.core.clock import FakeClock
from duplex.telemetry.loop_lag import HISTOGRAM_NAME, LoopLagMonitor, LoopLagStats

MS = 1_000_000


def lag_tasks() -> list[asyncio.Task[Any]]:
    return [task for task in asyncio.all_tasks() if task.get_name() == "duplex-loop-lag"]


async def take_samples(monitor: LoopLagMonitor, clock: FakeClock, extras: list[float]) -> None:
    for extra in extras:
        clock.advance(10 + extra)
        await clock.settle()


async def test_on_time_wakes_record_zero_lateness() -> None:
    clock = FakeClock()
    monitor = LoopLagMonitor(clock, interval_ms=100)
    monitor.start()
    await clock.settle()
    assert monitor.running

    clock.advance(100)
    await clock.settle()
    clock.advance(100)
    await clock.settle()

    stats = monitor.stats()
    assert stats.n == 2
    assert stats.p50_ms == 0.0
    assert stats.p99_ms == 0.0
    assert stats.max_ms == 0.0
    await monitor.stop()
    assert not monitor.running


async def test_late_wake_records_the_lateness_on_the_clock() -> None:
    clock = FakeClock()
    monitor = LoopLagMonitor(clock, interval_ms=100)
    monitor.start()
    await clock.settle()

    clock.advance(100)  # on time
    await clock.settle()
    clock.advance(175)  # the loop was 75 ms late for the 200 ms wake-up
    await clock.settle()

    assert monitor.samples_ms() == [0.0, 75.0]
    stats = monitor.stats()
    assert stats.n == 2
    assert stats.p50_ms == 0.0
    assert stats.p99_ms == 75.0
    assert stats.max_ms == 75.0
    await monitor.stop()


async def test_artificially_blocked_loop_is_measured_deterministically() -> None:
    clock = FakeClock()
    monitor = LoopLagMonitor(clock, interval_ms=100)
    monitor.start()
    await clock.settle()

    async def blocking_job() -> None:
        await clock.sleep_until(50 * MS)
        # A synchronous block of 60 ms: no await, the fake clock moves forward.
        clock.advance(60)

    job = asyncio.create_task(blocking_job())
    await clock.settle()
    clock.advance(50)
    await clock.settle()
    # The job's synchronous 60 ms block moved the fake clock to 110 ms, so the
    # monitor's 100 ms deadline was missed by 10 ms.
    assert clock.now_ns() == 110 * MS

    stats = monitor.stats()
    assert stats.n == 1
    assert stats.p50_ms == pytest.approx(10.0)
    assert stats.max_ms == pytest.approx(10.0)
    await job
    await monitor.stop()


async def test_window_keeps_only_the_most_recent_samples() -> None:
    clock = FakeClock()
    monitor = LoopLagMonitor(clock, interval_ms=10, window=3)
    monitor.start()
    await clock.settle()
    await take_samples(monitor, clock, [0, 1, 2, 3, 4])

    assert monitor.samples_ms() == [2.0, 3.0, 4.0]
    stats = monitor.stats()
    assert stats.n == 3
    assert stats.max_ms == 4.0
    await monitor.stop()


async def test_p99_is_the_max_when_the_window_is_small() -> None:
    clock = FakeClock()
    monitor = LoopLagMonitor(clock, interval_ms=10)
    monitor.start()
    await clock.settle()
    await take_samples(monitor, clock, list(range(10)))

    stats = monitor.stats()
    assert stats.n == 10
    assert stats.p50_ms == 4.0
    assert stats.p99_ms == 9.0
    assert stats.max_ms == 9.0
    await monitor.stop()


async def test_start_is_idempotent_and_stop_leaves_no_task() -> None:
    clock = FakeClock()
    monitor = LoopLagMonitor(clock, interval_ms=100)
    monitor.start()
    await clock.settle()
    monitor.start()
    await clock.settle()
    assert len(lag_tasks()) == 1

    await monitor.stop()
    assert lag_tasks() == []
    assert not monitor.running

    await monitor.stop()  # idempotent
    await monitor.stop()


async def test_stop_before_start_is_a_no_op() -> None:
    monitor = LoopLagMonitor(FakeClock())
    await monitor.stop()
    assert monitor.stats() == LoopLagStats(n=0, p50_ms=0.0, p99_ms=0.0, max_ms=0.0)


async def test_async_context_manager_starts_and_stops() -> None:
    clock = FakeClock()
    async with LoopLagMonitor(clock, interval_ms=100) as monitor:
        await clock.settle()
        assert monitor.running
    assert len(lag_tasks()) == 0


def test_interval_and_window_must_be_positive() -> None:
    with pytest.raises(ValueError, match="interval_ms"):
        LoopLagMonitor(FakeClock(), interval_ms=0)
    with pytest.raises(ValueError, match="window"):
        LoopLagMonitor(FakeClock(), window=0)


def _metrics_by_name(reader: InMemoryMetricReader) -> dict[str, Any]:
    data = reader.get_metrics_data()
    found: dict[str, Any] = {}
    if data is None:
        return found
    for resource_metrics in data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                found[metric.name] = metric
    return found


async def test_samples_are_exported_on_the_loop_lag_histogram() -> None:
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    clock = FakeClock()
    monitor = LoopLagMonitor(clock, interval_ms=100, meter=provider.get_meter("test"))
    monitor.start()
    await clock.settle()
    clock.advance(100)
    await clock.settle()
    clock.advance(150)
    await clock.settle()
    await monitor.stop()

    metric = _metrics_by_name(reader)[HISTOGRAM_NAME]
    points = metric.data.data_points
    assert sum(point.count for point in points) == 2
    assert sum(point.sum for point in points) == pytest.approx(50.0)
    provider.shutdown()


def test_stats_as_dict_matches_the_health_shape() -> None:
    assert LoopLagStats(n=2, p50_ms=1.0, p99_ms=9.0, max_ms=9.0).as_dict() == {
        "n": 2,
        "p50": 1.0,
        "p99": 9.0,
        "max": 9.0,
    }
