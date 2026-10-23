"""Runtime snapshot: shape, units, model-host stats and the live lag monitor."""

from __future__ import annotations

from duplex.core.clock import FakeClock
from duplex.models.host import HostStats, ModelHost
from duplex.telemetry.loop_lag import LoopLagMonitor, LoopLagStats
from duplex.telemetry.runtime_stats import process_rss_mb, snapshot


class FakeHost:
    def __init__(self, stats: HostStats) -> None:
        self._stats = stats

    def stats(self) -> HostStats:
        return self._stats


def test_snapshot_has_the_documented_shape_and_values() -> None:
    host = FakeHost(HostStats(queue_depth=3, wait_ms_p95=12.5, busy_ratio=0.75))
    result = snapshot(
        loop_lag=LoopLagStats(n=4, p50_ms=1.0, p99_ms=9.0, max_ms=9.0),
        model_hosts={"llm": host},
        open_sessions=2,
    )

    assert set(result) == {"loop_lag_ms", "rss_mb", "open_sessions", "modelhost"}
    assert result["loop_lag_ms"] == {"p50": 1.0, "p99": 9.0, "max": 9.0}
    assert result["open_sessions"] == 2
    assert result["modelhost"] == {
        "llm": {"queue_depth": 3, "wait_ms_p95": 12.5, "busy_ratio": 0.75}
    }
    assert result["rss_mb"] > 0


def test_snapshot_defaults_are_cheap_and_empty() -> None:
    result = snapshot()
    assert result["loop_lag_ms"] == {"p50": 0.0, "p99": 0.0, "max": 0.0}
    assert result["open_sessions"] == 0
    assert result["modelhost"] == {}
    assert isinstance(result["rss_mb"], float)


def test_open_sessions_may_be_a_callable() -> None:
    sessions = [object(), object(), object()]
    assert snapshot(open_sessions=lambda: len(sessions))["open_sessions"] == 3


def test_process_rss_is_positive_megabytes() -> None:
    rss = process_rss_mb()
    assert rss > 1.0
    assert rss < 1_000_000.0


async def test_real_model_host_is_read_without_starting_its_thread() -> None:
    host = ModelHost("llm", lambda: object())
    result = snapshot(model_hosts={"llm": host})
    assert result["modelhost"]["llm"] == {
        "queue_depth": 0,
        "wait_ms_p95": 0.0,
        "busy_ratio": 0.0,
    }


async def test_live_loop_lag_monitor_is_read() -> None:
    clock = FakeClock()
    monitor = LoopLagMonitor(clock, interval_ms=100)
    monitor.start()
    await clock.settle()
    clock.advance(130)
    await clock.settle()

    result = snapshot(loop_lag=monitor)
    assert result["loop_lag_ms"]["max"] == 30.0
    await monitor.stop()


def test_model_hosts_are_reported_once_each_even_with_several_entries() -> None:
    hosts = {
        "asr": FakeHost(HostStats(queue_depth=1, wait_ms_p95=2.0, busy_ratio=0.1)),
        "tts": FakeHost(HostStats(queue_depth=0, wait_ms_p95=0.0, busy_ratio=0.0)),
    }
    result = snapshot(model_hosts=hosts)
    assert set(result["modelhost"]) == {"asr", "tts"}
    assert result["modelhost"]["asr"]["queue_depth"] == 1
