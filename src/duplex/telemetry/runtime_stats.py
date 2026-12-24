"""Runtime statistics for the health endpoint and the eval harness (PRD section 8).

``snapshot()`` is a pure read: it does not create tasks, does not touch a model
thread and returns a plain dict ready to embed in ``GET /api/health``.  The
agent server decides when to call it.

``rss_mb`` comes from :func:`resource.getrusage`, which reports the process's
peak resident set size (bytes on macOS, kilobytes on Linux) -- no extra
dependency, and the peak is the number that matters for the memory escalation
budget.  Model-host numbers are whatever :meth:`ModelHost.stats` reports for
its rolling window.
"""

from __future__ import annotations

import asyncio
import os
import resource
import sys
from collections.abc import Callable, Mapping
from typing import Protocol, TypedDict

from duplex.models.host import HostStats
from duplex.telemetry.loop_lag import LoopLagMonitor, LoopLagStats

__all__ = [
    "ModelHostSnapshot",
    "RuntimeSnapshot",
    "open_file_count",
    "process_rss_mb",
    "snapshot",
    "task_count",
]


class LoopLagSnapshot(TypedDict):
    """Rolling loop-lag percentiles in milliseconds."""

    p50: float
    p99: float
    max: float


class ModelHostSnapshot(TypedDict):
    """One model host's rolling stats."""

    queue_depth: int
    wait_ms_p95: float
    busy_ratio: float


class RuntimeSnapshot(TypedDict):
    """The whole snapshot: loop lag, memory, open files, tasks, sessions and model hosts."""

    loop_lag_ms: LoopLagSnapshot
    rss_mb: float
    open_files: int
    tasks: int
    open_sessions: int
    modelhost: dict[str, ModelHostSnapshot]


class SupportsStats(Protocol):
    """Anything with a ``ModelHost.stats()``-shaped method (a host or a double)."""

    def stats(self) -> HostStats: ...


def process_rss_mb() -> float:
    """The process's peak resident set size in MB (``ru_maxrss``)."""
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        rss /= 1024 * 1024
    else:
        rss /= 1024
    return round(rss, 1)


def open_file_count() -> int:
    """How many files, sockets and pipes the process has open now."""
    return len(os.listdir("/dev/fd")) - 1  # listing the folder opens it


def task_count() -> int:
    """How many asyncio tasks of the running loop haven't finished (0 without one)."""
    try:
        return len(asyncio.all_tasks())
    except RuntimeError:
        return 0


def snapshot(
    *,
    loop_lag: LoopLagMonitor | LoopLagStats | None = None,
    model_hosts: Mapping[str, SupportsStats] | None = None,
    open_sessions: int | Callable[[], int] = 0,
) -> RuntimeSnapshot:
    """Collect one snapshot; every argument is optional so health stays cheap.

    ``open_sessions`` may be an int or a zero-argument callable (so the server
    can pass ``lambda: len(manager.sessions)`` without importing anything
    here).  ``loop_lag`` takes the live monitor or an already-taken
    :class:`~duplex.telemetry.loop_lag.LoopLagStats`.
    """
    stats = _lag_stats(loop_lag)
    sessions = open_sessions() if callable(open_sessions) else open_sessions
    hosts: dict[str, ModelHostSnapshot] = {}
    for name, host in (model_hosts or {}).items():
        host_stats = host.stats()
        hosts[name] = {
            "queue_depth": host_stats.queue_depth,
            "wait_ms_p95": host_stats.wait_ms_p95,
            "busy_ratio": host_stats.busy_ratio,
        }
    return {
        "loop_lag_ms": {"p50": stats.p50_ms, "p99": stats.p99_ms, "max": stats.max_ms},
        "rss_mb": process_rss_mb(),
        "open_files": open_file_count(),
        "tasks": task_count(),
        "open_sessions": int(sessions),
        "modelhost": hosts,
    }


def _lag_stats(loop_lag: LoopLagMonitor | LoopLagStats | None) -> LoopLagStats:
    if loop_lag is None:
        return LoopLagStats(n=0, p50_ms=0.0, p99_ms=0.0, max_ms=0.0)
    if isinstance(loop_lag, LoopLagMonitor):
        return loop_lag.stats()
    return loop_lag
