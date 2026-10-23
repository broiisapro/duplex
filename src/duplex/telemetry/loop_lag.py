"""Event-loop lag sampling (PRD risk 2, escalation trigger ``p99 > 20 ms``).

The monitor schedules a wake-up every ``interval_ms`` on the session's
:class:`~duplex.core.clock.Clock` and records how late the loop delivered it.
On a live process that lateness is exactly the time the loop spent blocked
(synchronous model work, GC, a burst of frames); in tests a
:class:`~duplex.core.clock.FakeClock` makes it deterministic.

The sample window is a bounded deque (the last ``window`` samples, 100 s at
the default 100 ms interval).  Percentiles are nearest-rank over that window,
so ``p99`` with fewer than 100 samples is the maximum, which is the honest
answer for a short window.

When a ``meter`` is supplied (or the process has configured a global
``MeterProvider``), every sample is recorded on the ``duplex.loop_lag_ms``
histogram.  With no meter the OTel API records into a no-op meter, so the
monitor costs the same and exports nothing.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections import deque
from dataclasses import dataclass

from opentelemetry import metrics
from opentelemetry.metrics import Meter

from duplex.core.clock import Clock

__all__ = ["LoopLagMonitor", "LoopLagStats"]

_MS = 1_000_000

#: Name of the OTel histogram every sample is recorded on.
HISTOGRAM_NAME = "duplex.loop_lag_ms"


@dataclass(frozen=True, slots=True)
class LoopLagStats:
    """Rolling loop-lag summary in milliseconds over the last ``window`` samples."""

    n: int
    p50_ms: float
    p99_ms: float
    max_ms: float

    def as_dict(self) -> dict[str, float | int]:
        """The shape ``/api/health`` embeds (``{"n", "p50", "p99", "max"}``)."""
        return {"n": self.n, "p50": self.p50_ms, "p99": self.p99_ms, "max": self.max_ms}


class LoopLagMonitor:
    """Sample how late the event loop wakes up, every ``interval_ms``.

    ``start()`` creates one background task; ``stop()`` cancels it and awaits
    its completion, so a stopped monitor leaves nothing on the loop.  The
    monitor tolerates a clock that jumps: after a long block it skips the
    missed ticks (one sample per observed wake, not a burst).
    """

    def __init__(
        self,
        clock: Clock,
        *,
        interval_ms: float = 100.0,
        window: int = 1_000,
        meter: Meter | None = None,
    ) -> None:
        if interval_ms <= 0:
            msg = f"interval_ms must be positive (got {interval_ms})"
            raise ValueError(msg)
        if window <= 0:
            msg = f"window must be positive (got {window})"
            raise ValueError(msg)
        self._clock = clock
        self._interval_ns = max(1, round(interval_ms * _MS))
        self._interval_ms = self._interval_ns / _MS
        self._samples: deque[float] = deque(maxlen=window)
        self._task: asyncio.Task[None] | None = None
        self._histogram = (
            meter if meter is not None else metrics.get_meter("duplex.telemetry")
        ).create_histogram(
            HISTOGRAM_NAME,
            unit="ms",
            description="Event-loop wake-up lateness in milliseconds (PRD risk 2).",
        )

    @property
    def running(self) -> bool:
        """True while the background sampling task is alive."""
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        """Start sampling (idempotent)."""
        if self.running:
            return
        self._task = asyncio.create_task(self._run(), name="duplex-loop-lag")

    async def stop(self) -> None:
        """Stop sampling and await the task; safe to call repeatedly."""
        task = self._task
        self._task = None
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def __aenter__(self) -> LoopLagMonitor:
        self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    def stats(self) -> LoopLagStats:
        """Percentiles over the current window; zeros before the first sample."""
        samples = sorted(self._samples)
        if not samples:
            return LoopLagStats(n=0, p50_ms=0.0, p99_ms=0.0, max_ms=0.0)
        return LoopLagStats(
            n=len(samples),
            p50_ms=_percentile(samples, 0.50),
            p99_ms=_percentile(samples, 0.99),
            max_ms=samples[-1],
        )

    def samples_ms(self) -> list[float]:
        """The raw window, oldest first (used by tests and the eval harness)."""
        return list(self._samples)

    async def _run(self) -> None:
        deadline = self._clock.now_ns()
        while True:
            deadline += self._interval_ns
            await self._clock.sleep_until(deadline)
            now = self._clock.now_ns()
            lateness_ms = max(0.0, (now - deadline) / _MS)
            self._record(lateness_ms)
            if now > deadline:
                # The loop was blocked for more than one interval: skip the
                # ticks we missed rather than emitting a burst of samples.
                deadline = now

    def _record(self, lateness_ms: float) -> None:
        self._samples.append(lateness_ms)
        self._histogram.record(lateness_ms, {"interval_ms": self._interval_ms})


def _percentile(sorted_samples: list[float], fraction: float) -> float:
    """Nearest-rank percentile (the same convention as the model host)."""
    index = max(0, math.ceil(fraction * len(sorted_samples)) - 1)
    return sorted_samples[min(index, len(sorted_samples) - 1)]
