"""The single clock abstraction: real monotonic time in production, manual in tests.

Frozen semantics for endpointing and playback timing (architecture-draft
section 3, item 2): decisions are pure functions of the clock's ``now_ns()``
and the inputs the component receives. Nothing in a session reads
``time.time()``; production code takes a :class:`MonotonicClock` and tests take
a :class:`FakeClock`, so the same code path is exercised without real waiting.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import time
from typing import Protocol

__all__ = ["Clock", "FakeClock", "MonotonicClock"]


class Clock(Protocol):
    """A monotonic nanosecond clock that can also sleep on itself."""

    def now_ns(self) -> int:
        """Nanoseconds on a monotonic clock. Never wall-clock time."""
        ...

    async def sleep(self, seconds: float) -> None:
        """Suspend for ``seconds`` (non-positive values return immediately)."""
        ...

    async def sleep_until(self, t_ns: int) -> None:
        """Suspend until ``now_ns() >= t_ns`` (already-past values return immediately)."""
        ...


class MonotonicClock:
    """Real time from ``time.monotonic_ns()``; sleeps on the running event loop."""

    def now_ns(self) -> int:
        return time.monotonic_ns()

    async def sleep(self, seconds: float) -> None:
        if seconds > 0:
            await asyncio.sleep(seconds)

    async def sleep_until(self, t_ns: int) -> None:
        delay_ns = t_ns - self.now_ns()
        if delay_ns > 0:
            await asyncio.sleep(delay_ns / 1_000_000_000)


class FakeClock:
    """A deterministic clock: time moves only when a test calls :meth:`advance`.

    Semantics:

    * ``now_ns()`` returns the last value set by :meth:`advance` (0 initially).
    * ``sleep``/``sleep_until`` with a deadline at or before ``now_ns()``
      return without ever suspending; a later deadline registers the sleeper.
    * :meth:`advance` moves time to ``now + ms`` milliseconds and resolves
      every sleeper whose deadline falls inside that window, in deadline order
      (registration order for equal deadlines). Resolution happens before
      ``advance`` returns; the woken tasks then run on the event loop.
    * :meth:`settle` yields to the loop until every task woken by the last
      ``advance`` has actually run up to its next true suspension point.

    Driving asyncio tasks from a test:

    .. code-block:: python

        clock = FakeClock()
        task = asyncio.create_task(worker(clock))   # worker awaits clock.sleep(...)
        await clock.settle()                        # let worker reach its first sleep
        clock.advance(20)                           # wake sleepers due within 20 ms
        await clock.settle()                        # let the woken tasks run
        clock.advance(30)                           # nested sleeps behave the same
        await clock.settle()
        await task

    No real time passes in ``sleep``/``advance``/``settle`` and no result
    depends on wall-clock or scheduler luck: wake order is deadline order and
    each ``settle`` runs only the work the last ``advance`` made due.
    """

    def __init__(self, start_ns: int = 0) -> None:
        self._now_ns = start_ns
        self._sequence = itertools.count()
        self._sleepers: list[tuple[int, int, asyncio.Future[None]]] = []
        self._unsettled = 0
        #: Set whenever no woken task is mid-step; cleared when one is.
        self._idle = asyncio.Event()
        self._idle.set()

    def now_ns(self) -> int:
        return self._now_ns

    @property
    def now_ms(self) -> float:
        """``now_ns()`` in milliseconds, for assertion ergonomics."""
        return self._now_ns / 1_000_000

    @property
    def pending_sleepers(self) -> int:
        """How many ``sleep`` calls are still suspended."""
        return len(self._sleepers)

    async def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        await self.sleep_until(self._now_ns + round(seconds * 1_000_000_000))

    async def sleep_until(self, t_ns: int) -> None:
        if t_ns <= self._now_ns:
            return
        waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        heapq.heappush(self._sleepers, (t_ns, next(self._sequence), waiter))
        await waiter

    def advance(self, ms: float = 0) -> int:
        """Advance ``ms`` milliseconds; return the number of sleepers woken.

        Every sleeper with a deadline inside the advanced window is resolved
        synchronously, in deadline order, before this returns. The clock is
        left at exactly ``now + ms``.
        """
        target = self._now_ns + round(ms * 1_000_000)
        woken = 0
        while self._sleepers and self._sleepers[0][0] <= target:
            deadline, _, waiter = heapq.heappop(self._sleepers)
            if deadline > self._now_ns:
                self._now_ns = deadline
            if not waiter.done():
                if self._unsettled == 0:
                    self._idle.clear()
                self._unsettled += 1
                waiter.add_done_callback(self._on_waiter_resumed)
                waiter.set_result(None)
                woken += 1
        if target > self._now_ns:
            self._now_ns = target
        return woken

    async def settle(self) -> None:
        """Yield until every task woken by the last ``advance`` has taken a step.

        Also performs one yield when nothing is pending, so freshly created
        tasks can run up to their first suspension point.
        """
        await asyncio.sleep(0)
        if not self._idle.is_set():
            await self._idle.wait()

    def _on_waiter_resumed(self, waiter: asyncio.Future[None]) -> None:
        # Registered after the awaiting Task's own wake-up callback, so by the
        # time this runs the task has already resumed and stepped once.
        self._unsettled -= 1
        if self._unsettled == 0:
            self._idle.set()
