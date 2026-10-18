"""Cooperative cancellation shared between asyncio tasks and model threads.

A :class:`CancelToken` is a one-shot flag. An asyncio task of a turn owns one,
awaits it (or polls :attr:`CancelToken.is_set`) to learn that the turn was
interrupted; a ``ModelHost`` worker thread polls ``is_set`` between tokens or
audio chunks and returns early. Because the flag is a single boolean guarded by
a lock, ``set()`` is safe from any thread and from the event loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading


def _wake(waiter: asyncio.Future[None]) -> None:
    if not waiter.done():
        waiter.set_result(None)


class CancelToken:
    """One-shot cancellation flag usable across threads and the event loop.

    Semantics:

    * ``set()`` is idempotent and safe to call from any thread, the event loop
      included.
    * ``is_set`` is a cheap, thread-safe read: worker threads poll it between
      tokens/chunks.
    * ``wait()`` is an async method: it returns immediately if the token is
      already set, otherwise it suspends until ``set()`` is called (from any
      thread) or the awaiting task is cancelled. Cancelling a waiter never
      poisons the token; later waiters and ``set()`` keep working.
    """

    __slots__ = ("_is_set", "_lock", "_waiters")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._is_set = False
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []

    def set(self) -> None:
        """Mark the token set and wake every waiter. Idempotent."""
        with self._lock:
            if self._is_set:
                return
            self._is_set = True
            waiters = self._waiters
            self._waiters = []
        for loop, waiter in waiters:
            # RuntimeError: the loop was closed between registration and set();
            # no coroutine can be waiting on it any more.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_wake, waiter)

    @property
    def is_set(self) -> bool:
        """Whether ``set()`` has been called."""
        return self._is_set

    async def wait(self) -> None:
        """Suspend until the token is set (or this task is cancelled)."""
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[None] = loop.create_future()
        with self._lock:
            if self._is_set:
                return
            self._waiters.append((loop, waiter))
        try:
            await waiter
        finally:
            with self._lock:
                self._waiters = [item for item in self._waiters if item[1] is not waiter]
