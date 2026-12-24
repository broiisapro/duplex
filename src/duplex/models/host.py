"""``ModelHost``: one OS thread per model, one priority queue, asyncio at the edge.

All MLX calls go through a host (PRD section 5, "Model host"): a single
dedicated OS thread owns the model, so no two threads ever call into the same
MLX model concurrently. The event loop stays free — it only enqueues requests
and awaits their futures; the worker resolves futures with
``loop.call_soon_threadsafe``.

Frozen semantics:

* priority order is ``ASR > LLM > TTS`` (``duplex.core.types.Priority``),
  FIFO within one priority;
* a request whose ``cancel`` token is set before it starts is dropped without
  running and the awaiter gets :class:`Cancelled` (an
  ``asyncio.CancelledError`` subclass);
* cancelling the awaiting task marks its request cancelled, and the worker
  skips it if it has not started;
* exceptions raised by ``fn`` (or by the loader) propagate to the awaiting
  coroutine;
* ``close()`` stops the worker and fails every pending request;
* ``fn`` receives the model and may poll ``cancel.is_set`` between tokens or
  audio chunks to stop cooperatively.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

from duplex.core.cancel import CancelToken
from duplex.core.types import Priority

__all__ = ["Cancelled", "HostClosedError", "HostStats", "ModelHost"]

_logger = logging.getLogger("duplex.models.host")

#: Rolling window of completed requests kept for :meth:`ModelHost.stats`.
_WINDOW_SIZE = 256
#: How long ``close()`` waits for the worker thread before giving up (seconds).
_CLOSE_JOIN_TIMEOUT_S = 5.0


class Cancelled(asyncio.CancelledError):
    """A request was dropped because its cancel token was set before it started."""


class HostClosedError(RuntimeError):
    """The host is closed: no new requests are accepted and pending ones fail."""


@dataclass(frozen=True, slots=True)
class HostStats:
    """A snapshot of host load over the rolling window of recent requests.

    ``queue_depth`` is the number of requests waiting right now; ``wait_ms_p95``
    is the 95th percentile of enqueue-to-start waits in the window (ms), without
    the time the model took to load; and
    ``busy_ratio`` is the fraction of window wall-time the worker spent running
    requests (0.0 when the window is empty).
    """

    queue_depth: int
    wait_ms_p95: float
    busy_ratio: float


@dataclass(slots=True)
class _Request[U]:
    fn: Callable[[Any], U]
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[U]
    cancel: CancelToken | None
    enqueued_ns: int
    cancelled: threading.Event


@dataclass(frozen=True, slots=True)
class _Sample:
    started_ns: int
    finished_ns: int
    wait_ns: int


class _Stop:
    """Queue sentinel that asks the worker thread to exit."""


_STOP = _Stop()


def _set_result_if_pending(future: asyncio.Future[Any], value: Any) -> None:
    if not future.done():
        future.set_result(value)


def _set_exception_if_pending(future: asyncio.Future[Any], exception: BaseException) -> None:
    if not future.done():
        future.set_exception(exception)


class _StatsWindow:
    """Thread-safe rolling window of recent request timings."""

    def __init__(self, maxlen: int = _WINDOW_SIZE) -> None:
        self._lock = threading.Lock()
        self._samples: deque[_Sample] = deque(maxlen=maxlen)

    def record(self, sample: _Sample) -> None:
        with self._lock:
            self._samples.append(sample)

    def snapshot(self) -> tuple[float, float]:
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return 0.0, 0.0
        waits = sorted(sample.wait_ns for sample in samples)
        index = max(0, math.ceil(0.95 * len(waits)) - 1)
        wait_ms_p95 = waits[index] / 1_000_000
        span_ns = samples[-1].finished_ns - samples[0].started_ns
        busy_ns = sum(sample.finished_ns - sample.started_ns for sample in samples)
        busy_ratio = min(1.0, busy_ns / span_ns) if span_ns > 0 else 0.0
        return wait_ms_p95, busy_ratio


class ModelHost[T]:
    """One model on one thread, fed by an asyncio-friendly priority queue.

    ``ModelHost(name, loader)`` is lazy: the worker thread starts on the first
    :meth:`submit` (or an explicit :meth:`start`), runs ``loader()`` on that
    thread, and then serves requests one at a time. Use it as an async context
    manager to guarantee :meth:`close`.
    """

    def __init__(self, name: str, loader: Callable[[], T]) -> None:
        self.name = name
        self._loader = loader
        self._queue: queue.PriorityQueue[tuple[int, int, _Request[Any] | _Stop]] = (
            queue.PriorityQueue()
        )
        self._sequence = itertools.count()
        self._start_lock = threading.Lock()
        #: Serializes enqueueing against close(), so no request can slip in
        #: after the worker's stop sentinel.
        self._enqueue_lock = threading.Lock()
        self._started = False
        self._closed = False
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._ready_ns = 0
        self._model: T | None = None
        self._load_error: BaseException | None = None
        self._stats = _StatsWindow()

    # -- lifecycle -----------------------------------------------------------

    @property
    def started(self) -> bool:
        """Whether the worker thread has been started."""
        return self._started

    @property
    def ready(self) -> bool:
        """Whether the model finished loading successfully."""
        return self._ready.is_set() and self._load_error is None

    @property
    def load_error(self) -> BaseException | None:
        """The loader's exception, if it failed."""
        return self._load_error

    def start(self) -> None:
        """Start the worker thread (idempotent); the loader runs on it."""
        with self._start_lock:
            if self._started:
                return
            if self._closed:
                msg = f"model host {self.name!r} is closed"
                raise HostClosedError(msg)
            self._started = True
            self._thread = threading.Thread(
                target=self._run,
                name=f"model-host-{self.name}",
                daemon=True,
            )
            self._thread.start()

    def _ensure_open(self) -> None:
        # Read through a call: the flag can change from another thread, so
        # static analysis must not elide either check.
        if self._closed:
            msg = f"model host {self.name!r} is closed"
            raise HostClosedError(msg)

    async def close(self) -> None:
        """Stop the worker and fail every pending request; idempotent.

        A request already running is waited for up to a few seconds; requests
        still queued fail with :class:`HostClosedError`.
        """
        with self._enqueue_lock:
            if self._closed:
                return
            self._closed = True
            if self._started:
                self._queue.put((0, next(self._sequence), _STOP))
        thread = self._thread
        if thread is not None:
            await asyncio.to_thread(thread.join, _CLOSE_JOIN_TIMEOUT_S)
        self._drain_pending(HostClosedError(f"model host {self.name!r} closed"))

    async def __aenter__(self) -> Self:
        self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    # -- requests ------------------------------------------------------------

    async def submit[U](
        self,
        fn: Callable[[T], U],
        *,
        priority: Priority,
        cancel: CancelToken | None = None,
    ) -> U:
        """Run ``fn(model)`` on the host thread and return its result.

        Raises :class:`Cancelled` if ``cancel`` is set before the request
        starts, :class:`HostClosedError` after :meth:`close`, and re-raises
        whatever ``fn`` raises.
        """
        self._ensure_open()
        self.start()
        if self._load_error is not None:
            raise self._load_error
        if cancel is not None and cancel.is_set:
            msg = f"model host {self.name!r}: request cancelled before submit"
            raise Cancelled(msg)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[U] = loop.create_future()
        request: _Request[U] = _Request(
            fn=fn,
            loop=loop,
            future=future,
            cancel=cancel,
            enqueued_ns=time.monotonic_ns(),
            cancelled=threading.Event(),
        )
        with self._enqueue_lock:
            self._ensure_open()
            self._queue.put((-int(priority), next(self._sequence), request))
        try:
            return await future
        except asyncio.CancelledError:
            # The awaiting task was cancelled: mark the request so the worker
            # skips it if it has not started yet.
            request.cancelled.set()
            raise

    def stats(self) -> HostStats:
        """Queue depth, wait p95 and busy ratio over the rolling window."""
        wait_ms_p95, busy_ratio = self._stats.snapshot()
        return HostStats(
            queue_depth=self._queue.qsize(),
            wait_ms_p95=wait_ms_p95,
            busy_ratio=busy_ratio,
        )

    # -- worker thread -------------------------------------------------------

    def _run(self) -> None:
        try:
            model = self._loader()
        except BaseException as exc:  # must reach every waiter
            self._load_error = exc
            self._ready.set()
            _logger.error("model host %r failed to load: %r", self.name, exc)
            self._serve_failures(exc)
            return
        self._model = model
        self._ready_ns = time.monotonic_ns()
        self._ready.set()
        while True:
            item = self._queue.get()
            _, _, request = item
            if isinstance(request, _Stop):
                return
            if self._closed:
                self._fail(request, HostClosedError(f"model host {self.name!r} closed"))
                continue
            if request.future.cancelled() or request.cancelled.is_set():
                continue
            if request.cancel is not None and request.cancel.is_set:
                self._fail(request, Cancelled(f"model host {self.name!r}: request cancelled"))
                continue
            self._execute(request, model)

    def _serve_failures(self, exc: BaseException) -> None:
        """After a loader failure, keep failing requests until the sentinel."""
        while True:
            item = self._queue.get()
            _, _, request = item
            if isinstance(request, _Stop):
                return
            self._fail(request, exc)

    def _execute(self, request: _Request[Any], model: T) -> None:
        started_ns = time.monotonic_ns()
        try:
            result = request.fn(model)
        except BaseException as exc:  # propagate everything to the awaiter
            self._settle(request, exception=exc)
        else:
            self._settle(request, result=result)
        finished_ns = time.monotonic_ns()
        self._stats.record(
            _Sample(
                started_ns=started_ns,
                finished_ns=finished_ns,
                wait_ns=started_ns - max(request.enqueued_ns, self._ready_ns),
            )
        )

    def _fail(self, request: _Request[Any], exc: BaseException) -> None:
        self._settle(request, exception=exc)

    def _settle(
        self,
        request: _Request[Any],
        *,
        result: Any = None,
        exception: BaseException | None = None,
    ) -> None:
        if request.future.cancelled():
            return
        try:
            if exception is not None:
                request.loop.call_soon_threadsafe(
                    _set_exception_if_pending, request.future, exception
                )
            else:
                request.loop.call_soon_threadsafe(_set_result_if_pending, request.future, result)
        except RuntimeError:
            _logger.debug("model host %r: event loop closed; result dropped", self.name)

    def _drain_pending(self, exc: BaseException) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            _, _, request = item
            if isinstance(request, _Stop):
                continue
            self._fail(request, exc)
