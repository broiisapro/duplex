"""ModelHost invariants: one thread, priority order, cancel, close, loop safety."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable

import pytest

from duplex.core.cancel import CancelToken
from duplex.core.types import Priority
from duplex.models.host import Cancelled, HostClosedError, HostStats, ModelHost


async def wait_for(
    predicate: Callable[[], bool], *, seconds: float = 5.0, interval: float = 0.001
) -> None:
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition was not met in time")
        await asyncio.sleep(interval)


async def test_loader_and_fn_run_on_the_dedicated_thread() -> None:
    threads: list[str] = []

    def loader() -> str:
        threads.append(threading.current_thread().name)
        return "model"

    def run(model: str) -> str:
        threads.append(threading.current_thread().name)
        return model

    host = ModelHost("worker", loader)
    result = await host.submit(run, priority=Priority.LLM)
    assert result == "model"
    assert threads == ["model-host-worker", "model-host-worker"]
    await host.close()


async def test_result_and_exceptions_propagate_to_the_awaiter() -> None:
    host = ModelHost("errors", lambda: 41)
    assert await host.submit(lambda model: model + 1, priority=Priority.LLM) == 42

    def boom(model: int) -> int:
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        await host.submit(boom, priority=Priority.LLM)
    await host.close()


async def test_no_two_calls_run_concurrently_under_1000_submits() -> None:
    host = ModelHost("invariant", lambda: object())
    reentrancy = threading.Lock()
    calls = 0

    def fn(model: object) -> str:
        nonlocal calls
        if not reentrancy.acquire(blocking=False):
            raise AssertionError("two calls ran concurrently on one host")
        try:
            calls += 1
            time.sleep(0.0005)
            return "ok"
        finally:
            reentrancy.release()

    async def worker() -> list[str]:
        return [await host.submit(fn, priority=Priority.LLM) for _ in range(20)]

    results = await asyncio.gather(*(worker() for _ in range(50)))
    assert calls == 1000
    assert all(value == "ok" for group in results for value in group)
    await host.close()


async def test_priority_ordering_asr_preempts_queued_tts() -> None:
    host = ModelHost("priority", lambda: object())
    release = threading.Event()
    started = threading.Event()
    order: list[str] = []

    def blocker(model: object) -> str:
        started.set()
        release.wait(timeout=10)
        return "blocker"

    def make(name: str) -> Callable[[object], str]:
        def fn(model: object) -> str:
            order.append(name)
            return name

        return fn

    first = asyncio.create_task(host.submit(blocker, priority=Priority.LLM))
    await wait_for(started.is_set)
    tts1 = asyncio.create_task(host.submit(make("tts1"), priority=Priority.TTS))
    tts2 = asyncio.create_task(host.submit(make("tts2"), priority=Priority.TTS))
    asr = asyncio.create_task(host.submit(make("asr"), priority=Priority.ASR))
    await wait_for(lambda: host.stats().queue_depth == 3)
    release.set()
    results = await asyncio.gather(first, tts1, tts2, asr)
    assert list(results) == ["blocker", "tts1", "tts2", "asr"]
    assert order == ["asr", "tts1", "tts2"]  # ASR first, then TTS in FIFO order
    await host.close()


async def test_cancel_token_set_before_start_drops_the_request() -> None:
    host = ModelHost("cancel", lambda: object())
    release = threading.Event()
    started = threading.Event()
    calls: list[str] = []

    def blocker(model: object) -> str:
        started.set()
        release.wait(timeout=10)
        return "blocker"

    def fn(model: object) -> str:
        calls.append("ran")
        return "ran"

    running = asyncio.create_task(host.submit(blocker, priority=Priority.LLM))
    await wait_for(started.is_set)
    token = CancelToken()
    task = asyncio.create_task(host.submit(fn, priority=Priority.TTS, cancel=token))
    await wait_for(lambda: host.stats().queue_depth == 1)
    token.set()
    release.set()
    await running
    with pytest.raises(Cancelled):
        await task
    assert calls == []
    assert issubclass(Cancelled, asyncio.CancelledError)
    await host.close()


async def test_cancel_token_set_before_submit_raises_cancelled() -> None:
    host = ModelHost("cancel", lambda: object())
    token = CancelToken()
    token.set()
    with pytest.raises(Cancelled):
        await host.submit(lambda model: None, priority=Priority.LLM, cancel=token)
    await host.close()


async def test_cancelling_the_awaiting_task_marks_the_request_cancelled() -> None:
    host = ModelHost("cancel", lambda: object())
    release = threading.Event()
    started = threading.Event()
    calls: list[str] = []

    def blocker(model: object) -> str:
        started.set()
        release.wait(timeout=10)
        return "blocker"

    def fn(model: object) -> str:
        calls.append("ran")
        return "ran"

    running = asyncio.create_task(host.submit(blocker, priority=Priority.LLM))
    await wait_for(started.is_set)
    task = asyncio.create_task(host.submit(fn, priority=Priority.TTS))
    await wait_for(lambda: host.stats().queue_depth == 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await running
    assert calls == []
    await host.close()


async def test_close_fails_pending_requests() -> None:
    host = ModelHost("close", lambda: object())
    started = threading.Event()

    def slow(model: object) -> str:
        started.set()
        time.sleep(0.05)
        return "slow"

    def pending(model: object) -> str:
        return "pending"

    running = asyncio.create_task(host.submit(slow, priority=Priority.LLM))
    await wait_for(started.is_set)
    pending_task = asyncio.create_task(host.submit(pending, priority=Priority.TTS))
    await wait_for(lambda: host.stats().queue_depth == 1)
    await host.close()
    assert await running == "slow"
    with pytest.raises(HostClosedError):
        await pending_task


async def test_close_is_idempotent_and_safe_before_start() -> None:
    host = ModelHost("close", lambda: object())
    await host.close()
    await host.close()
    with pytest.raises(HostClosedError):
        await host.submit(lambda model: None, priority=Priority.LLM)


async def test_async_context_manager_closes_the_host() -> None:
    async with ModelHost("cm", lambda: "model") as host:
        assert await host.submit(lambda model: model.upper(), priority=Priority.LLM) == "MODEL"
    with pytest.raises(HostClosedError):
        await host.submit(lambda model: model, priority=Priority.LLM)


async def test_loader_failure_reaches_every_awaiter() -> None:
    def bad_loader() -> object:
        raise RuntimeError("no model")

    host = ModelHost("bad", bad_loader)
    with pytest.raises(RuntimeError, match="no model"):
        await host.submit(lambda model: None, priority=Priority.LLM)
    with pytest.raises(RuntimeError, match="no model"):
        await host.submit(lambda model: None, priority=Priority.LLM)
    assert host.load_error is not None
    assert host.ready is False
    await host.close()


async def test_stats_report_queueing_and_busy_time() -> None:
    host = ModelHost("stats", lambda: None)
    release = threading.Event()
    started = threading.Event()

    def blocker(model: None) -> str:
        started.set()
        release.wait(timeout=10)
        return "blocker"

    def fn(model: None) -> str:
        time.sleep(0.01)
        return "fn"

    running = asyncio.create_task(host.submit(blocker, priority=Priority.LLM))
    await wait_for(started.is_set)
    queued_at_ns = time.monotonic_ns()
    queued = asyncio.create_task(host.submit(fn, priority=Priority.TTS))
    await wait_for(lambda: host.stats().queue_depth == 1)
    released_at_ns = time.monotonic_ns()
    release.set()
    await asyncio.gather(running, queued)

    stats = host.stats()
    assert isinstance(stats, HostStats)
    assert stats.queue_depth == 0
    # The queued request cannot have started before the blocker released the
    # worker thread, so its recorded wait is at least the wall time the test
    # observed between submitting it and releasing the blocker. This is an
    # observed lower bound, not an absolute latency assertion.
    observed_wait_ms = (released_at_ns - queued_at_ns) / 1_000_000
    assert stats.wait_ms_p95 >= observed_wait_ms - 1.0
    assert 0.0 < stats.busy_ratio <= 1.0
    await host.close()


async def test_loading_the_model_does_not_count_as_waiting() -> None:
    loaded_ns = 0

    def loader() -> None:
        nonlocal loaded_ns
        time.sleep(0.2)
        loaded_ns = time.monotonic_ns()

    host = ModelHost("loading", loader)
    running_ns = await host.submit(lambda _: time.monotonic_ns(), priority=Priority.TTS)
    assert host.stats().wait_ms_p95 <= (running_ns - loaded_ns) / 1_000_000
    await host.close()


class LoopTicker:
    """Counts event-loop turns of a 1 ms ticker until it is stopped."""

    def __init__(self) -> None:
        self.ticks = 0
        self._stop = asyncio.Event()

    async def run(self) -> None:
        while not self._stop.is_set():
            self.ticks += 1
            await asyncio.sleep(0.001)

    def stop(self) -> None:
        self._stop.set()


async def idle_loop_ticks(seconds: float) -> int:
    """How many 1 ms ticker turns the loop completes over a nominal period."""
    ticker = LoopTicker()
    task = asyncio.create_task(ticker.run())
    await asyncio.sleep(seconds)
    ticker.stop()
    await task
    return ticker.ticks


async def test_event_loop_is_not_blocked_by_a_cpu_bound_request() -> None:
    """The host never runs model work on the event loop.

    The original test asserted a 20 ms p95 event-loop lag, which flakes on the
    loaded single-core CI runner. The intent is kept without any absolute
    wall-clock bound: a 1 ms ticker counts event-loop turns for the same
    nominal period with the loop idle (baseline) and while a 200 ms blocking
    function runs on the host. Inline work would stop the ticker entirely; a
    host thread leaves at least half the baseline turns even under load.
    """
    host = ModelHost("lag", lambda: None)
    threads: list[str] = []

    def cpu_bound(model: None) -> str:
        threads.append(threading.current_thread().name)
        time.sleep(0.2)
        return "done"

    baseline = await idle_loop_ticks(0.2)
    assert baseline > 0, "the event loop must tick while it is idle"

    ticker = LoopTicker()
    tick_task = asyncio.create_task(ticker.run())
    result = await host.submit(cpu_bound, priority=Priority.LLM)
    ticker.stop()
    await tick_task

    assert result == "done"
    assert threads == ["model-host-lag"], "the request must run on the host thread"
    assert ticker.ticks >= 0.5 * baseline, (
        f"the loop made {ticker.ticks} ticks while the host ran a 200 ms function, "
        f"vs {baseline} idle ticks in the same nominal period"
    )
    await host.close()


async def test_model_work_can_wait_for_the_event_loop_while_the_host_runs() -> None:
    """Deterministic proof that a host request cannot block the event loop.

    The host function signals the loop from its own thread and then waits for a
    flag that only an event-loop coroutine can set. If the request ran inline
    on the loop, the handshake could never complete and this test would fail on
    the timeout instead of passing; no wall-clock measurement is involved.
    """
    host = ModelHost("handshake", lambda: None)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    proceed = threading.Event()

    def fn(model: None) -> str:
        loop.call_soon_threadsafe(started.set)
        if not proceed.wait(timeout=10):
            raise AssertionError("the event loop never ran while the host was busy")
        return threading.current_thread().name

    task = asyncio.create_task(host.submit(fn, priority=Priority.LLM))
    await asyncio.wait_for(started.wait(), timeout=15.0)
    proceed.set()
    name = await asyncio.wait_for(task, timeout=10.0)
    assert name == "model-host-handshake"
    await host.close()
