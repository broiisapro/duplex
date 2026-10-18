"""ModelHost invariants: one thread, priority order, cancel, close, loop safety."""

from __future__ import annotations

import asyncio
import math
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
    queued = asyncio.create_task(host.submit(fn, priority=Priority.TTS))
    await wait_for(lambda: host.stats().queue_depth == 1)
    await asyncio.sleep(0.05)
    release.set()
    await asyncio.gather(running, queued)

    stats = host.stats()
    assert isinstance(stats, HostStats)
    assert stats.queue_depth == 0
    assert stats.wait_ms_p95 >= 20.0
    assert 0.0 < stats.busy_ratio <= 1.0
    await host.close()


async def test_event_loop_is_not_blocked_by_a_cpu_bound_request() -> None:
    host = ModelHost("lag", lambda: None)
    loop = asyncio.get_running_loop()
    lags: list[float] = []
    stop = asyncio.Event()

    async def probe() -> None:
        while not stop.is_set():
            start = loop.time()
            await asyncio.sleep(0.005)
            lags.append(max(0.0, loop.time() - start - 0.005))

    def cpu_bound(model: None) -> str:
        time.sleep(0.2)
        return "done"

    probe_task = asyncio.create_task(probe())
    await asyncio.sleep(0.02)
    result = await host.submit(cpu_bound, priority=Priority.LLM)
    assert result == "done"
    stop.set()
    await probe_task

    lags.sort()
    index = max(0, math.ceil(0.95 * len(lags)) - 1)
    assert lags, "the probe must have taken samples"
    assert lags[index] <= 0.020, f"event loop lag p95 {lags[index] * 1000:.1f} ms > 20 ms"
    await host.close()
