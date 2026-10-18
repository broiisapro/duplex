"""CancelToken: idempotence, cross-thread set, waiter cancellation safety."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from duplex.core.cancel import CancelToken


def test_starts_unset() -> None:
    assert CancelToken().is_set is False


async def test_wait_returns_immediately_when_already_set() -> None:
    token = CancelToken()
    token.set()
    await asyncio.wait_for(token.wait(), timeout=0.5)


async def test_set_from_another_thread_wakes_the_waiter() -> None:
    token = CancelToken()

    def setter() -> None:
        time.sleep(0.05)
        token.set()

    thread = threading.Thread(target=setter)
    thread.start()
    try:
        await asyncio.wait_for(token.wait(), timeout=5.0)
    finally:
        thread.join()
    assert token.is_set


async def test_set_is_idempotent_and_wakes_many_waiters() -> None:
    token = CancelToken()
    waiters = [asyncio.create_task(token.wait()) for _ in range(8)]
    await asyncio.sleep(0)
    token.set()
    token.set()
    await asyncio.wait_for(asyncio.gather(*waiters), timeout=5.0)
    assert all(task.done() and not task.cancelled() for task in waiters)


async def test_a_waiter_registered_after_set_returns_immediately() -> None:
    token = CancelToken()
    token.set()
    done = False

    async def late() -> None:
        nonlocal done
        await token.wait()
        done = True

    task = asyncio.create_task(late())
    await asyncio.wait_for(task, timeout=0.5)
    assert done


async def test_cancelling_a_waiter_does_not_poison_the_token() -> None:
    token = CancelToken()
    task = asyncio.create_task(token.wait())
    await asyncio.sleep(0)  # let the task register its waiter
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    token.set()  # must not raise, and the registry must be clean
    await asyncio.wait_for(token.wait(), timeout=0.5)
    assert token.is_set


async def test_set_after_loop_closes_does_not_raise() -> None:
    """A token may outlive the loop that once awaited it (e.g. after teardown)."""
    token = CancelToken()
    loop = asyncio.new_event_loop()
    waiter = loop.create_future()
    token._waiters.append((loop, waiter))
    loop.close()
    token.set()  # must swallow the closed-loop RuntimeError
    assert token.is_set
