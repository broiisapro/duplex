"""The last messages of a call are sent before the connection is closed."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from duplex.core.events import ServerEvent


class Line:
    """Sends like a real connection: it takes a moment, and drops what comes after close."""

    def __init__(self, harness: Any, *, dead: bool = False, broken: bool = False) -> None:
        self.dead, self.broken = dead, broken
        self.sent: list[str] = []
        self.closed_at_ns: int | None = None
        self._clock = harness.clock
        self._close = harness.transport.close
        harness.transport.send_event = self.send
        harness.transport.close = self.close

    async def send(self, event: ServerEvent) -> None:
        if self.broken:
            raise RuntimeError("the connection broke")
        if self.dead:
            await asyncio.Event().wait()
        await self._clock.sleep(0.005)
        if self.closed_at_ns is not None:
            return
        self.sent.append(event.type)

    async def close(self) -> None:
        self.closed_at_ns = self._clock.now_ns()
        await self._close()


async def test_the_caller_is_told_that_the_call_is_over(make_harness: Callable[..., Any]) -> None:
    harness = make_harness()
    line = Line(harness)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.close()
    assert line.closed_at_ns is not None
    assert line.sent[-1] == "session.end"


async def test_everything_said_at_an_emergency_arrives(make_harness: Callable[..., Any]) -> None:
    """The agent ends this call itself."""
    harness = make_harness(transcripts=["I have chest pain and can't breathe."])
    line = Line(harness)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(45, 0)
    assert harness.task is not None
    await harness.run_until(harness.task.done, max_steps=2000)
    assert line.sent[-1] == "session.end"
    assert "guardrail" in line.sent


@pytest.mark.parametrize("dead", [True, False], ids=["hangs", "fails"])
async def test_a_broken_connection_does_not_keep_the_call_open(
    make_harness: Callable[..., Any], dead: bool
) -> None:
    harness = make_harness()
    line = Line(harness, dead=dead, broken=not dead)
    task = asyncio.create_task(harness.session.run())
    for _ in range(50):
        await asyncio.sleep(0)
    asked_at_ns = harness.clock.now_ns()
    await harness.session.close()
    for _ in range(100):
        for _ in range(40):
            await asyncio.sleep(0)
        if task.done():
            break
        harness.clock.advance(20)
    assert task.done()
    await asyncio.gather(task, return_exceptions=True)
    assert line.closed_at_ns is not None
    assert line.closed_at_ns - asked_at_ns <= 220_000_000
