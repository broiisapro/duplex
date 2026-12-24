"""Which rooms count as phone calls, and that the caller's number isn't in them."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from typing import Any

import pytest

from duplex.core.clock import FakeClock
from duplex.server.phone import _rule, phone_host
from duplex.server.session_manager import SessionManager


class FakeLiveKit:
    def __init__(self, rooms: list[str]) -> None:
        self.rooms = rooms
        self.deleted: list[str] = []

    async def open_rooms(self) -> list[str]:
        return [room for room in self.rooms if room not in self.deleted]

    async def delete(self, room: str) -> None:
        self.deleted.append(room)


@pytest.mark.parametrize(
    ("room", "session_id"),
    [
        ("sip-_clinic_XtVTWLsyYUCn", "XtVTWLsyYUCn"),
        ("sip-_+15145550123_XtVTWLsyYUCn", None),  # named after the caller: not our rule
        ("duplex-0a1b2c3d4e5f", None),
        ("pub-0a1b2c3d4e5f", None),
    ],
)
async def test_the_agent_joins_phone_rooms_only(
    make_manager: Callable[..., SessionManager],
    clock: FakeClock,
    recorder: Any,
    room: str,
    session_id: str | None,
) -> None:
    livekit = FakeLiveKit([room])
    manager = make_manager()
    said: list[str] = []
    task = asyncio.create_task(phone_host(manager, livekit, clock, say=said.append).run())

    async def pass_seconds(count: int) -> None:
        for _ in range(count):
            clock.advance(1000)
            for _ in range(20):
                await clock.settle()

    await pass_seconds(300)  # and nothing cuts a phone call off
    joined = [(item.room, item.identity) for item in recorder.assignments]
    if session_id is None:
        assert joined == []
    else:
        assert joined == [(room, f"agent-{session_id}")]
        assert manager.stats().active == 1
        await recorder.sessions[0].close("transport_closed")
        await pass_seconds(2)
        assert livekit.deleted == [room]  # this hangs up the phone
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    await manager.aclose()


def test_the_rule_keeps_the_callers_number_out() -> None:
    rule = _rule("ST_1")
    assert rule.hide_phone_number
    assert rule.rule.WhichOneof("rule") == "dispatch_rule_callee"
    assert rule.rule.dispatch_rule_callee.randomize
