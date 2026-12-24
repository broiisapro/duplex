"""The host of the public demo: this computer answers the public calls.

It only makes outgoing connections. Every second it asks LiveKit for new
``pub-*`` rooms and joins them, every 30 seconds it tells the Worker that it is
online, and after three minutes it ends a call. The Worker (``infra/worker``)
hands out the tokens, applies the limits, and ends calls itself if this process
can't.

There is no heartbeat while LiveKit can't be reached: the page would say "Live
now" although nobody could be answered.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import Final

import httpx

from duplex.core.clock import Clock
from duplex.server.room_host import RoomHost, Rooms, describe
from duplex.server.session_manager import SessionManager

__all__ = ["CALLS_AT_ONCE", "PublicHost", "worker_heartbeat"]

CALLS_AT_ONCE: Final = 2
CALL_S: Final = 180.0
BEAT_EVERY_S: Final = 30.0
#: The Worker's room names; anything else in the project is left alone.
_PUBLIC_ROOM: Final = re.compile(r"pub-([0-9a-f]{12})")


def worker_heartbeat(
    client: httpx.AsyncClient, worker_url: str, secret: str
) -> Callable[[], Awaitable[None]]:
    """One heartbeat to the Worker; raises when it isn't accepted."""

    async def beat() -> None:
        response = await client.post(
            f"{worker_url.rstrip('/')}/heartbeat", headers={"authorization": f"Bearer {secret}"}
        )
        response.raise_for_status()

    return beat


class PublicHost(RoomHost):
    """Answers public calls until it is cancelled."""

    def __init__(
        self,
        manager: SessionManager,
        rooms: Rooms,
        beat: Callable[[], Awaitable[None]],
        clock: Clock,
        *,
        say: Callable[[str], None],
    ) -> None:
        super().__init__(
            manager, rooms, clock, name="host", room_pattern=_PUBLIC_ROOM, call_s=CALL_S, say=say
        )
        self._beat = beat

    async def run(self) -> None:
        async with asyncio.TaskGroup() as group:
            group.create_task(self._send_heartbeats(), name="duplex-host-heartbeat")
            await super().run()

    async def _send_heartbeats(self) -> None:
        while True:
            await self.connected.wait()
            try:
                await self._beat()
            except Exception as error:
                self.report(
                    "heartbeat", "failed", f"heartbeat failed, trying again ({describe(error)})"
                )
            else:
                self.report("heartbeat", "ok", "heartbeat OK")
            await self._clock.sleep(BEAT_EVERY_S)
