"""The host of the public demo: this computer answers the public calls.

It only makes outgoing connections. Every second it asks LiveKit for new
``pub-*`` rooms and joins them, every 30 seconds it tells the Worker that it is
online, and after three minutes it ends a call. The Worker (``infra/worker``)
hands out the tokens, applies the limits, and ends calls itself if this process
can't. It hears from here when a call is over, so that the line is free at once,
and when this process stops.

There is no heartbeat while LiveKit can't be reached: the page would say "Live
now" although nobody could be answered.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import Callable
from typing import Final, Protocol

import httpx

from duplex.core.clock import Clock
from duplex.server.room_host import RoomHost, Rooms, describe
from duplex.server.session_manager import SessionManager

__all__ = ["CALLS_AT_ONCE", "HttpWorker", "PublicHost", "Worker"]

CALLS_AT_ONCE: Final = 2
#: The Worker cuts a call after 180 s, counted from when its room was made. This
#: comes first, because only from here the caller is told why.
CALL_S: Final = 175.0
BEAT_EVERY_S: Final = 30.0
#: The Worker's room names; anything else in the project is left alone.
_PUBLIC_ROOM: Final = re.compile(r"pub-([0-9a-f]{12})")


class Worker(Protocol):
    """What the Worker is told. Each raises when the Worker doesn't accept it."""

    async def beat(self) -> None: ...
    async def call_over(self, session_id: str) -> None: ...
    async def goodbye(self) -> None: ...


class HttpWorker:
    """The real Worker, at its address."""

    def __init__(self, client: httpx.AsyncClient, url: str, secret: str) -> None:
        self._client = client
        self._url = f"{url.rstrip('/')}/heartbeat"
        self._headers = {"authorization": f"Bearer {secret}"}

    async def beat(self) -> None:
        await self._post(None)

    async def call_over(self, session_id: str) -> None:
        await self._post({"ended": session_id})

    async def goodbye(self) -> None:
        await self._post({"live": False})

    async def _post(self, body: dict[str, object] | None) -> None:
        response = await self._client.post(self._url, headers=self._headers, json=body)
        response.raise_for_status()


class PublicHost(RoomHost):
    """Answers public calls until it is cancelled."""

    def __init__(
        self,
        manager: SessionManager,
        rooms: Rooms,
        worker: Worker,
        clock: Clock,
        *,
        say: Callable[[str], None],
    ) -> None:
        super().__init__(
            manager, rooms, clock, name="host", room_pattern=_PUBLIC_ROOM, call_s=CALL_S, say=say
        )
        self._worker = worker

    async def run(self) -> None:
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(self._send_heartbeats(), name="duplex-host-heartbeat")
                await super().run()
        finally:
            # Without it the page says "Live now" for up to 90 s more.
            with contextlib.suppress(Exception):
                await self._worker.goodbye()

    async def _call_over(self, session_id: str) -> None:
        # If this fails, the Worker finds out by itself, only later.
        with contextlib.suppress(Exception):
            await self._worker.call_over(session_id)

    async def _send_heartbeats(self) -> None:
        while True:
            await self.connected.wait()
            try:
                await self._worker.beat()
            except Exception as error:
                self.report(
                    "heartbeat", "failed", f"heartbeat failed, trying again ({describe(error)})"
                )
            else:
                self.report("heartbeat", "ok", "heartbeat OK")
            await self._clock.sleep(BEAT_EVERY_S)
