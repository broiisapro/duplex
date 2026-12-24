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
import contextlib
import re
from collections.abc import Awaitable, Callable
from types import TracebackType
from typing import Final, Protocol, Self

import httpx
from livekit import api

from duplex.core.clock import Clock
from duplex.server.session_manager import CapacityError, SessionManager
from duplex.server.tokens import LiveKitCredentials

__all__ = ["CALLS_AT_ONCE", "LiveKitRooms", "PublicHost", "Rooms", "worker_heartbeat"]

CALLS_AT_ONCE: Final = 2
CALL_S: Final = 180.0
LOOK_EVERY_S: Final = 1.0
BEAT_EVERY_S: Final = 30.0
#: LiveKit's client has no limit of its own that works.
ANSWER_S = 5.0
#: The Worker's room names; anything else in the project is left alone.
_PUBLIC_ROOM: Final = re.compile(r"pub-[0-9a-f]{12}")


class Rooms(Protocol):
    """What the host needs from LiveKit."""

    async def open_rooms(self) -> list[str]: ...
    async def delete(self, room: str) -> None: ...


class LiveKitRooms:
    """The rooms of a LiveKit project, through its server API."""

    def __init__(self, credentials: LiveKitCredentials) -> None:
        self._api = api.LiveKitAPI(
            credentials.url, credentials.api_key, credentials.api_secret, failover=False
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self._api.aclose()

    async def open_rooms(self) -> list[str]:
        async with asyncio.timeout(ANSWER_S):
            answer = await self._api.room.list_rooms(api.ListRoomsRequest())
        return [room.name for room in answer.rooms]

    async def delete(self, room: str) -> None:
        try:
            async with asyncio.timeout(ANSWER_S):
                await self._api.room.delete_room(api.DeleteRoomRequest(room=room))
        except api.TwirpError as error:
            if error.code != api.TwirpErrorCode.NOT_FOUND:
                raise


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


class PublicHost:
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
        self._manager = manager
        self._rooms = rooms
        self._beat = beat
        self._clock = clock
        self._say = say
        #: Rooms that had their call. A token could open one again.
        self._answered: set[str] = set()
        self._connected = asyncio.Event()
        #: What was said last about each part, so that trouble is one line.
        self._last: dict[str, str] = {}

    async def run(self) -> None:
        async with asyncio.TaskGroup() as group:
            group.create_task(self._send_heartbeats(), name="duplex-host-heartbeat")
            while True:
                await self._look_for_rooms(group)
                await self._clock.sleep(LOOK_EVERY_S)

    def _report(self, part: str, state: str, line: str | None) -> None:
        """Say ``line`` if ``part`` wasn't in this state already."""
        if self._last.get(part) != state:
            self._last[part] = state
            if line is not None:
                self._say(f"host: {line}")

    async def _look_for_rooms(self, group: asyncio.TaskGroup) -> None:
        try:
            names = await self._rooms.open_rooms()
        except Exception as error:
            self._connected.clear()
            self._report(
                "livekit", "down", f"LiveKit doesn't answer, trying again ({_describe(error)})"
            )
            return
        first = "livekit" not in self._last
        self._report("livekit", "up", "connected to LiveKit" if first else "LiveKit is back")
        self._connected.set()
        for name in names:
            if _PUBLIC_ROOM.fullmatch(name) and name not in self._answered:
                self._answered.add(name)
                group.create_task(self._answer(name), name=f"duplex-host-{name}")

    async def _answer(self, room: str) -> None:
        """One call, from joining its room to closing it."""
        try:
            session_id = await self._manager.join(room)
        except CapacityError:
            self._answered.discard(room)  # its turn comes when a place is free
            return
        except Exception as error:
            self._answered.discard(room)
            self._report(room, "failed", f"could not join {room} ({_describe(error)})")
            return
        self._say(f"host: call {session_id} started")
        ended = asyncio.create_task(self._manager.wait_ended(session_id))
        limit = asyncio.create_task(self._cut(session_id))
        try:
            await asyncio.wait({ended, limit}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            ended.cancel()
            limit.cancel()
            # The session goes first: it still talks to the room while it closes.
            await self._manager.close_session(session_id, "host_stopped")
            # Whoever is still in the room would only hear silence.
            with contextlib.suppress(Exception):
                await self._rooms.delete(room)
            self._say(f"host: call {session_id} ended")

    async def _cut(self, session_id: str) -> None:
        await self._clock.sleep(CALL_S)
        await self._manager.close_session(session_id, "time_limit")

    async def _send_heartbeats(self) -> None:
        while True:
            await self._connected.wait()
            try:
                await self._beat()
            except Exception as error:
                self._report(
                    "heartbeat", "failed", f"heartbeat failed, trying again ({_describe(error)})"
                )
            else:
                self._report("heartbeat", "ok", "heartbeat OK")
            await self._clock.sleep(BEAT_EVERY_S)


def _describe(error: Exception) -> str:
    """The error without addresses or headers."""
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code}"
    return type(error).__name__
