"""Answers callers who are already waiting in a LiveKit room.

Callers of the public demo and phone callers get their room without this
server, so it has to look for them: every second it asks LiveKit which rooms
exist and joins the new ones of its kind, each one once.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import Callable
from types import TracebackType
from typing import Final, Protocol, Self

import httpx
from livekit import api

from duplex.core.clock import Clock
from duplex.server.session_manager import CapacityError, SessionManager
from duplex.server.tokens import LiveKitCredentials

__all__ = ["LiveKitRooms", "RoomHost", "Rooms", "describe"]

LOOK_EVERY_S: Final = 1.0
#: LiveKit's client has no limit of its own that works.
ANSWER_S = 5.0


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


class RoomHost:
    """Joins every new room that matches ``room_pattern`` until it is cancelled.

    The pattern's first group is the session id. ``call_s`` ends a call after
    that time. ``name`` starts every line it says.
    """

    def __init__(
        self,
        manager: SessionManager,
        rooms: Rooms,
        clock: Clock,
        *,
        name: str,
        room_pattern: re.Pattern[str],
        call_s: float | None,
        say: Callable[[str], None],
    ) -> None:
        self._manager = manager
        self._rooms = rooms
        self._clock = clock
        self._name = name
        self._pattern = room_pattern
        self._call_s = call_s
        self._say = say
        #: Rooms that had their call. A token could open one again.
        self._answered: set[str] = set()
        #: Set while LiveKit answers.
        self.connected = asyncio.Event()
        #: What was said last about each part, so that trouble is one line.
        self._last: dict[str, str] = {}

    async def run(self) -> None:
        async with asyncio.TaskGroup() as group:
            while True:
                await self._look_for_rooms(group)
                await self._clock.sleep(LOOK_EVERY_S)

    def report(self, part: str, state: str, line: str) -> None:
        """Say ``line`` if ``part`` wasn't in this state already."""
        if self._last.get(part) != state:
            self._last[part] = state
            self._say(f"{self._name}: {line}")

    async def _look_for_rooms(self, group: asyncio.TaskGroup) -> None:
        try:
            names = await self._rooms.open_rooms()
        except Exception as error:
            self.connected.clear()
            self.report(
                "livekit", "down", f"LiveKit doesn't answer, trying again ({describe(error)})"
            )
            return
        first = "livekit" not in self._last
        self.report("livekit", "up", "connected to LiveKit" if first else "LiveKit is back")
        self.connected.set()
        for name in names:
            match = self._pattern.fullmatch(name)
            if match and name not in self._answered:
                self._answered.add(name)
                group.create_task(self._answer(name, match[1]), name=f"duplex-host-{match[1]}")

    async def _answer(self, room: str, session_id: str) -> None:
        """One call, from joining its room to closing it."""
        try:
            await self._manager.join(room, session_id)
        except CapacityError:
            self._answered.discard(room)  # its turn comes when a place is free
            return
        except Exception as error:
            self._answered.discard(room)
            self.report(room, "failed", f"could not join {room} ({describe(error)})")
            return
        self._say(f"{self._name}: call {session_id} started")
        waits = [asyncio.create_task(self._manager.wait_ended(session_id))]
        if self._call_s is not None:
            waits.append(asyncio.create_task(self._cut(session_id, self._call_s)))
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for wait in waits:
                wait.cancel()
            # The session goes first: it still talks to the room while it closes.
            await self._manager.close_session(session_id, "host_stopped")
            # Whoever is still in the room would only hear silence.
            with contextlib.suppress(Exception):
                await self._rooms.delete(room)
            self._say(f"{self._name}: call {session_id} ended")
            await self._call_over(session_id)

    async def _call_over(self, session_id: str) -> None:
        """Called when a call has ended and its room is gone."""

    async def _cut(self, session_id: str, after_s: float) -> None:
        await self._clock.sleep(after_s)
        await self._manager.close_session(session_id, "time_limit")


def describe(error: Exception) -> str:
    """The error without addresses or headers."""
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code}"
    return type(error).__name__
