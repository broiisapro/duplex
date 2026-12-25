"""The public demo's host: joining rooms, heartbeats, lost connections and the cut."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from duplex.core.clock import FakeClock
from duplex.server.public_host import HttpWorker, PublicHost
from duplex.server.room_host import LiveKitRooms
from duplex.server.session_manager import SessionManager
from duplex.server.tokens import LiveKitCredentials


class FakeLiveKit:
    """The rooms of a LiveKit project, as the host sees them."""

    def __init__(self) -> None:
        self.rooms: list[str] = []
        self.deleted: list[str] = []
        self.up = True
        #: Running sessions, and how many there were each time a room was deleted.
        self.active: Callable[[], int] = lambda: 0
        self.active_at_delete: list[int] = []

    async def open_rooms(self) -> list[str]:
        if not self.up:
            raise ConnectionError("no route")
        return list(self.rooms)

    async def delete(self, room: str) -> None:
        if not self.up:
            raise ConnectionError("no route")
        self.active_at_delete.append(self.active())
        self.deleted.append(room)
        if room in self.rooms:
            self.rooms.remove(room)


class FakeWorker:
    """Counts heartbeats and hears about calls, or refuses both."""

    def __init__(self) -> None:
        self.beats = 0
        self.over: list[str] = []
        self.goodbyes = 0
        self.up = True

    async def call_over(self, session_id: str) -> None:
        if not self.up:
            raise ConnectionError("no route")
        self.over.append(session_id)

    async def goodbye(self) -> None:
        if not self.up:
            raise ConnectionError("no route")
        self.goodbyes += 1

    async def beat(self) -> None:
        if not self.up:
            raise ConnectionError("no route")
        self.beats += 1


class Setup:
    """A running host with everything around it faked."""

    def __init__(self, manager: SessionManager, clock: FakeClock, recorder: Any) -> None:
        self.livekit = FakeLiveKit()
        self.worker = FakeWorker()
        self.manager = manager
        self.livekit.active = lambda: manager.stats().active
        self.clock = clock
        self.recorder = recorder
        self.said: list[str] = []
        self.host = PublicHost(manager, self.livekit, self.worker, clock, say=self.said.append)

    async def after(self, seconds: float) -> None:
        """Let ``seconds`` pass, one second at a time."""
        for _ in range(round(seconds)):
            self.clock.advance(1000)
            for _ in range(20):
                await self.clock.settle()

    @property
    def joined(self) -> list[str]:
        return [assignment.room for assignment in self.recorder.assignments]


@pytest.fixture
async def setup(
    make_manager: Callable[..., SessionManager], clock: FakeClock, recorder: Any
) -> AsyncIterator[Setup]:
    setup = Setup(make_manager(max_sessions=2), clock, recorder)
    task = asyncio.create_task(setup.host.run())
    await setup.after(1)
    yield setup
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    await setup.manager.aclose()


A, B, C = "pub-aaaaaaaaaaaa", "pub-bbbbbbbbbbbb", "pub-cccccccccccc"


async def test_it_joins_each_public_room_once(setup: Setup) -> None:
    setup.livekit.rooms += [A, B]
    await setup.after(5)
    assert setup.joined == [A, B]
    assignment = setup.recorder.assignments[0]
    assert assignment.identity == "agent-aaaaaaaaaaaa"
    assert setup.recorder.session_calls[0]["session_id"] == "aaaaaaaaaaaa"


@pytest.mark.parametrize("room", ["duplex-aaaaaaaaaaaa", "pub-", "pub-../../etc", "sip-1"])
async def test_it_leaves_other_rooms_alone(setup: Setup, room: str) -> None:
    setup.livekit.rooms.append(room)
    await setup.after(3)
    assert setup.joined == []
    assert setup.livekit.deleted == []


async def test_a_call_is_cut_just_before_three_minutes(setup: Setup) -> None:
    """Before the Worker does it at 180 s: only the host tells the caller why."""
    setup.livekit.rooms.append(A)
    await setup.after(173)
    assert setup.manager.stats().active == 1
    await setup.after(5)
    assert setup.manager.stats().active == 0
    assert setup.recorder.sessions[0].close_reason == "time_limit"
    assert setup.livekit.deleted == [A]


async def test_a_finished_call_ends_the_room_and_is_not_answered_again(setup: Setup) -> None:
    setup.livekit.rooms.append(A)
    await setup.after(2)
    await setup.recorder.sessions[0].close("transport_closed")
    await setup.after(2)
    assert setup.livekit.deleted == [A]
    setup.livekit.rooms.append(A)  # back with the old token
    await setup.after(3)
    assert setup.joined == [A]


async def test_the_worker_hears_when_a_call_is_over(setup: Setup) -> None:
    setup.livekit.rooms += [A, B]
    await setup.after(2)
    await setup.recorder.sessions[0].close("transport_closed")
    await setup.after(2)
    assert setup.worker.over == ["aaaaaaaaaaaa"]


async def test_calls_go_on_when_the_worker_does_not_hear_it(setup: Setup) -> None:
    setup.livekit.rooms.append(A)
    await setup.after(2)
    setup.worker.up = False
    await setup.recorder.sessions[0].close("transport_closed")
    await setup.after(2)
    setup.livekit.rooms.append(B)
    await setup.after(3)
    assert setup.joined == [A, B]


async def test_a_room_waits_while_every_place_is_taken(setup: Setup) -> None:
    setup.livekit.rooms += [A, B, C]
    await setup.after(3)
    assert setup.joined == [A, B]
    await setup.recorder.sessions[0].close("transport_closed")
    await setup.after(3)
    assert setup.joined == [A, B, C]


async def test_a_heartbeat_every_thirty_seconds_and_one_line_about_it(setup: Setup) -> None:
    assert setup.worker.beats == 1
    await setup.after(29)
    assert setup.worker.beats == 1
    await setup.after(61)
    assert setup.worker.beats == 4
    assert setup.said.count("host: heartbeat OK") == 1


async def test_it_says_when_heartbeats_fail_and_work_again(setup: Setup) -> None:
    setup.worker.up = False
    await setup.after(90)
    assert sum("heartbeat failed" in line for line in setup.said) == 1
    setup.worker.up = True
    await setup.after(30)
    assert setup.said[-1] == "host: heartbeat OK"


async def test_a_lost_connection_stops_the_heartbeats_until_it_is_back(setup: Setup) -> None:
    """The page must not say "Live now" while nobody could be answered."""
    setup.livekit.rooms.append(A)
    await setup.after(2)
    setup.livekit.up = False
    beats = setup.worker.beats
    await setup.after(120)
    assert setup.worker.beats == beats
    assert sum("LiveKit doesn't answer" in line for line in setup.said) == 1
    assert setup.manager.stats().active == 1  # the call itself may still be fine

    setup.livekit.up = True
    setup.livekit.rooms.append(B)
    await setup.after(3)
    assert "host: LiveKit is back" in setup.said
    assert setup.worker.beats == beats + 1
    assert setup.joined == [A, B]


async def test_a_room_it_could_not_join_is_tried_again(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    join = setup.manager.join

    async def fails(room: str, session_id: str) -> None:
        raise ConnectionError("no route")

    monkeypatch.setattr(setup.manager, "join", fails)
    setup.livekit.rooms.append(A)
    await setup.after(5)
    assert sum("could not join" in line for line in setup.said) == 1
    monkeypatch.setattr(setup.manager, "join", join)
    await setup.after(2)
    assert setup.joined == [A]


async def test_stopping_the_host_ends_its_calls(
    make_manager: Callable[..., SessionManager], clock: FakeClock, recorder: Any
) -> None:
    setup = Setup(make_manager(max_sessions=2), clock, recorder)
    setup.livekit.rooms.append(A)
    before = asyncio.all_tasks()
    task = asyncio.create_task(setup.host.run())
    await setup.after(3)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert setup.livekit.deleted == [A]
    assert setup.livekit.active_at_delete == [0]  # a session needs its room to say goodbye
    assert setup.worker.over == ["aaaaaaaaaaaa"]
    assert setup.worker.goodbyes == 1
    await setup.manager.aclose()
    assert asyncio.all_tasks() == before


async def test_what_the_worker_is_told_carries_the_secret_and_notices_a_refusal() -> None:
    seen: list[httpx.Request] = []

    def worker(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        right = request.headers["authorization"] == "Bearer right"
        return httpx.Response(204 if right else 401)

    async with httpx.AsyncClient(transport=httpx.MockTransport(worker)) as client:
        right = HttpWorker(client, "https://calls.test/", "right")
        await right.beat()
        await right.call_over("aaaaaaaaaaaa")
        await right.goodbye()
        assert {(r.method, str(r.url)) for r in seen} == {("POST", "https://calls.test/heartbeat")}
        bodies = [request.content for request in seen]
        assert bodies == [b"", b'{"ended":"aaaaaaaaaaaa"}', b'{"live":false}']
        with pytest.raises(httpx.HTTPStatusError) as refused:
            await HttpWorker(client, "https://calls.test", "wrong").beat()
        assert "wrong" not in str(refused.value)


async def test_livekit_gets_a_time_limit_to_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its client waits without one, and the page would say "Live now" meanwhile."""
    monkeypatch.setattr("duplex.server.room_host.ANSWER_S", 0.1)
    connected = asyncio.Event()

    async def never_answers(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        connected.set()
        with contextlib.suppress(ConnectionError):
            await reader.read(-1)
        writer.close()

    server = await asyncio.start_server(never_answers, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    credentials = LiveKitCredentials("key", "x" * 32, f"ws://127.0.0.1:{port}")
    async with server, LiveKitRooms(credentials) as rooms, asyncio.timeout(5):
        with pytest.raises(TimeoutError):
            await rooms.open_rooms()
        assert connected.is_set()
        with pytest.raises(TimeoutError):
            await rooms.delete(A)
