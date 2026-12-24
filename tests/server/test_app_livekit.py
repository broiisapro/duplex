"""FR-1.1: ``POST /api/session`` and the agent participant is in the room in 2 s.

Marker ``livekit``; needs ``make infra-up``. Skips when the server is down and
fails when ``DUPLEX_REQUIRE_LIVEKIT=1`` (the e2e-fake job sets it).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
import livekit.rtc as rtc
import pytest

from duplex.config_ports import port_base_from_env
from duplex.core.config import Settings
from duplex.server.app import create_app
from duplex.server.session_manager import SessionManager


def _signal_url(settings: Settings) -> str:
    return f"http://127.0.0.1:{settings.ports.livekit_signal}/"


@pytest.fixture(scope="module")
def live_server(settings_module: Settings) -> None:
    try:
        httpx.get(_signal_url(settings_module), timeout=2.0)
    except httpx.HTTPError as exc:
        if os.environ.get("DUPLEX_REQUIRE_LIVEKIT") == "1":
            pytest.fail(f"LiveKit is not reachable ({exc}); run `make infra-up`")
        pytest.skip(f"LiveKit is not running ({exc}); run `make infra-up`")


@pytest.fixture(scope="module")
def settings_module() -> Settings:
    return Settings(port_base=port_base_from_env())


@pytest.fixture
async def manager(
    live_server: None, settings_module: Settings, engines: Any, clock: Any, recorder: Any
) -> AsyncIterator[SessionManager]:
    manager = SessionManager(
        engines,
        settings_module,
        clock=clock,
        session_factory=recorder.make_session(),
    )
    try:
        yield manager
    finally:
        await manager.aclose()


async def _publish_microphone(caller: rtc.Room) -> None:
    """Make the caller visible: a participant without media isn't announced."""
    source = rtc.AudioSource(48000, 1, queue_size_ms=100)
    track = rtc.LocalAudioTrack.create_audio_track("caller-mic", source)
    options = rtc.TrackPublishOptions()
    options.source = rtc.TrackSource.SOURCE_MICROPHONE
    await caller.local_participant.publish_track(track, options)


@pytest.mark.livekit
async def test_post_session_joins_the_agent_participant_within_two_seconds(
    manager: SessionManager, settings_module: Settings
) -> None:
    app = create_app(manager, settings_module, model_status=lambda e, c: {"kokoro": "loaded"})
    transport = httpx.ASGITransport(app=app)
    caller = rtc.Room()
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://agent") as client:
            started = time.monotonic()
            response = await client.post("/api/session", json={})
            assert response.status_code == 200
            body = response.json()

        await caller.connect(body["livekit_url"], body["token"])
        agent_identity = f"agent-{body['session_id']}"
        deadline = time.monotonic() + 2.0
        while agent_identity not in caller.remote_participants:
            if time.monotonic() > deadline:
                pytest.fail(
                    f"{agent_identity} did not join within 2 s; "
                    f"participants: {sorted(caller.remote_participants)}"
                )
            await asyncio.sleep(0.01)
        joined_ms = (time.monotonic() - started) * 1000
        print(f"livekit: POST /api/session -> agent present in {joined_ms:.0f} ms")
        assert joined_ms <= 2000
        assert caller.remote_participants[agent_identity].identity == agent_identity
    finally:
        await caller.disconnect()


@pytest.mark.livekit
async def test_caller_disconnect_ends_the_session(
    live_server: None, settings_module: Settings, engines: Any, clock: Any
) -> None:
    """A caller leaving the room ends the session and frees its slot."""

    class TransportWatchingSession:
        def __init__(self, *, transport: Any, **kwargs: Any) -> None:
            self.transport = transport
            self.closed = asyncio.Event()

        async def run(self) -> None:
            async for _frame in self.transport.incoming_audio():
                pass

        async def close(self, reason: str = "closed") -> None:
            self.closed.set()
            await self.transport.close()

    def session_factory(engines_arg: Any, transport: Any, **kwargs: Any) -> Any:
        return TransportWatchingSession(transport=transport, **kwargs)

    manager = SessionManager(
        engines,
        settings_module,
        clock=clock,
        session_factory=session_factory,
    )
    app = create_app(manager, settings_module, model_status=lambda e, c: {"kokoro": "loaded"})
    caller = rtc.Room()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://agent"
        ) as client:
            body = (await client.post("/api/session", json={})).json()

        await caller.connect(body["livekit_url"], body["token"])
        await _publish_microphone(caller)
        agent_identity = f"agent-{body['session_id']}"
        deadline = time.monotonic() + 2.0
        while agent_identity not in caller.remote_participants:
            if time.monotonic() > deadline:
                pytest.fail("the agent did not join")
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.3)
        await caller.disconnect()

        deadline = time.monotonic() + 5.0
        while manager.stats().active:
            if time.monotonic() > deadline:
                pytest.fail("the session did not end after the caller disconnected")
            await asyncio.sleep(0.05)
        assert manager.stats().total_completed == 1
    finally:
        with contextlib.suppress(Exception):
            await caller.disconnect()
        await manager.aclose()


@pytest.mark.livekit
async def test_a_stuck_session_is_ended_after_its_caller_left(
    live_server: None,
    settings_module: Settings,
    engines: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model that hangs keeps the session from noticing that the caller is gone."""
    monkeypatch.setattr("duplex.server.session_manager.CALLER_LEFT_GRACE_S", 0.3)
    monkeypatch.setattr("duplex.server.session_manager.TEARDOWN_BUDGET_S", 0.3)

    class StuckSession:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def run(self) -> None:
            await asyncio.Event().wait()

        async def close(self, reason: str = "closed") -> None:
            pass

    manager = SessionManager(
        engines, settings_module, session_factory=lambda _engines, _transport, **kw: StuckSession()
    )
    caller = rtc.Room()
    try:
        info = await manager.create()
        await caller.connect(info.livekit_url, info.token)
        await _publish_microphone(caller)
        await asyncio.sleep(1.0)
        assert manager.stats().active == 1  # the caller is there, so nothing is cut off
        await caller.disconnect()
        for _ in range(100):
            if not manager.stats().active:
                break
            await asyncio.sleep(0.05)
        assert manager.stats().active == 0
    finally:
        with contextlib.suppress(Exception):
            await caller.disconnect()
        await manager.aclose()
