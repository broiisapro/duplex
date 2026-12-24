"""Shared doubles for the agent-server tests (no LiveKit, no models, no network)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import pytest

from duplex.agent.config import SessionConfig
from duplex.core.clock import FakeClock
from duplex.core.config import Settings
from duplex.core.protocols import Transport
from duplex.server.engines import EngineProfile
from duplex.server.session_manager import RoomAssignment, SessionManager
from duplex.server.tokens import LiveKitCredentials
from duplex.testing.fakes import FakeTransport

#: Test credentials: the local dev keys, with the port scheme's own URL.
CREDENTIALS = LiveKitCredentials(api_key="devkey", api_secret="secret", url="ws://127.0.0.1:15880")


@dataclass
class FakeEngines:
    """A stand-in for the cross-agent ``EngineSet``."""

    profile: EngineProfile = "fake"
    names: dict[str, str] = field(
        default_factory=lambda: {
            "vad": "silero",
            "eot": "smart-turn-v3.2",
            "asr": "fake",
            "llm": "scripted",
            "tts": "fake",
        }
    )
    session_config: SessionConfig = field(
        default_factory=lambda: SessionConfig(bargein_decide_ms=500, chunk_queue_max=3)
    )
    closed: int = 0
    #: One entry per ``with_fake_scripts`` call (the eval-script seam).
    script_requests: list[Any] = field(default_factory=list)

    async def aclose(self) -> None:
        self.closed += 1

    def with_fake_scripts(self, scripts: Any) -> FakeEngines:
        """Record the requested script and return a per-session copy."""
        self.script_requests.append(scripts)
        return replace(self)


class FakeSession:
    """A session whose loop runs until ``close`` (manager lifecycle only)."""

    def __init__(self, *, session_id: str, **kwargs: Any) -> None:
        self.session_id = session_id
        self.kwargs = kwargs
        self.closed = asyncio.Event()
        self.close_reason: str | None = None
        self.runs = 0

    async def run(self) -> None:
        self.runs += 1
        await self.closed.wait()

    async def close(self, reason: str = "closed") -> None:
        self.close_reason = reason
        self.closed.set()


@dataclass
class Recorder:
    """Records every call the manager makes into its factories."""

    assignments: list[RoomAssignment] = field(default_factory=list)
    transports: list[Transport] = field(default_factory=list)
    session_calls: list[dict[str, Any]] = field(default_factory=list)
    sessions: list[FakeSession] = field(default_factory=list)

    def make_transport(self, clock: FakeClock) -> Callable[[RoomAssignment], Transport]:
        def factory(assignment: RoomAssignment) -> Transport:
            self.assignments.append(assignment)
            transport = FakeTransport(clock)
            self.transports.append(transport)
            return transport

        return factory

    def make_session(self, factory: Callable[..., FakeSession] = FakeSession) -> Callable[..., Any]:
        def build(engines: Any, transport: Any, **kwargs: Any) -> FakeSession:
            self.session_calls.append({"engines": engines, "transport": transport, **kwargs})
            session = factory(**kwargs)
            self.sessions.append(session)
            return session

        return build


@pytest.fixture
def credentials() -> LiveKitCredentials:
    return CREDENTIALS


@pytest.fixture
def settings() -> Settings:
    return Settings(port_base=15000, clinic_today="2026-10-20")


@pytest.fixture
def engines() -> FakeEngines:
    return FakeEngines()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def recorder() -> Recorder:
    return Recorder()


@pytest.fixture
def make_manager(
    settings: Settings,
    engines: FakeEngines,
    clock: FakeClock,
    recorder: Recorder,
    credentials: LiveKitCredentials,
) -> Callable[..., SessionManager]:
    """Build a manager over the fake engines/transport/session doubles."""

    def build(**overrides: Any) -> SessionManager:
        engine_set = overrides.pop("engines", engines)
        options: dict[str, Any] = {
            "max_sessions": 8,
            "clock": clock,
            "transport_factory": recorder.make_transport(clock),
            "session_factory": recorder.make_session(),
            "credentials": credentials,
            "recording_root": None,
        }
        options.update(overrides)
        return SessionManager(engine_set, settings, **options)

    return build
