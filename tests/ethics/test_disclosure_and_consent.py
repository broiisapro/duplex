"""FR-1.27: the AI disclosure is first, recording is off by default and announced."""

from __future__ import annotations

import asyncio
from typing import Any

from duplex.agent.config import SessionConfig
from duplex.agent.prompts import DISCLOSURE_TEXT, RECORDING_NOTICE
from duplex.agent.session import AgentSession
from duplex.core.clock import FakeClock
from duplex.core.events import ConsentUpdateEvent
from duplex.testing.fakes import (
    FakeASR,
    FakeToolBackend,
    FakeTransport,
    FakeTTS,
    FakeTurnDetector,
    FakeVAD,
    ScriptedProvider,
)
from duplex.testing.fixtures import silence_frames
from duplex.tools.policy import ConfirmedChange
from duplex.turn.endpointer import Endpointer


class _AllowPolicy:
    def check(self, name: str, args: Any, ctx: Any) -> Any:
        return _Allowed()

    def observe(self, name: str, args: Any, result: Any) -> None:
        return None

    def reset(self) -> None:
        return None

    def agreed(self, ctx: Any) -> str | None:
        return None

    @property
    def confirmed(self) -> tuple[ConfirmedChange, ...]:
        return ()


class _Allowed:
    allowed = True
    code = None
    message = None


class Harness:
    """A minimal session over the fakes, driven by the fake clock."""

    def __init__(self) -> None:
        self.clock = FakeClock()
        self.transport = FakeTransport(self.clock)
        self.recording_changes: list[bool] = []
        self.session = AgentSession(
            self.transport,
            FakeVAD(energy_threshold=100),
            Endpointer(FakeTurnDetector([1.0]), self.clock),
            FakeASR([], clock=self.clock),
            ScriptedProvider([], clock=self.clock),
            FakeTTS(clock=self.clock),
            FakeToolBackend(),
            _AllowPolicy(),
            self.clock,
            SessionConfig(today_iso="2026-10-20", session_id="ethics-session"),
            on_recording_changed=self.recording_changes.append,
        )
        self.task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Start the session as a joined caller (one silent frame)."""
        self.task = asyncio.create_task(self.session.run())
        self.transport.inject_audio(silence_frames(1, start_ns=self.clock.now_ns())[0])
        for _ in range(200):
            await asyncio.sleep(0)
        await self.clock.settle()

    async def pump(self, ms: float = 20.0) -> None:
        for _ in range(20):
            await asyncio.sleep(0)
        self.clock.advance(ms)
        for _ in range(20):
            await asyncio.sleep(0)
        await self.clock.settle()

    async def run_until(self, predicate: Any, *, max_steps: int = 400) -> None:
        for _ in range(max_steps):
            if predicate():
                return
            self.transport.inject_audio(silence_frames(1, start_ns=self.clock.now_ns())[0])
            await self.pump()
        raise AssertionError("condition never became true")

    async def close(self) -> None:
        close_task = asyncio.create_task(self.session.close("test"))
        for _ in range(200):
            for _ in range(8):
                await asyncio.sleep(0)
            if close_task.done() and (self.task is None or self.task.done()):
                break
            self.clock.advance(20)
        await asyncio.wait_for(close_task, timeout=1.0)
        if self.task is not None:
            await asyncio.wait_for(self.task, timeout=5.0)

    def events_of(self, event_type: str) -> list[Any]:
        return [event for event in self.transport.sent_events if event.type == event_type]


async def test_disclosure_is_the_first_utterance_every_session() -> None:
    for _ in range(3):
        harness = Harness()
        await harness.start()
        await harness.run_until(lambda h=harness: h.session.state == "listening")

        ready = harness.events_of("session.ready")
        assert ready
        assert ready[0].disclosure_text == DISCLOSURE_TEXT
        assert ready[0].recording is False

        spoken = harness.events_of("agent.text")
        assert spoken
        assert spoken[0].text == DISCLOSURE_TEXT
        first_assistant = next(
            message
            for message in harness.session.history.messages_for_llm()
            if message.role == "assistant"
        )
        assert first_assistant.content == DISCLOSURE_TEXT, first_assistant.content
        await harness.close()


async def test_recording_is_off_by_default() -> None:
    harness = Harness()
    await harness.start()
    assert harness.session.recording is False
    await harness.close()


async def test_consent_notice_is_spoken_and_the_flag_flips() -> None:
    harness = Harness()
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    assert harness.recording_changes == []

    harness.transport.inject_client_event(
        ConsentUpdateEvent(session_id="ethics-session", seq=1, recording=True)
    )
    await harness.run_until(
        lambda: any(event.text == RECORDING_NOTICE for event in harness.events_of("agent.text"))
    )
    assert harness.session.recording is True
    assert harness.recording_changes == [True]
    await harness.close()


async def test_turning_consent_off_does_not_speak_the_notice_again() -> None:
    harness = Harness()
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    harness.transport.inject_client_event(
        ConsentUpdateEvent(session_id="ethics-session", seq=1, recording=True)
    )
    await harness.run_until(
        lambda: any(event.text == RECORDING_NOTICE for event in harness.events_of("agent.text"))
    )
    harness.transport.inject_client_event(
        ConsentUpdateEvent(session_id="ethics-session", seq=2, recording=False)
    )
    await harness.run_until(lambda: harness.session.recording is False, max_steps=50)
    noticed = [
        event.text for event in harness.events_of("agent.text") if event.text == RECORDING_NOTICE
    ]
    assert len(noticed) == 1
    assert harness.recording_changes == [True, False]
    await harness.close()
