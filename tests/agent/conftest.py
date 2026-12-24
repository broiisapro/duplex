"""Shared harness for the agent-session tests.

The session is driven entirely by the fakes and a :class:`~duplex.core.clock.FakeClock`:
``Harness.pump()`` lets every task step at the current time, advances one
20 ms frame and lets them step again, so tests read like the real call
timeline. ``--seeds`` (default 1000) sets the fuzz-test seed count;
``--seeds 10000`` is for a longer local run.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from duplex.agent.config import SessionConfig
from duplex.agent.ports import ToolPolicyPort
from duplex.agent.session import AgentSession
from duplex.core.clock import Clock, FakeClock
from duplex.core.protocols import LLMProvider, ToolBackend, TTSEngine
from duplex.core.types import LLMEvent, ToolSpec
from duplex.testing.fakes import (
    FakeASR,
    FakeToolBackend,
    FakeTransport,
    FakeTTS,
    FakeTurnDetector,
    FakeVAD,
    ScriptedProvider,
)
from duplex.testing.fixtures import silence_frames, tone_frames
from duplex.tools.policy import ConfirmedChange
from duplex.turn.endpointer import Endpointer, EndpointerConfig

DEFAULT_SEEDS = 1000
#: The default tone amplitude the energy VAD recognises as speech.
SPEECH_AMPLITUDE = 8000
#: The default energy VAD threshold.
SPEECH_THRESHOLD = 100


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--seeds",
        action="store",
        type=int,
        default=DEFAULT_SEEDS,
        help=f"random seeds for the session fuzz tests (default {DEFAULT_SEEDS})",
    )


class NullPolicy:
    """An allow-all ``ToolPolicyPort`` double with call accounting."""

    def __init__(self) -> None:
        self.checks: list[tuple[str, dict[str, Any]]] = []
        self.observed: list[str] = []
        self.resets = 0

    def check(self, name: str, args: object, ctx: object) -> SimpleDecision:
        self.checks.append((name, dict(args) if isinstance(args, dict) else {}))
        return SimpleDecision(allowed=True)

    def observe(self, name: str, args: object, result: object) -> None:
        self.observed.append(name)

    def reset(self) -> None:
        self.resets += 1

    def agreed(self, ctx: object) -> str | None:
        return None

    @property
    def confirmed(self) -> tuple[ConfirmedChange, ...]:
        return ()


class SimpleDecision:
    """A minimal ``PolicyDecisionPort`` double."""

    def __init__(self, allowed: bool, code: str | None = None, message: str | None = None) -> None:
        self.allowed = allowed
        self.code = code
        self.message = message


class Harness:
    """One session over the fakes, with helpers to drive the FakeClock."""

    def __init__(
        self,
        *,
        transcripts: Sequence[str] = (),
        scripts: Sequence[Sequence[LLMEvent]] = (),
        config: SessionConfig | None = None,
        detector_probabilities: Sequence[float] = (1.0,),
        token_delay_ms: float = 0.0,
        tts_frame_delay_ms: float = 0.0,
        vad: FakeVAD | None = None,
        tts: TTSEngine | None = None,
        endpointer_config: EndpointerConfig | None = None,
        provider_wrapper: Callable[[ScriptedProvider, Clock], LLMProvider] | None = None,
        tools: ToolBackend | None = None,
        tools_factory: Callable[[Clock, FakeTransport], ToolBackend] | None = None,
        tool_specs: Sequence[ToolSpec] | None = None,
        policy: ToolPolicyPort | None = None,
        slow_tools: frozenset[str] | None = None,
        on_recording_changed: Callable[[bool], None] | None = None,
    ) -> None:
        self.clock = FakeClock()
        self.transport = FakeTransport(self.clock)
        self.vad = vad if vad is not None else FakeVAD(energy_threshold=SPEECH_THRESHOLD)
        self.endpointer = Endpointer(
            FakeTurnDetector(detector_probabilities),
            self.clock,
            endpointer_config or EndpointerConfig(),
        )
        self.asr = FakeASR(transcripts, clock=self.clock)
        scripted = ScriptedProvider(scripts, token_delay_ms=token_delay_ms, clock=self.clock)
        self.llm: LLMProvider = (
            provider_wrapper(scripted, self.clock) if provider_wrapper is not None else scripted
        )
        self.tts: TTSEngine = (
            tts if tts is not None else FakeTTS(frame_delay_ms=tts_frame_delay_ms, clock=self.clock)
        )
        if tools is not None:
            self.tools = tools
        elif tools_factory is not None:
            self.tools = tools_factory(self.clock, self.transport)
        else:
            self.tools = FakeToolBackend()
        self.policy: ToolPolicyPort = policy if policy is not None else NullPolicy()
        self.recording_changes: list[bool] = []
        if on_recording_changed is not None:
            self._recording_callback = on_recording_changed
        else:
            self._recording_callback = self.recording_changes.append
        self.session = AgentSession(
            self.transport,
            self.vad,
            self.endpointer,
            self.asr,
            self.llm,
            self.tts,
            self.tools,
            self.policy,
            self.clock,
            config or SessionConfig(today_iso="2026-10-20", session_id="test-session"),
            tool_specs=tool_specs,
            slow_tools=slow_tools,
            on_recording_changed=self._recording_callback,
        )
        self.task: asyncio.Task[None] | None = None
        self.teardown_ms = 0.0

    @property
    def playback(self) -> Any:
        """The session's playback pacer."""
        return self.session.playback

    async def start(self, *, join: bool = True) -> None:
        """Start the session; by default a caller frame joins it.

        ``join=False`` leaves the room empty: the session must not speak its
        disclosure and must end with ``caller_never_joined`` after 20 s.
        """
        self.task = asyncio.create_task(self.session.run())
        if join:
            self.inject_silence()
        await self.pump(set_up=True)

    async def pump(self, ms: float = 20.0, *, set_up: bool = False) -> None:
        """Step every task, advance ``ms``, step again."""
        # An interruption can end a turn and send its metrics within one frame.
        rounds = 40 if set_up else 12
        for _ in range(rounds):
            await asyncio.sleep(0)
        if not set_up:
            self.clock.advance(ms)
            for _ in range(rounds):
                await asyncio.sleep(0)
        await self.clock.settle()

    def inject_speech(self, frames: int = 1) -> None:
        for frame in tone_frames(frames, start_ns=self.clock.now_ns(), amplitude=SPEECH_AMPLITUDE):
            self.transport.inject_audio(frame)

    def inject_silence(self, frames: int = 1) -> None:
        for frame in silence_frames(frames, start_ns=self.clock.now_ns()):
            self.transport.inject_audio(frame)

    async def speak_then_silence(self, speech_frames: int, silence_frames_count: int) -> None:
        for _ in range(speech_frames):
            self.inject_speech()
            await self.pump()
        for _ in range(silence_frames_count):
            self.inject_silence()
            await self.pump()

    async def run_until(
        self,
        predicate: Callable[[], bool],
        *,
        max_steps: int = 800,
    ) -> None:
        for _ in range(max_steps):
            if predicate():
                return
            self.inject_silence()
            await self.pump()
        raise AssertionError("condition never became true")

    async def close(self) -> None:
        """Close the session, advancing the fake clock while it tears down."""
        started = self.clock.now_ns()
        close_task = asyncio.create_task(self.session.close("test"))
        for _ in range(300):
            for _ in range(8):
                await asyncio.sleep(0)
            if close_task.done() and (self.task is None or self.task.done()):
                break
            self.clock.advance(20)
        await asyncio.wait_for(close_task, timeout=1.0)
        if self.task is not None:
            await asyncio.wait_for(self.task, timeout=5.0)
        self.teardown_ms = (self.clock.now_ns() - started) / 1_000_000

    def event_types(self) -> list[str]:
        return [event.type for event in self.transport.sent_events]

    def events_of(self, event_type: str) -> list[Any]:
        return [event for event in self.transport.sent_events if event.type == event_type]


@pytest.fixture
def make_harness() -> Callable[..., Harness]:
    """Factory fixture: ``make_harness(scripts=..., transcripts=...)``."""
    return Harness


@pytest.fixture
def seeds(request: pytest.FixtureRequest) -> int:
    """The ``--seeds`` option value (default 1000)."""
    return int(request.config.getoption("--seeds"))
