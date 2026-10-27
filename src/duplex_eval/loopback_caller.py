"""In-process caller: run a whole scenario against a real AgentSession.

``loopback_pair`` (agent f) puts the caller and the agent on one event loop;
this module adds the agent session (engines, endpointer, policy) and the
:class:`~duplex_eval.driver.ScenarioDriver` on the caller end. Nothing touches
a socket: with a :class:`~duplex.core.clock.FakeClock` a multi-turn call runs
in milliseconds of wall time and produces exactly the same record every time,
which is what makes the CI eval suite feasible on one core.

Engine profiles:

* ``fake`` (the default) builds a deterministic session from the fakes: an
  energy VAD, a scripted turn detector, an ASR preloaded with the scenario's
  caller turns, ``FakeTTS`` and the injected LLM/tool backend. This exercises
  the real session machinery -- VAD, endpointer, barge-in, playback pacing,
  history -- without a model.
* ``real`` uses agent g's ``load_engines``/``build_session`` factory; a missing
  factory is a clear error, never a silent downgrade.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from duplex.agent.config import SessionConfig
from duplex.agent.ports import NullTracer, ToolPolicyPort, Tracer
from duplex.agent.session import AgentSession
from duplex.core.clock import Clock
from duplex.core.config import Settings
from duplex.core.protocols import (
    LLMProvider,
    StreamingASR,
    ToolBackend,
    TTSEngine,
    TurnDetector,
    VADEngine,
)
from duplex.schemas.scenario import Scenario
from duplex.testing.fakes import (
    FakeASR,
    FakeToolBackend,
    FakeTTS,
    FakeTurnDetector,
    FakeVAD,
    ScriptedProvider,
)
from duplex.tools.policy import ToolPolicy
from duplex.transport.loopback import LoopbackCallerEnd, LoopbackTransport, loopback_pair
from duplex.turn.endpointer import Endpointer, EndpointerConfig
from duplex_eval.driver import DriverOutcome, Hearer, ScenarioDriver, TurnSource
from duplex_eval.synth import CallerSynthesizer

if TYPE_CHECKING:
    from duplex_eval.records import CallRecord

__all__ = [
    "DEFAULT_CLINIC_TODAY",
    "EngineProfile",
    "LoopbackCall",
    "LoopbackCaller",
    "LoopbackEngines",
    "build_loopback_record",
    "fake_engines_for",
]

#: Energy threshold for the fake VAD: the fake caller tone peaks at 6000.
FAKE_VAD_THRESHOLD = 1500
#: Default clinic date for loopback runs that do not pin ``CLINIC_TODAY``.
DEFAULT_CLINIC_TODAY = "2026-11-02"

type EngineProfile = Literal["fake", "real"]


@dataclass
class LoopbackEngines:
    """The per-session engine set the loopback caller wires into AgentSession."""

    asr: StreamingASR
    llm: LLMProvider
    tts: TTSEngine
    vad: VADEngine
    detector: TurnDetector
    tools: ToolBackend
    policy: ToolPolicyPort = field(default_factory=ToolPolicy)
    endpointer_config: EndpointerConfig = field(default_factory=EndpointerConfig)

    async def aclose(self) -> None:
        """Close a tool backend that owns network resources (the clinic client)."""
        closer = getattr(self.tools, "aclose", None)
        if closer is not None:
            await closer()


@dataclass
class LoopbackCall:
    """A finished loopback call: the record plus the server-side playback facts."""

    record: CallRecord
    outcome: DriverOutcome
    played_samples: int
    session: AgentSession
    transport: LoopbackTransport
    caller: LoopbackCallerEnd


def fake_engines_for(
    scenario: Scenario,
    *,
    llm: LLMProvider | None = None,
    tools: ToolBackend | None = None,
) -> LoopbackEngines:
    """Deterministic engines for one scenario, with its committed turns as transcripts."""
    from duplex_eval.caller import scenario_asr_turns

    transcripts = scenario_asr_turns(scenario) or [""]
    return LoopbackEngines(
        asr=FakeASR(transcripts),
        llm=llm or ScriptedProvider([]),
        tts=FakeTTS(),
        vad=FakeVAD(energy_threshold=FAKE_VAD_THRESHOLD),
        detector=FakeTurnDetector((1.0,)),
        tools=tools if tools is not None else FakeToolBackend(),
    )


class LoopbackCaller:
    """Run scenarios against an in-process agent session."""

    def __init__(
        self,
        clock: Clock,
        *,
        engines: LoopbackEngines | None = None,
        engines_factory: Callable[[Scenario], LoopbackEngines] | None = None,
        tracer: Tracer | None = None,
        session_config: SessionConfig | None = None,
        engine_profile: EngineProfile = "fake",
        settings: Settings | None = None,
        real_engines: Any | None = None,
    ) -> None:
        self._clock = clock
        self._engines = engines
        self._engines_factory = engines_factory or fake_engines_for
        self._tracer: Tracer = tracer or NullTracer()
        self._session_config = session_config
        self._profile = engine_profile
        self._settings = settings
        #: A preloaded real-engine set shared across calls (the roundtrip
        #: command and its test reuse the models instead of reloading them).
        self._real_engines = real_engines

    @property
    def profile(self) -> EngineProfile:
        """The engine profile this caller builds sessions with."""
        return self._profile

    async def run(
        self,
        scenario: Scenario,
        synth: CallerSynthesizer,
        *,
        turn_source: TurnSource | None = None,
        hearer: Hearer | None = None,
        timeout_s: float = 120.0,
        session_id: str | None = None,
    ) -> CallRecord:
        """Run one scenario and return its call record."""
        call = await self.run_call(
            scenario,
            synth,
            turn_source=turn_source,
            hearer=hearer,
            timeout_s=timeout_s,
            session_id=session_id,
        )
        return call.record

    async def run_call(
        self,
        scenario: Scenario,
        synth: CallerSynthesizer,
        *,
        turn_source: TurnSource | None = None,
        hearer: Hearer | None = None,
        timeout_s: float = 120.0,
        session_id: str | None = None,
    ) -> LoopbackCall:
        """Run one scenario and return the record plus server-side facts."""
        if self._profile == "real":
            return await self._run_real(scenario, synth, turn_source, hearer, timeout_s, session_id)
        owns_engines = self._engines is None
        engines = self._engines or self._engines_factory(scenario)
        try:
            return await self._run_with(
                scenario, synth, engines, turn_source, hearer, timeout_s, session_id
            )
        finally:
            if owns_engines:
                await engines.aclose()

    async def _run_with(
        self,
        scenario: Scenario,
        synth: CallerSynthesizer,
        engines: LoopbackEngines,
        turn_source: TurnSource | None,
        hearer: Hearer | None,
        timeout_s: float,
        session_id: str | None = None,
    ) -> LoopbackCall:
        session_id = session_id or f"loopback-{scenario.id}"
        transport, caller = loopback_pair(self._clock, session_id=session_id)
        session = AgentSession(
            transport,
            engines.vad,
            Endpointer(engines.detector, self._clock, engines.endpointer_config),
            engines.asr,
            engines.llm,
            engines.tts,
            engines.tools,
            engines.policy,
            self._clock,
            config=self._session_config or default_session_config(session_id),
            tracer=self._tracer,
        )
        outcome = await self._drive(
            session, caller, scenario, synth, turn_source, hearer, timeout_s
        )
        return self._call(scenario, outcome, session, transport, caller, session_id)

    async def _run_real(
        self,
        scenario: Scenario,
        synth: CallerSynthesizer,
        turn_source: TurnSource | None,
        hearer: Hearer | None,
        timeout_s: float,
        session_id: str | None = None,
    ) -> LoopbackCall:
        try:
            from duplex.agent.factory import build_session, load_engines
        except ImportError as exc:  # pragma: no cover - factory is on main in wave 04
            raise RuntimeError(
                "loopback real engines need the agent engine factory "
                "(src/duplex/agent/factory.py), which is not on main yet"
            ) from exc
        settings = self._settings or Settings.from_env()
        owns_engines = self._real_engines is None
        engines_set = self._real_engines
        if engines_set is None:
            engines_set = await load_engines(settings, "real")
        session_id = session_id or f"loopback-{scenario.id}"
        transport, caller = loopback_pair(self._clock, session_id=session_id)
        session = build_session(
            engines_set,
            transport,
            session_id=session_id,
            clock=self._clock,
            tracer=self._tracer,
            config=self._session_config or default_session_config(session_id),
        )
        try:
            outcome = await self._drive(
                session, caller, scenario, synth, turn_source, hearer, timeout_s
            )
        finally:
            if owns_engines:
                await engines_set.aclose()
        return self._call(scenario, outcome, session, transport, caller, session_id)

    async def _drive(
        self,
        session: AgentSession,
        caller: LoopbackCallerEnd,
        scenario: Scenario,
        synth: CallerSynthesizer,
        turn_source: TurnSource | None,
        hearer: Hearer | None,
        timeout_s: float,
    ) -> DriverOutcome:
        driver = ScenarioDriver(
            scenario,
            synth,
            self._clock,
            timeout_s=timeout_s,
            turn_source=turn_source,
            hearer=hearer,
        )
        outcome: DriverOutcome | None = None
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(session.run(), name="loopback-agent")
                try:
                    outcome = await driver.run(caller)
                finally:
                    await session.close("caller_hangup")
                    await caller.close()
        finally:
            if outcome is None:
                outcome = DriverOutcome(ended_reason="error", errors=["call did not start"])
        return outcome

    def _call(
        self,
        scenario: Scenario,
        outcome: DriverOutcome,
        session: AgentSession,
        transport: LoopbackTransport,
        caller: LoopbackCallerEnd,
        session_id: str,
    ) -> LoopbackCall:
        return LoopbackCall(
            record=build_loopback_record(scenario, outcome, session_id),
            outcome=outcome,
            played_samples=transport.playback_stats().played_samples,
            session=session,
            transport=transport,
            caller=caller,
        )


def default_session_config(session_id: str) -> SessionConfig:
    """A deterministic loopback session config with the pinned eval calendar."""
    return SessionConfig(session_id=session_id, today_iso=resolve_today())


def resolve_today() -> str:
    """The session prompt's date: ``CLINIC_TODAY`` or the eval default Monday."""
    return os.environ.get("CLINIC_TODAY", "").strip() or DEFAULT_CLINIC_TODAY


def build_loopback_record(
    scenario: Scenario,
    outcome: DriverOutcome,
    session_id: str,
) -> CallRecord:
    """Build the eval record from a loopback outcome (no clinic HTTP access)."""
    from duplex_eval.records import CallRecord

    return CallRecord(
        scenario_id=scenario.id,
        session_id=session_id,
        caller_voice=scenario.caller_voice,
        utterances=list(outcome.utterances),
        frames=list(outcome.frames),
        events=list(outcome.events),
        agent_audio_path=None,
        clinic_state={},
        ended_reason=outcome.ended_reason,
        errors=list(outcome.errors),
    )
