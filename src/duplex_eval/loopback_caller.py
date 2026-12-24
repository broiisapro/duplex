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
* the *live model* engines (:func:`load_live_engines`) script only the caller's
  words. The voice detector, the end-of-turn model, the agent settings and the
  clinic are the real ones, and every call gets its own language model
  provider. The agent's voice stays the fast fake.
* ``real`` uses agent g's ``load_engines``/``build_session`` factory; a missing
  factory is a clear error, never a silent downgrade.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date
from typing import TYPE_CHECKING, Any, Literal

from duplex.agent.config import SessionConfig
from duplex.agent.ports import NullTracer, ToolPolicyPort, Tracer
from duplex.agent.session import AgentSession
from duplex.core.cancel import CancelToken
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
from duplex.core.types import Message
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
    from duplex.agent.factory import EngineSet
    from duplex_eval.records import CallRecord

__all__ = [
    "DEFAULT_CLINIC_TODAY",
    "EngineProfile",
    "LiveEngines",
    "LoopbackCall",
    "LoopbackCaller",
    "LoopbackEngines",
    "build_loopback_record",
    "fake_engines_for",
    "load_live_engines",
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
    #: The agent settings to run with; ``None`` uses the loopback defaults.
    session_config: SessionConfig | None = None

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


@dataclass
class LiveEngines:
    """Real detection and a live model behind a scripted transcript.

    The Silero and Smart Turn models are loaded once and shared; everything
    with per-call state is built fresh by :meth:`for_scenario`.
    """

    engines: EngineSet
    clinic_url: str
    clinic_today: str
    llm_factory: Callable[[], LLMProvider]

    def for_scenario(self, scenario: Scenario) -> LoopbackEngines:
        """One call's engines: its own script, voice detector, model and tools."""
        from duplex.tools.clinic_client import ClinicClient
        from duplex_eval.caller import scenario_asr_turns

        return LoopbackEngines(
            asr=FakeASR(scenario_asr_turns(scenario) or [""]),
            llm=self.llm_factory(),
            tts=self.engines.tts,
            vad=self.engines.vad_factory(),
            detector=self.engines.detector,
            tools=ClinicClient(self.clinic_url, today=date.fromisoformat(self.clinic_today)),
            endpointer_config=self.engines.endpointer_config,
            session_config=replace(self.engines.session_config, today_iso=self.clinic_today),
        )

    async def aclose(self) -> None:
        """Release the shared detection models."""
        await self.engines.aclose()


async def load_live_engines(
    settings: Settings,
    *,
    clinic_url: str,
    clinic_today: str,
    llm_factory: Callable[[], LLMProvider] | None = None,
) -> LiveEngines:
    """Load the detection models and the local language model for a live run.

    ``llm_factory`` replaces the local model (tests). Without it, one short
    answer is generated here, so the first call does not pay for the loading.
    """
    from duplex.agent.factory import load_engines
    from duplex.llm.factory import make_provider
    from duplex.llm.mlx_local import MLXLocalProvider

    engines = await load_engines(settings, "fake", clinic_url=clinic_url)
    llm = engines.config.llm

    def local_model(max_tokens: int = llm.max_tokens) -> LLMProvider:
        return MLXLocalProvider(
            model=llm.model, max_tokens=max_tokens, temperature=llm.temperature, top_p=llm.top_p
        )

    def recording_model() -> LLMProvider:
        # Wraps the model in the recorder, with the sampling a replay expects.
        return make_provider(settings.model_copy(update={"llm_provider": "mlx"}))

    recording = os.environ.get("DUPLEX_LLM_RECORD", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    try:
        if llm_factory is None:
            async for _event in local_model(max_tokens=8).stream(
                [Message(role="user", content="Hello")], [], CancelToken()
            ):
                pass
    except BaseException:
        await engines.aclose()
        raise
    return LiveEngines(
        engines=engines,
        clinic_url=clinic_url,
        clinic_today=clinic_today,
        llm_factory=llm_factory or (recording_model if recording else local_model),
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
        config = self._session_config or default_session_config(session_id)
        if self._session_config is None and engines.session_config is not None:
            config = replace(engines.session_config, session_id=session_id)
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
            config=config,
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
            config=self._session_config
            or replace(
                engines_set.session_config, session_id=session_id, today_iso=resolve_today()
            ),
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
