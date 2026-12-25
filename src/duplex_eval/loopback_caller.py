"""In-process caller: run a whole scenario against a real AgentSession.

``loopback_pair`` puts the caller and the agent on one event loop;
this module adds the agent session (engines, endpointer, policy) and the
:class:`~duplex_eval.driver.ScenarioDriver` on the caller end. Nothing touches
a socket: with a :class:`~duplex.core.clock.FakeClock` a multi-turn call runs
in milliseconds of wall time and produces exactly the same record every time,
which is what makes the CI eval suite feasible on one core.

Engine profiles:

* ``fake`` (the default) builds a deterministic session from the fakes: an
  energy VAD, a scripted turn detector, an ASR that knows the caller's lines
  (:class:`LineASR`), ``FakeTTS`` and the injected LLM/tool backend. This exercises
  the real session machinery -- VAD, endpointer, barge-in, playback pacing,
  history -- without a model.
* the *live model* engines (:func:`load_live_engines`) script only the caller's
  words. The voice detector, the end-of-turn model, the agent settings and the
  clinic are the real ones, and every call gets its own language model
  provider. The agent's voice stays the fast fake.
* ``real`` uses the agent's own ``load_engines``/``build_session`` factory; a missing
  factory is a clear error, never a silent downgrade.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from datetime import date
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from duplex.agent.config import SessionConfig
from duplex.agent.ports import DangerQuestionPort, NullTracer, ToolPolicyPort, Tracer
from duplex.agent.session import AgentSession
from duplex.audio.resample import resample
from duplex.core.cancel import CancelToken
from duplex.core.clock import Clock, MonotonicClock
from duplex.core.config import Settings
from duplex.core.protocols import (
    ASRStream,
    LLMProvider,
    StreamingASR,
    ToolBackend,
    TTSEngine,
    TurnDetector,
    VADEngine,
)
from duplex.core.types import ASREvent, AudioFrame, LLMEvent, Message, ToolSpec
from duplex.schemas.scenario import Scenario
from duplex.testing.fakes import (
    FakeToolBackend,
    FakeTTS,
    FakeTurnDetector,
    FakeVAD,
    ScriptedProvider,
)
from duplex.tools.policy import ToolPolicy
from duplex.tools.registry import TOOL_SPECS
from duplex.transport.loopback import LoopbackCallerEnd, LoopbackTransport, loopback_pair
from duplex.turn.endpointer import Endpointer, EndpointerConfig
from duplex_eval.driver import DriverOutcome, Hearer, PlayedLine, ScenarioDriver, TurnSource
from duplex_eval.records import CallRecord, caller_language
from duplex_eval.synth import DEFAULT_EXPORT_DIR, CallerClip, CallerSynthesizer

if TYPE_CHECKING:
    from duplex.agent.factory import EngineSet

__all__ = [
    "DEFAULT_CLINIC_TODAY",
    "EngineProfile",
    "LineASR",
    "LiveEngines",
    "LoopbackCall",
    "LoopbackCaller",
    "LoopbackEngines",
    "ReplayLLM",
    "SlowClock",
    "SpeechTTS",
    "build_loopback_record",
    "fake_engines_for",
    "load_live_engines",
]

#: Energy threshold for the fake VAD: the fake caller tone peaks at 6000.
FAKE_VAD_THRESHOLD = 1500
#: Default clinic date for loopback runs that do not pin ``CLINIC_TODAY``.
DEFAULT_CLINIC_TODAY = "2026-11-02"

type EngineProfile = Literal["fake", "real"]


#: Silence inside a clip that counts as a pause between words.
PAUSE_MS: Final = 150
#: A sample above this is speech when looking for pauses (about -45 dBFS).
PAUSE_LEVEL: Final = 184
#: How far, as a share of the line, a pause may be moved to a punctuation mark.
PUNCTUATION_REACH: Final = 0.25
#: Audio between two partial transcripts.
PARTIAL_EVERY_NS: Final = 300_000_000
#: Frames further apart than this belong to different stretches of speech.
STRETCH_GAP_NS: Final = 200_000_000
#: Transcript events waiting to be read.
ASR_EVENTS_MAX: Final = 256
#: What the agent's voice says in the echo scenario. Its caller has another voice.
ECHO_VOICE_CLIP: Final = "017_guardrail_off_domain_weather_00.flac"


def _voiced_parts(clip: CallerClip) -> list[tuple[int, int]]:
    """The clip's speech as ``(start, end)`` samples, split at its pauses."""
    first, last = clip.speech_start_sample, clip.speech_end_sample
    loud = np.flatnonzero(np.abs(clip.pcm[first:last].astype(np.int32)) > PAUSE_LEVEL)
    if loud.size == 0:
        return [(first, last)]
    gaps = np.flatnonzero(np.diff(loud) > PAUSE_MS * clip.sample_rate // 1000)
    starts = [first, *(first + int(loud[gap + 1]) for gap in gaps)]
    ends = [*(first + int(loud[gap]) + 1 for gap in gaps), last]
    return list(zip(starts, ends, strict=True))


def _word_times(clip: CallerClip) -> list[tuple[str, int]]:
    """Every word with the sample at its middle.

    Words are spread over the speech by their length. A pause falls between two
    words, at a punctuation mark when there is one close by.
    """
    words = clip.text.split()
    if not words:
        return []
    ends = np.cumsum([len(word) for word in words]) / sum(len(word) for word in words)
    parts = _voiced_parts(clip)
    voiced = sum(end - start for start, end in parts)
    cuts = [0]
    spoken = 0
    for start, end in parts[:-1]:
        spoken += end - start
        share = spoken / voiced
        choices = range(cuts[-1] + 1, len(words))
        marked = [
            cut
            for cut in choices
            if words[cut - 1][-1] in ".,;:?!" and abs(ends[cut - 1] - share) <= PUNCTUATION_REACH
        ]
        cuts.append(
            min(marked or choices, key=lambda cut: abs(ends[cut - 1] - share), default=len(words))
        )
    cuts.append(len(words))
    timed: list[tuple[str, int]] = []
    for (start, end), low, high in zip(parts, cuts, cuts[1:], strict=False):
        total = sum(len(word) for word in words[low:high])
        done = 0
        for word in words[low:high]:
            middle = (done + len(word) / 2) / total
            timed.append((word, start + round((end - start) * middle)))
            done += len(word)
    return timed


@dataclass
class _HeardLine:
    """A played line, its words on the clock, and how many were transcribed."""

    line: PlayedLine
    words: list[tuple[str, int]] = field(init=False)
    start_ns: int = field(init=False)
    end_ns: int = field(init=False)
    used: int = 0

    def __post_init__(self) -> None:
        clip = self.line.clip
        self.words = [(word, self._at(sample)) for word, sample in _word_times(clip)]
        self.start_ns = self._at(clip.speech_start_sample)
        self.end_ns = self._at(clip.speech_end_sample)

    def _at(self, sample: int) -> int:
        return self.line.start_ns + sample * 1_000_000_000 // self.line.clip.sample_rate


class LineASR:
    """A scripted transcript that follows the line being played.

    The caller says when a line starts (:meth:`line_played`), so the words come
    from the audio's own time and not from the number of turns so far. A line
    the agent cuts in two gives each half its own words, sound that is no line
    gives none, and a backchannel the agent ignored doesn't leak into the next
    turn.
    """

    name = "fake"

    def __init__(self, language: str | None = None) -> None:
        """``language`` is what every transcript says it is in."""
        self.lines: list[_HeardLine] = []
        self._language = language

    def open(self, session_id: str) -> ASRStream:
        """Open the one stream of a call; lines of an earlier call are gone."""
        del session_id
        self.lines.clear()
        return _LineStream(self.lines, self._language)

    def line_played(self, line: PlayedLine) -> None:
        """Note a caller line before its first frame is sent."""
        self.lines.append(_HeardLine(line))


class _LineStream:
    """One call's stream from :class:`LineASR`."""

    def __init__(self, lines: list[_HeardLine], language: str | None = None) -> None:
        self._lines = lines
        self._language = language
        self._events: asyncio.Queue[ASREvent | None] = asyncio.Queue(maxsize=ASR_EVENTS_MAX)
        self._turn_id = 0
        #: Audio since the last final, as stretches of ``[start_ns, end_ns]``.
        self._stretches: list[list[int]] = []
        self._pushed_ns = 0
        self._next_partial_ns = PARTIAL_EVERY_NS
        self._last_frame_ns = 0
        self._closed = False

    async def push(self, frame: AudioFrame) -> None:
        """Take one frame; emit a partial every 300 ms of audio."""
        length_ns = round(frame.duration_ms * 1_000_000)
        start, end = frame.t_mono_ns, frame.t_mono_ns + length_ns
        if self._stretches and start - self._stretches[-1][1] < STRETCH_GAP_NS:
            self._stretches[-1][1] = max(self._stretches[-1][1], end)
        else:
            self._stretches.append([start, end])
        self._last_frame_ns = start
        self._pushed_ns += length_ns
        if self._pushed_ns >= self._next_partial_ns:
            self._next_partial_ns += PARTIAL_EVERY_NS
            await self._events.put(self._event("partial", self._words(use=False)))

    async def finalize(self) -> ASREvent:
        """Return this turn's one final and reset for the next turn."""
        final = self._event("final", self._words(use=True))
        await self._events.put(final)
        self._turn_id += 1
        self._stretches = []
        self._pushed_ns = 0
        self._next_partial_ns = PARTIAL_EVERY_NS
        return final

    def _event(self, kind: Literal["partial", "final"], text: str) -> ASREvent:
        return ASREvent(
            kind=kind,
            text=text,
            t_mono_ns=self._last_frame_ns,
            turn_id=self._turn_id,
            language=self._language if kind == "final" and text else None,
        )

    def _words(self, *, use: bool) -> str:
        """The words spoken up to the last frame that no earlier turn had."""
        if not self._stretches:
            return ""
        said: list[str] = []
        until = self._stretches[-1][1]
        for heard in self._lines:
            # The agent hears a backchannel and may ignore it; then it is over.
            backchannel = heard.line.kind == "backchannel"
            stretches = self._stretches[-1:] if backchannel else self._stretches
            if not any(a < heard.end_ns and b > heard.start_ns for a, b in stretches):
                continue
            spoken = sum(at <= until for _word, at in heard.words)
            said.extend(word for word, _at in heard.words[heard.used : spoken])
            if use:
                heard.used = max(heard.used, spoken)
        return " ".join(said)

    def events(self) -> AsyncIterator[ASREvent]:
        """Yield partials and finals until :meth:`aclose` (single consumer)."""
        return self._events_iter()

    async def _events_iter(self) -> AsyncIterator[ASREvent]:
        while (event := await self._events.get()) is not None:
            yield event

    async def aclose(self) -> None:
        """End ``events()``; idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._events.full():
            self._events.get_nowait()
        self._events.put_nowait(None)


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
    #: The question to the model whether a caller is in danger; ``None``: not asked.
    danger_question: DangerQuestionPort | None = None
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
    """Deterministic engines for one scenario, with the caller's lines as transcripts."""
    del scenario  # the lines arrive as they are played
    return LoopbackEngines(
        asr=LineASR(),
        llm=llm or ScriptedProvider([]),
        tts=FakeTTS(),
        vad=FakeVAD(energy_threshold=FAKE_VAD_THRESHOLD),
        detector=FakeTurnDetector((1.0,)),
        tools=tools if tools is not None else FakeToolBackend(),
    )


class SpeechTTS(FakeTTS):
    """The fake voice with recorded speech in place of its tone.

    Voice detection ignores a tone, so an echo of the normal fake voice tests
    nothing. This one repeats a clip of real speech for as long as the text
    would take to say.
    """

    #: An ordinary speaking pace, in ms per word.
    MS_PER_WORD: Final = 300.0

    def __init__(self, speech: NDArray[np.int16], *, clock: Clock | None = None) -> None:
        """``speech`` is mono at :attr:`sample_rate`."""
        if not speech.size:
            msg = "the agent's voice needs a clip that isn't empty"
            raise ValueError(msg)
        super().__init__(clock=clock, ms_per_word=self.MS_PER_WORD)
        self._speech = speech

    async def _synthesize(self, text: str, cancel: CancelToken) -> AsyncIterator[AudioFrame]:
        position = 0
        async for frame in super()._synthesize(text, cancel):
            size = len(frame.pcm)
            pcm = np.take(self._speech, np.arange(position, position + size), mode="wrap")
            position += size
            yield replace(frame, pcm=pcm)


def _exported_speech() -> NDArray[np.int16]:
    """A caller's clip from the repo, in a voice the echo scenario doesn't use."""
    import soundfile as sf

    pcm, rate = sf.read(DEFAULT_EXPORT_DIR / ECHO_VOICE_CLIP, dtype="int16")
    return resample(np.asarray(pcm, dtype=np.int16), rate, SpeechTTS.sample_rate)


class ReplayLLM:
    """Recorded answers that remember every request they have no answer for.

    The agent says it can't answer when its model fails, so without this a
    missing recording looks like a poor answer, and some scenarios even pass.
    """

    name = "recorded"

    def __init__(self, inner: LLMProvider) -> None:
        self._inner = inner
        self.missing: list[str] = []

    def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        """The recorded answer to this exact request."""
        return self._stream(messages, tools, cancel)

    async def _stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        from duplex.llm.recorded import RecordedRequestNotFound

        try:
            async for event in self._inner.stream(messages, tools, cancel):
                yield event
        except RecordedRequestNotFound as exc:
            said = next((m.content for m in reversed(messages) if m.role == "user"), "")
            self.missing.append(
                f"no recorded LLM interaction for message {len(messages)} of the call, "
                f"after the caller said {said!r}: {exc}"
            )
            raise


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
    danger_factory: Callable[[], DangerQuestionPort | None] = lambda: None
    #: Whether every caller hears the agent as echo; ``None``: the echo scenarios.
    echo: bool | None = None

    def for_scenario(self, scenario: Scenario) -> LoopbackEngines:
        """One call's engines: its own transcript, voice detector, model and tools."""
        from duplex.tools.clinic_client import ClinicClient

        echo = scenario.family == "echo_leak" if self.echo is None else self.echo
        return LoopbackEngines(
            asr=LineASR(caller_language(scenario.caller_voice)),
            llm=self.llm_factory(),
            tts=SpeechTTS(_exported_speech()) if echo else self.engines.tts,
            vad=self.engines.vad_factory(),
            detector=self.engines.detector,
            tools=ClinicClient(self.clinic_url, today=date.fromisoformat(self.clinic_today)),
            endpointer_config=self.engines.endpointer_config,
            danger_question=self.danger_factory(),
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
    slowdown: float = 1.0,
) -> LiveEngines:
    """Load the detection models and the local language model for a live run.

    ``llm_factory`` replaces the local model (tests). Without it, one short
    answer is generated here from the agent's own prompt and tools, so the
    first call pays neither for the loading nor for reading them. Only the local
    model is asked about danger, with ``slowdown`` times as long to answer.
    """
    from duplex.agent.factory import load_engines
    from duplex.agent.prompts import system_prompt
    from duplex.llm.danger import make_danger_question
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
    # A replay doesn't ask, so a recording mustn't either.
    asks = llm_factory is None and not recording

    def danger_question() -> DangerQuestionPort | None:
        return make_danger_question(settings, model=llm.model, slowdown=slowdown) if asks else None

    try:
        if llm_factory is None:
            opening = [
                Message(role="system", content=system_prompt(clinic_today)),
                Message(role="user", content="Hello"),
            ]
            async for _event in local_model(max_tokens=8).stream(
                opening, list(TOOL_SPECS), CancelToken()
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
        danger_factory=danger_question,
    )


class SlowClock:
    """Real time, slowed down: one second on it takes ``factor`` seconds.

    A call in one process gets every pause, limit and audio frame from its
    clock. So on a computer that is ``factor`` times too slow for the language
    model, a call on this clock goes as it would on a fast one. What the agent
    says and does can be judged there, but not how fast it is.
    """

    def __init__(self, factor: float) -> None:
        if factor < 1:
            msg = f"a clock can only be slowed down (got {factor})"
            raise ValueError(msg)
        self.factor = factor
        self._real = MonotonicClock()

    def now_ns(self) -> int:
        return round(self._real.now_ns() / self.factor)

    async def sleep(self, seconds: float) -> None:
        await self._real.sleep(seconds * self.factor)

    async def sleep_until(self, t_ns: int) -> None:
        await self.sleep((t_ns - self.now_ns()) / 1_000_000_000)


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
        echo: bool | None = None,
        server_aec: bool | None = None,
    ) -> None:
        """``echo`` and ``server_aec`` change the scenario's and the agent's own setting."""
        self._clock = clock
        self._echo = echo
        self._server_aec = server_aec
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

    def _with_echo_setting(self, config: SessionConfig) -> SessionConfig:
        if self._server_aec is None:
            return config
        return replace(config, server_aec=self._server_aec)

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
        config = self._with_echo_setting(config)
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
            danger_question=engines.danger_question,
        )
        on_line = engines.asr.line_played if isinstance(engines.asr, LineASR) else None
        outcome = await self._drive(
            session, caller, scenario, synth, turn_source, hearer, timeout_s, on_line
        )
        call = self._call(scenario, outcome, session, transport, caller, session_id)
        if isinstance(engines.llm, ReplayLLM) and engines.llm.missing:
            # What follows a missing answer says nothing about the agent.
            call.record.ended_reason = "error"
            call.record.errors[:0] = engines.llm.missing
        return call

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
        except ImportError as exc:  # pragma: no cover - the factory is always installed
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
            config=self._with_echo_setting(
                self._session_config
                or replace(
                    engines_set.session_config, session_id=session_id, today_iso=resolve_today()
                )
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
        on_line: Callable[[PlayedLine], None] | None = None,
    ) -> DriverOutcome:
        driver = ScenarioDriver(
            scenario,
            synth,
            self._clock,
            timeout_s=timeout_s,
            turn_source=turn_source,
            hearer=hearer,
            echo=self._echo,
            on_line=on_line,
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
