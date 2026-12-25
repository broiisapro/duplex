"""The scenario driver: caller speech timing, agent listening, call records.

One :class:`ScenarioDriver` runs one scenario over any caller channel that
implements :class:`CallerChannel` (LiveKit or in-process loopback). It owns the
caller's outbound clock and the caller-side ground truth:

* a single sender task paces 16 kHz frames from a fixed start time plus frame
  index -- never by sleeping a fixed amount after the previous send -- so a slow
  frame cannot accumulate drift. Every frame handed to the channel is counted,
  and frames later than their deadline are counted;
* scenario timing directives are resolved against the **received agent audio**
  (level above -45 dBFS, 20 ms frames): ``interrupt_after_agent_audio_ms`` and
  ``backchannel_at_agent_audio_ms`` from the start of the current agent speech
  run, ``after_agent_silence_ms`` from the end of the last voiced frame;
* an injected utterance's ground truth is its own samples: ``first_sample_ns``
  and ``last_sample_ns`` are computed from the schedule and the clip's exact
  speech bounds (50 ms digital-silence pads), never from VAD output;
* every received agent frame and every server event is recorded on the caller's
  clock. Server timestamps inside ``turn.metrics`` are stored as received, and
  are never subtracted from caller times.

The driver also segments the agent's audio into utterances (runs of voiced
frames separated by at least :data:`AGENT_SILENCE_HANGOVER_MS`). Those spans
carry the agent's ``agent.text`` chunks and are what the persona caller hears
(ASR on the real audio, or the text events when ``--caller-hears text``).

The driver never raises for a failed call: an exception or the timeout becomes
``ended_reason`` plus an entry in ``errors``, so one broken scenario cannot
abort a suite run.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from duplex.audio.frames import frame_dbfs
from duplex.audio.resample import resample
from duplex.core.clock import Clock
from duplex.core.events import (
    AgentStateEvent,
    AgentTextEvent,
    ClientEvent,
    ClientHelloEvent,
    ServerEvent,
    SessionEndEvent,
    SessionReadyEvent,
    TranscriptFinalEvent,
)
from duplex.core.types import AudioFrame
from duplex.schemas.scenario import Scenario, ScenarioTurn
from duplex_eval.noise import mix, noise_from_spec
from duplex_eval.records import InjectedUtterance, ReceivedFrame
from duplex_eval.synth import CallerClip, CallerSynthesizer

__all__ = [
    "AGENT_SILENCE_HANGOVER_MS",
    "ANSWER_PATIENCE_MS",
    "DEFAULT_TIMEOUT_S",
    "ECHO_DELAY_MS",
    "ECHO_GAIN_DB",
    "READY_GRACE_MS",
    "TAIL_SILENCE_MS",
    "AgentUtterance",
    "CallerChannel",
    "DriverOutcome",
    "Hearer",
    "InjectedUtterance",
    "PlannedTurn",
    "PlayedLine",
    "ReceivedFrame",
    "ScenarioDriver",
    "TurnContext",
    "TurnSource",
    "UtteranceKind",
]

#: Caller-side frame: 20 ms at 16 kHz.
FRAME_SAMPLES: Final = 320
FRAME_NS: Final = 20_000_000
SAMPLE_RATE: Final = 16_000
#: Agent-side inbound rate.
AGENT_SAMPLE_RATE: Final = 24_000
#: A frame at or below this level counts as silence (PRD -45 dBFS rule).
SPEECH_THRESHOLD_DBFS: Final = -45.0
#: Silence needed to close an agent speech run (bridges 20 ms dropouts).
AGENT_SILENCE_HANGOVER_MS: Final = 100.0
#: After the last turn has been answered, hang up when it stays quiet this long.
TAIL_SILENCE_MS: Final = 1_500.0
#: How long the caller waits for an answer to begin before giving up on it.
ANSWER_PATIENCE_MS: Final = 10_000.0
#: Default whole-call timeout.
DEFAULT_TIMEOUT_S: Final = 120.0
#: If the agent never becomes audible after ``session.ready``, start turn 1
#: anyway after this long (the disclosure may have been missed while joining).
READY_GRACE_MS: Final = 3_000.0
#: Noise-only scenario turns transmit this much noise.
NOISE_TURN_MS: Final = 1_000.0
#: Chunks may reach the caller slightly outside their audio span.
CHUNK_GRACE_MS: Final = 200.0
#: Echo-leak mix (the PRD's acoustic echo scenario).
ECHO_GAIN_DB: Final = -20.0
ECHO_DELAY_MS: Final = 60.0
#: Agent audio this much late is uneven arrival, not a pause in its speech.
ECHO_JITTER_SAMPLES: Final = round(0.04 * SAMPLE_RATE)

type UtteranceKind = Literal["turn", "interruption", "backchannel", "noise"]


@dataclass(frozen=True, slots=True)
class AgentUtterance:
    """A run of agent speech: its audio, its text chunks and caller-clock bounds."""

    start_ns: int
    end_ns: int
    pcm: NDArray[np.int16]
    chunks: tuple[AgentTextEvent, ...] = ()

    @property
    def text(self) -> str:
        """The concatenated text of the played chunks."""
        return " ".join(chunk.text for chunk in self.chunks if chunk.played).strip()

    @property
    def all_text(self) -> str:
        """Every chunk text, including chunks the agent marked unplayed."""
        return " ".join(chunk.text for chunk in self.chunks).strip()


@dataclass
class DriverOutcome:
    """Everything the caller side observed during one scenario."""

    utterances: list[InjectedUtterance] = field(default_factory=list)
    frames: list[ReceivedFrame] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    agent_pcm: NDArray[np.int16] = field(default_factory=lambda: np.empty(0, dtype=np.int16))
    agent_sample_rate: int = AGENT_SAMPLE_RATE
    agent_utterances: list[AgentUtterance] = field(default_factory=list)
    ended_reason: str = "completed"
    errors: list[str] = field(default_factory=list)
    session_id: str = ""
    sent_frames: int = 0
    late_frames: int = 0

    @property
    def late_frame_rate(self) -> float:
        """Fraction of sent frames that went out after their deadline."""
        return self.late_frames / self.sent_frames if self.sent_frames else 0.0


class CallerChannel(Protocol):
    """The transport-specific caller end the driver drives.

    ``send_audio`` accepts exact 20 ms 16 kHz frames; ``received_audio`` yields
    24 kHz frames stamped with the caller-clock receipt time; ``events`` yields
    parsed server events from the data channel. ``send_event`` is the other
    direction, for what a browser tells the agent.
    """

    async def send_audio(self, frame: AudioFrame) -> None: ...

    async def send_event(self, event: ClientEvent) -> None: ...

    def received_audio(self) -> AsyncIterator[AudioFrame]: ...

    def events(self) -> AsyncIterator[ServerEvent]: ...


@dataclass(frozen=True, slots=True)
class PlannedTurn:
    """One caller utterance plus its timing directive (scenario turn or persona)."""

    text: str
    kind: UtteranceKind = "turn"
    after_agent_silence_ms: int | None = None
    interrupt_after_agent_audio_ms: int | None = None
    backchannel_at_agent_audio_ms: int | None = None
    noise: str | None = None


@dataclass(frozen=True, slots=True)
class PlayedLine:
    """A caller line at the moment it is scheduled, before its first frame."""

    text: str
    kind: UtteranceKind
    #: Capture time of the clip's first sample, on the clock of the sent frames.
    start_ns: int
    clip: CallerClip


@dataclass(frozen=True, slots=True)
class TurnContext:
    """What a dynamic (persona) turn source knows before producing the next turn."""

    index: int
    heard_text: str
    agent_text: str
    elapsed_s: float


#: Given the last agent utterance the caller heard, produce the next turn
#: (``None`` ends the call). Scripted scenarios use their fixed turn list.
type TurnSource = Callable[[TurnContext], Awaitable[PlannedTurn | None]]

#: Transcribe one agent utterance for the caller (ASR in audio mode).
type Hearer = Callable[[NDArray[np.int16], int], Awaitable[str]]


def _turn_from_scenario(turn: ScenarioTurn) -> PlannedTurn:
    if turn.interrupt_after_agent_audio_ms is not None:
        kind: UtteranceKind = "interruption"
    elif turn.backchannel_at_agent_audio_ms is not None:
        kind = "backchannel"
    elif not turn.say.strip():
        kind = "noise"
    else:
        kind = "turn"
    return PlannedTurn(
        text=turn.say,
        kind=kind,
        after_agent_silence_ms=turn.after_agent_silence_ms,
        interrupt_after_agent_audio_ms=turn.interrupt_after_agent_audio_ms,
        backchannel_at_agent_audio_ms=turn.backchannel_at_agent_audio_ms,
        noise=turn.noise,
    )


class _DriverDone(Exception):
    """Internal: the script finished and the task group should tear down."""


@dataclass(slots=True)
class _Injection:
    start_frame: int
    pcm: NDArray[np.int16]
    done: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def end_frame(self) -> int:
        return self.start_frame + math.ceil(self.pcm.size / FRAME_SAMPLES)


@dataclass
class _RunState:
    started_ns: int
    t0_ns: int
    agent16_capacity: int
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    version: int = 0

    ready_ns: int | None = None
    ended_ns: int | None = None
    ended_reason: str = "completed"
    session_id: str = ""
    errors: list[str] = field(default_factory=list)

    frames: list[ReceivedFrame] = field(default_factory=list)
    frame_parts: list[NDArray[np.int16]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    chunk_events: list[tuple[int, AgentTextEvent]] = field(default_factory=list)
    agent_utterances: list[AgentUtterance] = field(default_factory=list)
    injected: list[InjectedUtterance] = field(default_factory=list)

    next_frame: int = 0
    last_injection_end_ns: int | None = None
    #: When the caller finished the turn that still has no answer.
    unanswered_since_ns: int | None = None
    #: The agent said it is thinking, speaking or paused, and hasn't said it is done.
    agent_busy: bool = False
    sent_frames: int = 0
    late_frames: int = 0
    injections: list[_Injection] = field(default_factory=list)

    agent16: NDArray[np.int16] = field(init=False)
    agent16_len: int = 0

    # Agent speech-run tracking (caller-clock ns, from received frames).
    run_start_ns: int | None = None
    #: Like ``run_start_ns``, but kept after the run ends.
    last_run_start_ns: int | None = None
    run_start_frame: int | None = None
    last_voiced_end_ns: int | None = None
    last_voiced_frame: int | None = None
    #: Caller turns the agent committed, which is what ``max_turns`` limits.
    committed_turns: int = 0

    def __post_init__(self) -> None:
        self.agent16 = np.zeros(self.agent16_capacity, dtype=np.int16)

    def wake_now(self) -> None:
        """Notify every waiter without a lost-wakeup race."""
        self.version += 1
        self.wake.set()
        self.wake = asyncio.Event()

    def note_ready(self, t_ns: int) -> None:
        if self.ready_ns is None:
            self.ready_ns = t_ns

    def note_end(self, reason: str, t_ns: int) -> None:
        if not self.finished.is_set():
            self.ended_reason = reason
            self.ended_ns = t_ns
            self.finished.set()
            self.wake_now()

    def write_agent16(self, pcm: NDArray[np.int16], t_ns: int) -> None:
        """Keep what the agent said at the time it arrived, for the echo.

        No audio arrives while the agent is silent, so the gaps count. A frame
        that is only a little late follows the one before it without a hole.
        """
        start = round((t_ns - self.t0_ns) * SAMPLE_RATE / 1_000_000_000)
        if start - self.agent16_len <= ECHO_JITTER_SAMPLES:
            start = self.agent16_len
        end = min(start + pcm.size, self.agent16.size)
        if end <= start:
            return
        self.agent16[start:end] = pcm[: end - start]
        self.agent16_len = end

    def outcome(self) -> DriverOutcome:
        agent_pcm = (
            np.concatenate(self.frame_parts) if self.frame_parts else np.empty(0, dtype=np.int16)
        )
        return DriverOutcome(
            utterances=list(self.injected),
            frames=list(self.frames),
            events=list(self.events),
            agent_pcm=agent_pcm,
            agent_utterances=list(self.agent_utterances),
            ended_reason=self.ended_reason,
            errors=list(self.errors),
            session_id=self.session_id,
            sent_frames=self.sent_frames,
            late_frames=self.late_frames,
        )


def _reasons(exc: BaseException) -> list[str]:
    """What went wrong; a group of tasks only says that something did."""
    if isinstance(exc, BaseExceptionGroup):
        return [reason for inner in exc.exceptions for reason in _reasons(inner)]
    cause = f" ({type(exc.__cause__).__name__}: {exc.__cause__})" if exc.__cause__ else ""
    return [f"{type(exc).__name__}: {exc}{cause}"]


class ScenarioDriver:
    """Drive one scenario over a caller channel.

    Scripted mode (default) sends ``scenario.turns`` in order, each after its
    timing directive. Dynamic mode (``turn_source`` set) asks the source for the
    next utterance after each agent utterance the caller heard, which is how
    :mod:`duplex_eval.personas` plays a goal-driven caller.

    The driver never closes the channel; the caller owns the transport.
    """

    def __init__(
        self,
        scenario: Scenario,
        synth: CallerSynthesizer,
        clock: Clock,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        turn_source: TurnSource | None = None,
        hearer: Hearer | None = None,
        tail_silence_ms: float = TAIL_SILENCE_MS,
        echo: bool | None = None,
        echo_gain_db: float = ECHO_GAIN_DB,
        echo_delay_ms: float = ECHO_DELAY_MS,
        on_line: Callable[[PlayedLine], None] | None = None,
    ) -> None:
        self._scenario = scenario
        self._synth = synth
        self._clock = clock
        self._timeout_s = timeout_s
        self._turn_source = turn_source
        self._hearer = hearer
        self._on_line = on_line
        self._tail_ns = int(tail_silence_ms * 1_000_000)
        self._echo = scenario.family == "echo_leak" if echo is None else echo
        self._echo_gain = 10.0 ** (echo_gain_db / 20.0)
        self._echo_delay_samples = round(echo_delay_ms * SAMPLE_RATE / 1000.0)
        self._clips: dict[tuple[str, str], CallerClip] = {}

    # -- public --------------------------------------------------------------

    async def run(self, channel: CallerChannel) -> DriverOutcome:
        """Run the scenario; scenario failures are recorded, never raised."""
        now = self._clock.now_ns()
        capacity = int(self._timeout_s * SAMPLE_RATE) + 2 * SAMPLE_RATE
        state = _RunState(started_ns=now, t0_ns=now, agent16_capacity=capacity)
        try:
            await self._run_group(channel, state)
        except TimeoutError:
            state.ended_reason = "timeout"
            state.errors.append(f"scenario timed out after {self._timeout_s:.0f}s")
        except Exception as exc:  # a failed call becomes a record, not a crash
            state.ended_reason = "error"
            state.errors.extend(_reasons(exc))
        return state.outcome()

    # -- task group ----------------------------------------------------------

    async def _run_group(self, channel: CallerChannel, state: _RunState) -> None:
        try:
            async with asyncio.timeout(self._timeout_s):
                if self._echo:
                    # A browser that leaves the echo in says so, and only then
                    # may the agent cancel it.
                    await channel.send_event(
                        ClientHelloEvent(
                            session_id="eval", seq=0, ua="duplex-eval", aec=False, headphones=False
                        )
                    )
                async with asyncio.TaskGroup() as group:
                    group.create_task(self._sender(channel, state), name="caller-sender")
                    group.create_task(self._read_audio(channel, state), name="caller-audio")
                    group.create_task(self._read_events(channel, state), name="caller-events")
                    await self._script(channel, state)
                    raise _DriverDone
        except* _DriverDone:
            pass

    async def _script(self, channel: CallerChannel, state: _RunState) -> None:
        if self._turn_source is None:
            for index, scenario_turn in enumerate(self._scenario.turns):
                planned = _turn_from_scenario(scenario_turn)
                await self._await_trigger(planned, state)
                if state.finished.is_set():
                    return
                await self._inject(planned, index, state)
            await self._wait_tail(state)
            if not state.finished.is_set():
                state.note_end("turns_exhausted", self._clock.now_ns())
            return

        heard = await self._wait_for_agent_utterance(state, first=True)
        for index in range(self._scenario.max_turns):
            if state.finished.is_set():
                return
            context = TurnContext(
                index=index,
                heard_text=await self._hear(heard),
                agent_text=heard.text,
                elapsed_s=(self._clock.now_ns() - state.started_ns) / 1e9,
            )
            dynamic_turn = await self._turn_source(context)
            if dynamic_turn is None:
                state.note_end("goal_reached", self._clock.now_ns())
                return
            await self._inject(dynamic_turn, index, state)
            if state.finished.is_set():
                return
            heard = await self._wait_for_agent_utterance(state)
        state.note_end("turns_exhausted", self._clock.now_ns())

    async def _hear(self, utterance: AgentUtterance) -> str:
        if self._hearer is None or utterance.pcm.size == 0:
            return utterance.text
        return await self._hearer(utterance.pcm, AGENT_SAMPLE_RATE)

    # -- outbound sender -----------------------------------------------------

    async def _sender(self, channel: CallerChannel, state: _RunState) -> None:
        while not state.finished.is_set():
            frame_index = state.next_frame
            deadline = state.t0_ns + frame_index * FRAME_NS
            await self._clock.sleep_until(deadline)
            if state.finished.is_set():
                return
            pcm = self._build_frame(frame_index, state)
            await channel.send_audio(
                AudioFrame(
                    pcm=pcm,
                    sample_rate=SAMPLE_RATE,
                    t_mono_ns=deadline,
                    turn_id=None,
                )
            )
            state.next_frame = frame_index + 1
            state.sent_frames += 1
            if self._clock.now_ns() > deadline:
                state.late_frames += 1
            self._complete_injections(state)
            # The received stream may simply stop when the agent stops playing
            # (no silence frames arrive), so close a speech run on the clock.
            self._maybe_close_run(state)
            state.wake_now()

    def _build_frame(self, frame_index: int, state: _RunState) -> NDArray[np.int16]:
        out = np.zeros(FRAME_SAMPLES, dtype=np.int32)
        if self._echo:
            start = frame_index * FRAME_SAMPLES - self._echo_delay_samples
            if 0 <= start < state.agent16_len:
                end = min(start + FRAME_SAMPLES, state.agent16_len)
                chunk = state.agent16[start:end].astype(np.float64) * self._echo_gain
                out[: end - start] += np.rint(chunk).astype(np.int32)
        for injection in state.injections:
            offset = (frame_index - injection.start_frame) * FRAME_SAMPLES
            if offset < 0 or offset >= injection.pcm.size:
                continue
            chunk = injection.pcm[offset : offset + FRAME_SAMPLES]
            out[: chunk.size] += chunk.astype(np.int32)
        return np.clip(out, -32768, 32767).astype(np.int16)

    def _complete_injections(self, state: _RunState) -> None:
        pending: list[_Injection] = []
        for injection in state.injections:
            if injection.end_frame <= state.next_frame:
                injection.done.set()
            else:
                pending.append(injection)
        state.injections = pending

    async def _inject(
        self,
        planned: PlannedTurn,
        index: int,
        state: _RunState,
    ) -> None:
        if state.finished.is_set():
            return
        clip: CallerClip | None = None
        if planned.kind == "noise" or not planned.text.strip():
            noise_spec = planned.noise or "pink@-30dB"
            n_samples = round(NOISE_TURN_MS * SAMPLE_RATE / 1000.0)
            pcm = noise_from_spec(noise_spec, n_samples, seed=self._scenario.seed + index)
        else:
            clip = await self._clip_for(planned.text)
            pcm = clip.pcm
            if planned.noise:
                noise = noise_from_spec(planned.noise, pcm.size, seed=self._scenario.seed + index)
                pcm = mix(pcm, noise)
        desired = self._frame_for_now(state)
        start_frame = max(state.next_frame + 1, desired)
        injection = _Injection(start_frame=start_frame, pcm=pcm)
        state.injections.append(injection)
        if clip is None:
            first = last = state.t0_ns + start_frame * FRAME_NS
        else:
            if self._on_line is not None:
                self._on_line(
                    PlayedLine(
                        text=planned.text,
                        kind=planned.kind,
                        start_ns=state.t0_ns + start_frame * FRAME_NS,
                        clip=clip,
                    )
                )
            first = (
                state.t0_ns
                + ((start_frame * FRAME_SAMPLES + clip.speech_start_sample) * 1_000_000_000)
                // SAMPLE_RATE
            )
            last = (
                state.t0_ns
                + ((start_frame * FRAME_SAMPLES + clip.speech_end_sample - 1) * 1_000_000_000)
                // SAMPLE_RATE
            )
        state.injected.append(
            InjectedUtterance(
                index=index,
                text=planned.text,
                kind=planned.kind,
                first_sample_ns=first,
                last_sample_ns=last,
            )
        )
        while not injection.done.is_set() and not state.finished.is_set():
            await self._wait_change(state)
        if injection.done.is_set():
            state.last_injection_end_ns = self._clock.now_ns()
            if planned.kind in ("turn", "interruption"):
                state.unanswered_since_ns = state.last_injection_end_ns
            state.wake_now()

    async def _clip_for(self, text: str) -> CallerClip:
        key = (text, self._scenario.caller_voice)
        clip = self._clips.get(key)
        if clip is None:
            clip = await self._synth.synthesize(text, self._scenario.caller_voice)
            self._clips[key] = clip
        return clip

    def _frame_for_now(self, state: _RunState) -> int:
        elapsed = self._clock.now_ns() - state.t0_ns
        return max(0, (elapsed + FRAME_NS - 1) // FRAME_NS)

    # -- inbound readers -----------------------------------------------------

    async def _read_audio(self, channel: CallerChannel, state: _RunState) -> None:
        async for frame in channel.received_audio():
            if state.finished.is_set():
                return
            level = frame_dbfs(frame)
            frame_index = len(state.frame_parts)
            state.frames.append(
                ReceivedFrame(
                    t_ns=frame.t_mono_ns,
                    rms_dbfs=level,
                    n_samples=len(frame.pcm),
                    sample_rate=frame.sample_rate,
                )
            )
            state.frame_parts.append(frame.pcm)
            if self._echo and frame.sample_rate == AGENT_SAMPLE_RATE:
                state.write_agent16(
                    resample(frame.pcm, AGENT_SAMPLE_RATE, SAMPLE_RATE), frame.t_mono_ns
                )
            self._on_agent_audio(frame.t_mono_ns, level, frame_index, state)
            state.wake_now()

    def _on_agent_audio(self, t_ns: int, level: float, frame_index: int, state: _RunState) -> None:
        if level > SPEECH_THRESHOLD_DBFS:
            if state.run_start_ns is None:
                state.run_start_ns = t_ns
                state.last_run_start_ns = t_ns
                state.run_start_frame = frame_index
            state.last_voiced_end_ns = t_ns + FRAME_NS
            state.last_voiced_frame = frame_index
            return
        if state.run_start_ns is None or state.last_voiced_end_ns is None:
            return
        if t_ns - state.last_voiced_end_ns < int(AGENT_SILENCE_HANGOVER_MS * 1_000_000):
            return
        self._close_agent_run(state)

    def _close_agent_run(self, state: _RunState) -> None:
        if state.run_start_frame is None or state.last_voiced_frame is None:
            return
        start_ns = state.run_start_ns or 0
        end_ns = state.last_voiced_end_ns or 0
        pcm = np.concatenate(state.frame_parts[state.run_start_frame : state.last_voiced_frame + 1])
        grace_ns = int(CHUNK_GRACE_MS * 1_000_000)
        chunks = tuple(
            event
            for received_ns, event in state.chunk_events
            if start_ns - grace_ns <= received_ns <= end_ns + grace_ns
        )
        state.agent_utterances.append(
            AgentUtterance(start_ns=start_ns, end_ns=end_ns, pcm=pcm, chunks=chunks)
        )
        state.run_start_ns = None
        state.run_start_frame = None
        state.last_voiced_frame = None
        state.wake_now()

    def _maybe_close_run(self, state: _RunState) -> None:
        if state.run_start_ns is None or state.last_voiced_end_ns is None:
            return
        hangover_ns = int(AGENT_SILENCE_HANGOVER_MS * 1_000_000)
        if self._clock.now_ns() - state.last_voiced_end_ns >= hangover_ns:
            self._close_agent_run(state)

    async def _read_events(self, channel: CallerChannel, state: _RunState) -> None:
        async for event in channel.events():
            if state.finished.is_set():
                return
            t_ns = self._clock.now_ns()
            state.events.append({"t_ns": t_ns, "event": event.model_dump(mode="json")})
            state.session_id = event.session_id
            if isinstance(event, SessionReadyEvent):
                state.note_ready(t_ns)
            elif isinstance(event, AgentTextEvent):
                state.chunk_events.append((t_ns, event))
            elif isinstance(event, AgentStateEvent):
                state.agent_busy = event.state in ("thinking", "speaking", "paused")
            elif isinstance(event, TranscriptFinalEvent):
                state.committed_turns += 1
                if state.committed_turns > self._scenario.max_turns:
                    state.note_end("max_turns", t_ns)
                    return
            elif isinstance(event, SessionEndEvent):
                state.note_end(event.reason, t_ns)
                return
            state.wake_now()

    # -- timing directives ---------------------------------------------------

    async def _await_trigger(self, planned: PlannedTurn, state: _RunState) -> None:
        if planned.interrupt_after_agent_audio_ms is not None:
            await self._await_agent_offset(planned.interrupt_after_agent_audio_ms, state)
        elif planned.backchannel_at_agent_audio_ms is not None:
            await self._await_agent_offset(planned.backchannel_at_agent_audio_ms, state)
        else:
            await self._await_agent_silence(planned.after_agent_silence_ms or 0, state)

    async def _await_agent_offset(self, offset_ms: int, state: _RunState) -> None:
        offset_ns = int(offset_ms * 1_000_000)
        while not state.finished.is_set():
            if self._answer_pending(state):
                if self._gave_up(state, self._clock.now_ns()):
                    return
            elif self._agent_spoke_since_caller(state):
                target = (state.run_start_ns or 0) + offset_ns
                if self._clock.now_ns() >= target:
                    return
            await self._wait_change(state)

    async def _await_agent_silence(self, silence_ms: int, state: _RunState) -> None:
        silence_ns = int(silence_ms * 1_000_000)
        grace_ns = int(READY_GRACE_MS * 1_000_000)
        while not state.finished.is_set():
            now = self._clock.now_ns()
            if self._answer_pending(state):
                if self._gave_up(state, now):
                    return
            elif state.last_voiced_end_ns is not None:
                if now >= state.last_voiced_end_ns + silence_ns and self._agent_done(state, now):
                    return
            elif state.ready_ns is not None and now - state.ready_ns >= grace_ns:
                # The disclosure was probably missed while joining; speak anyway.
                return
            await self._wait_change(state)

    async def _wait_tail(self, state: _RunState) -> None:
        while not state.finished.is_set():
            now = self._clock.now_ns()
            if self._answer_pending(state):
                if self._gave_up(state, now):
                    return
            elif state.run_start_ns is None:
                quiet_since = max(
                    state.started_ns,
                    state.last_injection_end_ns or 0,
                    state.last_voiced_end_ns or 0,
                )
                if now >= quiet_since + self._tail_ns and self._agent_done(state, now):
                    return
            await self._wait_change(state)

    def _answer_pending(self, state: _RunState) -> bool:
        """True while the agent hasn't answered the caller's last real turn.

        Backchannels and noise ask for nothing, so they never start a wait.
        """
        since = state.unanswered_since_ns
        if since is None:
            return False
        # Speech that began before the caller finished is not the answer.
        answered = state.last_run_start_ns is not None and state.last_run_start_ns > since
        if answered:
            state.unanswered_since_ns = None
        return not answered

    def _gave_up(self, state: _RunState, now: int) -> bool:
        """Stop waiting for an answer that never came, and say so in the record."""
        since = state.unanswered_since_ns
        if since is None or now < since + int(ANSWER_PATIENCE_MS * 1_000_000):
            return False
        self._note_unanswered(state, "answer")
        state.unanswered_since_ns = None
        return True

    def _agent_done(self, state: _RunState, now: int) -> bool:
        """False while a quiet agent still has more to say, up to a limit.

        "One moment, let me check." is followed by silence, but a caller waits
        for the rest. The agent's own state says whether there is any.
        """
        if not state.agent_busy or state.last_voiced_end_ns is None:
            return True
        if now < state.last_voiced_end_ns + int(ANSWER_PATIENCE_MS * 1_000_000):
            return False
        self._note_unanswered(state, "finish answering")
        state.agent_busy = False
        return True

    def _note_unanswered(self, state: _RunState, what: str) -> None:
        turn = sum(u.kind in ("turn", "interruption") for u in state.injected)
        state.errors.append(
            f"the agent didn't {what} caller turn {turn} within {ANSWER_PATIENCE_MS / 1000:.0f} s"
        )

    def _agent_spoke_since_caller(self, state: _RunState) -> bool:
        """True when the current/last agent speech began after the caller's last turn."""
        if state.last_injection_end_ns is None:
            return True
        if state.run_start_ns is not None:
            return state.run_start_ns > state.last_injection_end_ns
        return (
            state.last_voiced_end_ns is not None
            and state.last_voiced_end_ns > state.last_injection_end_ns
        )

    async def _wait_for_agent_utterance(
        self, state: _RunState, *, first: bool = False
    ) -> AgentUtterance:
        target = 1 if first else len(state.agent_utterances) + 1
        grace_ns = int(READY_GRACE_MS * 1_000_000)
        while not state.finished.is_set():
            if len(state.agent_utterances) >= target:
                return state.agent_utterances[target - 1]
            if (
                first
                and state.ready_ns is not None
                and self._clock.now_ns() - state.ready_ns >= grace_ns
            ):
                return AgentUtterance(
                    start_ns=state.ready_ns,
                    end_ns=state.ready_ns,
                    pcm=np.empty(0, dtype=np.int16),
                )
            await self._wait_change(state)
        return AgentUtterance(
            start_ns=state.started_ns,
            end_ns=state.ended_ns or state.started_ns,
            pcm=np.empty(0, dtype=np.int16),
        )

    async def _wait_change(self, state: _RunState) -> None:
        version = state.version
        event = state.wake
        if state.finished.is_set() or state.version != version:
            return
        await event.wait()
