"""The agent session loop: one response per committed user turn.

``AgentSession`` wires the frozen components of PRD section 9 into one
structured-concurrency pipeline: inbound 16 kHz frames fan out to the VAD, the
endpointer and (while a user turn is open) the streaming ASR; an
``EndOfTurn`` commits the turn, finalizes the transcript, records it in the
:class:`~duplex.agent.history.History`, streams the LLM through the
``SentenceChunker``, synthesizes and paces each chunk through
:class:`~duplex.agent.playback.Playback`, and returns to ``listening`` when the
audio has played. ``agent.state``, ``transcript.*`` and ``agent.text`` events
go out on the data channel as they happen.

Invariants this module owns:

* **exactly one response per committed user turn** (FR-1.10): the EOT reader
  is the only producer of committed turns and it resolves once per turn; if a
  new turn commits while a response is still in flight, the old response is
  torn down before the new one starts;
* **the first utterance of every session is the AI disclosure**, spoken via
  TTS and recorded in history, and ``session.ready`` carries it (FR-1.27).
  The disclosure waits for the caller's first inbound frame or
  ``client.hello``: a data message to a room with no caller is lost, so the session never
  speaks into an empty room and ends with ``caller_never_joined`` after 20
  seconds when nobody arrives;
* **``turn.metrics`` for every turn**, complete or interrupted, with only the
  stages the tracer measured (the wire model omits unknown stages) and the
  barge-in's ``server_pause_ms`` when one paused the turn;
* **structured concurrency**: every producer is a task in the session's
  ``TaskGroup`` and every turn worker is its own ``TaskGroup``, so a close (or
  a hard-cancelled turn) cancels the subtree deterministically within the
  configured teardown budget;
* **bounded queues**: the internal queues are fixed-capacity and count drops,
  and the LLM-to-TTS queue bound is enforced with a semaphore before a
  synthesis task is created.

Barge-in (issue #70) and the tool/guardrail flow (issue #71) extend this
module; this revision ships the core loop and its extension points.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from duplex.agent.bargein import (
    BargeIn,
    decide_at_speech_end,
    may_still_be_backchannel,
    whose_words,
)
from duplex.agent.claims import (
    claims_only_confirmed_changes,
    claims_only_kinds,
    is_completion_claim,
)
from duplex.agent.config import SessionConfig, resolve_today_iso
from duplex.agent.danger import is_no_answer_yet, without_asking_back
from duplex.agent.history import History
from duplex.agent.playback import Playback
from duplex.agent.ports import (
    DangerQuestionPort,
    EndOfTurnPort,
    EndpointerPort,
    Multilingual,
    NullTracer,
    ToolPolicyPort,
    Tracer,
    TurnMetricsData,
)
from duplex.agent.prompts import (
    fixed_texts,
    system_prompt,
)
from duplex.agent.speculative import EarlyReply, same_words
from duplex.agent.state import StateChange, TurnStateMachine
from duplex.agent.tools_loop import (
    mask_args,
    parse_tool_args,
    summarize_error,
    summarize_result,
    tool_error_content,
    tool_result_content,
)
from duplex.audio.aec import EchoCanceller
from duplex.core.cancel import CancelToken
from duplex.core.clock import Clock
from duplex.core.events import (
    AgentStateEvent,
    AgentTextEvent,
    ClientEvent,
    ClientHelloEvent,
    ConsentUpdateEvent,
    GuardrailEvent,
    ServerEvent,
    SessionEndEvent,
    SessionReadyEvent,
    StagesMs,
    ToolCallMadeEvent,
    ToolResultEvent,
    TranscriptFinalEvent,
    TranscriptPartialEvent,
    TurnMetricsEvent,
)
from duplex.core.protocols import (
    ASRStream,
    LLMProvider,
    StreamingASR,
    ToolBackend,
    Transport,
    TTSEngine,
    VADEngine,
)
from duplex.core.types import (
    ASREvent,
    AudioFrame,
    LLMEvent,
    Message,
    SpeechEnd,
    SpeechStart,
    TextDelta,
    ToolCall,
    ToolCallEvent,
    ToolError,
    ToolSpec,
    VADEvent,
)
from duplex.tools.guardrails_fr import classify_french
from duplex.tools.past_emergencies import nobody_in_danger
from duplex.tools.policy import TurnContext, classify_user_text, emergency_is_over
from duplex.tools.registry import LOCAL_TOOLS, SLOW_TOOLS, TOOL_SPECS
from duplex.tts import SentenceChunker, voice_for
from duplex.turn.backchannel import BackchannelClassifier

__all__ = ["AgentSession", "EventQueueMetrics"]

logger = logging.getLogger(__name__)

#: Internal bounded-queue capacities; drops are counted, never silent.
OUTBOX_CAPACITY: Final = 256
#: How long a closing session waits for its last messages to be sent.
LAST_MESSAGES_MS: Final = 200
#: The model itself tells the caller to get help. The first sentence often only
#: says that it's an emergency, and the number comes in the next one.
_EMERGENCY_ADVICE: Final = re.compile(
    r"\b(?:911|nine one one|hang up|raccrochez|medical emergency|urgence médicale"
    r"|(?:sounds like|this is|it's) an emergency|c'est une urgence)\b",
    re.IGNORECASE,
)
#: "If this is an emergency, call 911" leaves open whether it is one.
_ONLY_IF: Final = re.compile(r"\b(?:if|unless|in case|si|au cas)\b|\bs'il", re.IGNORECASE)
ASR_QUEUE_CAPACITY: Final = 16
EOT_QUEUE_CAPACITY: Final = 16
CLIENT_QUEUE_CAPACITY: Final = 16
CONTROL_QUEUE_CAPACITY: Final = 16
#: Safety valve: a model that keeps calling tools forever is cut off.
MAX_TOOL_ROUNDS: Final = 8
#: The transport hands over the caller's audio in frames of 20 ms.
INBOUND_FRAME_NS: Final = 20_000_000
#: A short "sure" over at most this much of the agent's last question answers it.
ANSWER_OVERLAP_MS: Final = 1_000
#: How long a session waits for the caller's first frame or ``client.hello``.
#: It starts before the caller has their token, and LiveKit's browser client
#: allows itself 15 s to connect. On a network that loses 5 % of all packets,
#: 5 s were too short for a caller who was already in the room.
CALLER_JOIN_TIMEOUT_MS: Final = 20_000
#: Longest wait for the recogniser's final before the caller is asked to say it
#: again. With several calls at once, a model was waited for up to about 1.1 s.
FINAL_TRANSCRIPT_TIMEOUT_MS: Final = 5_000
#: What the agent can speak, and what it opens the call in.
LANGUAGES: Final = frozenset({"en", "fr"})
DEFAULT_LANGUAGE: Final = "en"
#: Emergency words in English that the French rules match too.
_SAME_IN_BOTH: Final = re.compile(
    r"\b(?:911|ambulances?|convuls(?:ions?|ing|ed)|epipens?|overdoses?|suicide|suicidal)\b",
    re.IGNORECASE,
)
#: How long nothing may move in an agent turn (no word from the model, no tool
#: result, no sound) before the session gives it up and says so.
STUCK_TURN_MS: Final = 10_000
#: How long the caller may stay silent after "Is anyone in danger right now?".
#: Then the emergency text follows: someone in danger may not be able to answer.
DANGER_ANSWER_MS: Final = 8_000
#: Early replies started per caller turn at most. Someone who pauses again and
#: again would otherwise keep the shared model busy with answers nobody hears.
EARLY_REPLIES_PER_TURN: Final = 3
#: After this many pauses or interruptions in a row in which nobody said
#: anything, the agent is taken to hear itself, and its echo is cancelled. With
#: 2, coughs in a row started that wrongly about three times as often.
PAUSES_FOR_NOTHING: Final = 3
#: An echo ends this much after the agent at the latest. The canceller covers 400 ms.
ECHO_TAIL_MS: Final = 500
#: Agent audio the echo canceller may hold beyond the playback lookahead.
ECHO_BACKLOG_SLACK_MS: Final = 200
#: Every stage of the ``StagesMs`` model; only stages the tracer measured are sent.
_METRICS_STAGES: Final = (
    "endpoint",
    "asr_final",
    "eot_decision",
    "llm_ttft",
    "tts_first_audio",
    "first_frame_out",
)
#: Default config singleton (B008: no call in an argument default).
_DEFAULT_CONFIG: Final = SessionConfig()


def _raise_if_cancelled() -> None:
    """Pass on a cancel that arrived while waiting for a helper to be cancelled.

    Suppressing the helper's ``CancelledError`` also hides one that was meant
    for the task that waits, and the session would just go on.
    """
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError


class EventQueueMetrics:
    """Drops on the bounded internal queues."""

    def __init__(self) -> None:
        self.dropped_events = 0
        self.dropped_asr = 0
        self.dropped_eot = 0
        self.dropped_client = 0
        self.dropped_control = 0


#: Tools that change something at the clinic. A call that was sent isn't cut off.
_CHANGING_TOOLS: Final = frozenset({"confirm_booking", "confirm_cancellation"})


@dataclass(frozen=True, slots=True)
class _ToolRequest:
    """One allowed tool call, with what it takes to record its result."""

    turn_id: int
    event: ToolCallEvent
    args: dict[str, Any]
    args_masked: str
    started_ns: int


@dataclass(frozen=True, slots=True)
class _StuckTurn:
    """Control event: nothing has moved for too long in the turn with this token."""

    cancel: CancelToken


@dataclass(frozen=True, slots=True)
class _NoAnswer:
    """Control event: nobody answered the question about danger."""


@dataclass(frozen=True, slots=True)
class _DangerSuspected:
    """Control event: the model sees danger in what the caller said."""


@dataclass(frozen=True, slots=True)
class _BargeInDeadline:
    """Control event: the decision deadline of the current pause passed."""


def introduction(disclosure: str) -> str:
    """The sentence of the greeting that says the caller is talking to an AI."""
    sentences = re.split(r"(?<=[.!?])\s+", disclosure)
    return next(sentence for sentence in sentences if re.search(r"\b(?:AI|IA)\b", sentence))


def only_a_french_emergency(text: str) -> bool:
    """Whether ``text`` is an emergency that can only be French, like "J'étouffe !".

    Such a cry is often too short for the recogniser to name its language.
    """
    return classify_french(_SAME_IN_BOTH.sub(" ", text)) == "emergency"


class AgentSession:
    """One call: the pipeline from inbound frames to paced outbound audio.

    Built against the structural ports in :mod:`duplex.agent.ports`, so the
    real ``Endpointer`` and ``ToolPolicy`` plug in without
    imports between their modules. ``tool_specs``/``slow_tools`` default from
    ``duplex.tools.registry`` when that module is importable and can always be
    passed explicitly (tests and the eval harness do).
    """

    def __init__(
        self,
        transport: Transport,
        vad: VADEngine,
        endpointer: EndpointerPort,
        asr: StreamingASR,
        llm: LLMProvider,
        tts: TTSEngine,
        tools: ToolBackend,
        policy: ToolPolicyPort,
        clock: Clock,
        config: SessionConfig = _DEFAULT_CONFIG,
        tracer: Tracer | None = None,
        *,
        tool_specs: Sequence[ToolSpec] | None = None,
        slow_tools: frozenset[str] | None = None,
        on_recording_changed: Callable[[bool], None] | None = None,
        engines: Mapping[str, str] | None = None,
        danger_question: DangerQuestionPort | None = None,
    ) -> None:
        self._transport = transport
        self._vad = vad
        self._endpointer = endpointer
        self._asr = asr
        self._llm = llm
        self._tts = tts
        self._tools = tools
        self._policy = policy
        self._clock = clock
        self._config = config
        self._tracer: Tracer = tracer if tracer is not None else NullTracer()
        self._engines: dict[str, str] = dict(engines or {})
        self._tool_specs: list[ToolSpec] = (
            list(tool_specs) if tool_specs is not None else list(TOOL_SPECS)
        )
        self._tool_names: frozenset[str] = frozenset(spec.name for spec in self._tool_specs)
        self._slow_tools: frozenset[str] = slow_tools if slow_tools is not None else SLOW_TOOLS
        self._local_tools: frozenset[str] = LOCAL_TOOLS
        self._recording_hook = on_recording_changed

        self._today_iso = resolve_today_iso(config.today_iso)
        self._history = History(system_prompt(self._today_iso))
        #: What the agent speaks: English until a caller's words say otherwise.
        self._language = DEFAULT_LANGUAGE
        self._voice = config.voice
        self._texts = fixed_texts(DEFAULT_LANGUAGE)
        self._machine = TurnStateMachine(listener=self._on_state_change)
        self._playback = Playback(
            transport,
            clock,
            config.playback_lookahead_ms,
            max_chunks=config.chunk_queue_max,
            on_first_frame=self._on_first_frame_out,
            on_frame=self._on_agent_audio,
            on_clear=self._on_agent_audio_cleared,
        )
        #: Set while the server cancels echo for this caller.
        self._echo_canceller: EchoCanceller | None = None
        self._pauses_for_nothing = 0
        self._hears_itself = False
        #: Cancelling wasn't enough, so a sound alone no longer pauses the agent.
        self._needs_words = False
        #: What the agent was saying when words interrupted it that may be its own.
        self._unclear_over: str | None = None
        #: Whether the agent was still speaking when such a sound ended.
        self._sound_ended_over_agent = False
        self._agent_finished_ns: int | None = None
        self._chunker = SentenceChunker(
            clause_min_words=config.clause_min_words,
            first_chunk_max_words=config.first_chunk_max_words,
        )
        self._chunk_slots = asyncio.Semaphore(config.chunk_queue_max)
        self._backchannels = BackchannelClassifier(config.backchannel_max_s)
        self.metrics = EventQueueMetrics()

        self._outbox: asyncio.Queue[ServerEvent | None] = asyncio.Queue(maxsize=OUTBOX_CAPACITY)
        self._asr_q: asyncio.Queue[ASREvent] = asyncio.Queue(maxsize=ASR_QUEUE_CAPACITY)
        self._eot_q: asyncio.Queue[EndOfTurnPort] = asyncio.Queue(maxsize=EOT_QUEUE_CAPACITY)
        self._client_q: asyncio.Queue[ConsentUpdateEvent] = asyncio.Queue(
            maxsize=CLIENT_QUEUE_CAPACITY
        )
        self._ctl_q: asyncio.Queue[object] = asyncio.Queue(maxsize=CONTROL_QUEUE_CAPACITY)
        self._closing_event = asyncio.Event()
        self._group: asyncio.TaskGroup | None = None
        self._asr_stream: ASRStream | None = None
        #: The newest caller audio from while no turn was open, oldest first.
        self._preroll: deque[AudioFrame] = deque()
        self._preroll_held_ms = 0.0
        self._turn_task: asyncio.Task[None] | None = None
        #: The task group of the current turn's worker. A worker with another
        #: one was let go and must not touch the session any more.
        self._turn_group: asyncio.TaskGroup | None = None
        #: Workers that didn't stop in time, kept until they end by themselves.
        self._let_go: set[asyncio.Task[None]] = set()
        #: Watches the current turn, and what it counts besides sent frames.
        self._watch_task: asyncio.Task[None] | None = None
        self._turn_progress = 0
        #: The reply started before the caller's turn was decided, waiting or in
        #: use, and what ``turn.metrics`` reports about such replies.
        self._early: EarlyReply | None = None
        self._early_started = 0
        self._early_used = False
        self._wasted_tokens = 0
        self._last_partial: ASREvent | None = None
        #: The caller's last sound, while the silence after it goes on.
        self._quiet_since_ns: int | None = None
        #: The current turn's fixed text, if any, and whether it's a second try.
        self._fixed_text: str | None = None
        self._second_try = False
        self._turn_cancel: CancelToken | None = None
        self._next_chunk_index = 0
        self._seq = 0
        self._closing_reason: str | None = None
        self._recording = False
        #: The caller is on the line (first inbound frame or ``client.hello``).
        self._caller_present = False
        #: The opening disclosure has been started (exactly once per session).
        self._opening_started = False
        self._join_task: asyncio.Task[None] | None = None
        self._bargein: BargeIn | None = None
        self._decide_task: asyncio.Task[None] | None = None
        #: Speech start of the caller turn the endpointer has open (or had last).
        self._open_turn_start_ns: int | None = None
        #: Caller turns made only of backchannels so far: speech start -> last end.
        self._backchannel_turns: dict[int, int] = {}
        self._end_call_requested = False
        self._sender_task: asyncio.Task[None] | None = None
        self._notice_tasks: set[asyncio.Task[None]] = set()
        #: The recording notice was cut off and has to be spoken again.
        self._notice_due = False
        #: The caller hasn't heard yet, in their language, that this is an AI.
        self._introduction_due = False
        self._introduced_in = {DEFAULT_LANGUAGE}
        #: The caller reported an emergency. Every later turn gets the emergency
        #: text too, until one is heard to its end, which also ends the call.
        self._emergency = False
        #: Runs while the question about danger is open, and ends the wait.
        self._danger_task: asyncio.Task[None] | None = None
        self._danger_question = ""
        #: Judges what the caller says beside the reply, if there is a model for it.
        self._judge = danger_question
        self._judge_cancel = CancelToken()
        self._judging: set[asyncio.Task[None]] = set()
        #: What the caller said that the model hasn't been asked about yet.
        self._unjudged = ""
        #: The model sees danger, and the caller still has to be asked about it.
        self._danger_suspected = False
        self._may_ask_again = False  # it's asked twice at most
        #: Turns whose first TTS frame has already been marked (one per turn).
        self._tts_marked: set[int] = set()
        #: What a confirm_* tool did in the current agent turn: "booking", "cancellation".
        self._confirmed_in_turn: set[str] = set()
        #: Changes that were sent to the clinic in a turn the caller cut off. The
        #: next answer waits for them, so the model knows whether they were made.
        self._sent_changes: list[tuple[_ToolRequest, asyncio.Future[dict[str, Any]]]] = []
        #: Whether the current agent turn has said more than the filler.
        self._answered_in_turn = False
        #: Whether every sentence of the current agent turn is known.
        self._reply_complete = False
        #: Whether the model has called a tool in the current agent turn.
        self._tool_called_in_turn = False
        #: Session-scoped counters the eval metrics consume.
        self.turns_committed = 0
        self.llm_calls = 0
        self.bargeins_confirmed = 0
        self.false_pauses = 0
        self.events_dropped = 0
        self.pause_latencies_ms: list[float] = []
        self.cancel_latencies_ms: list[float] = []
        self.last_pause_latency_ms: float | None = None
        self.last_cancel_latency_ms: float | None = None
        self.unconfirmed_claims_blocked = 0

    # -- read-only view ------------------------------------------------------

    @property
    def state(self) -> str:
        """The current ``agent.state`` value."""
        return self._machine.state

    @property
    def turn_id(self) -> int:
        """The current agent turn id (0 is the opening disclosure)."""
        return self._machine.turn_id

    @property
    def session_id(self) -> str:
        """The session identity carried by every event."""
        return self._config.session_id

    @property
    def recording(self) -> bool:
        """Whether recording consent is on (off by default)."""
        return self._recording

    @property
    def history(self) -> History:
        """The conversation history this session maintains."""
        return self._history

    @property
    def playback(self) -> Playback:
        """The session's playback pacer."""
        return self._playback

    @property
    def turn_task(self) -> asyncio.Task[None] | None:
        """The in-flight turn worker, if any (tests assert its completion)."""
        return self._turn_task

    # -- lifecycle -----------------------------------------------------------

    async def run(self) -> None:
        """Run until the session closes; returns once every task has stopped."""
        async with asyncio.TaskGroup() as group:
            self._group = group
            try:
                await self._transport.start()
                self._asr_stream = self._asr.open(self._config.session_id)
                self._sender_task = group.create_task(self._sender_loop(), name="duplex-events")
                group.create_task(self._asr_loop(), name="duplex-asr")
                group.create_task(self._client_loop(), name="duplex-client")
                group.create_task(self._eot_loop(), name="duplex-eot")
                self._join_task = group.create_task(
                    self._caller_wait_loop(), name="duplex-caller-wait"
                )
                await self._main_loop()
            finally:
                await self._shutdown()

    async def close(self, reason: str = "closed") -> None:
        """End the session: send ``session.end`` and stop the main loop."""
        if self._closing_event.is_set():
            return
        self._closing_reason = reason
        self._closing_event.set()
        self._emit(SessionEndEvent(session_id=self.session_id, seq=self._next_seq(), reason=reason))
        self._post(self._ctl_q, "close", "dropped_control")

    # -- event plumbing ------------------------------------------------------

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _emit(self, event: ServerEvent) -> None:
        """Queue one server event (bounded; counts a drop when the queue is full)."""
        self._post(self._outbox, event, "dropped_events")

    def _post(self, queue: asyncio.Queue[Any], item: Any, counter: str) -> bool:
        try:
            queue.put_nowait(item)
            return True
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                queue.get_nowait()
            setattr(self.metrics, counter, getattr(self.metrics, counter) + 1)
            try:
                queue.put_nowait(item)
            except asyncio.QueueFull:  # pragma: no cover - 1-slot race
                return False
            return True

    def _on_state_change(self, change: StateChange) -> None:
        self._post(
            self._outbox,
            AgentStateEvent(session_id=self.session_id, seq=self._next_seq(), state=change.state),
            "dropped_events",
        )

    def _on_first_frame_out(self, turn_id: int) -> None:
        """The playback pacer published the first frame of ``turn_id``."""
        self._tracer.mark("first_frame_out", turn_id, self._clock.now_ns())
        self._machine.handle("first_audio_out", self._clock.now_ns())

    async def _sender_loop(self) -> None:
        while True:
            event = await self._outbox.get()
            if event is None:
                return
            await self._transport.send_event(event)

    # -- caller join ----------------------------------------------------------

    async def _caller_wait_loop(self) -> None:
        """End the call when nobody joins within the join timeout.

        The disclosure is not spoken into an empty room, and ``session.ready``
        is not sent before a caller can receive it: a LiveKit data message to a
        room with no caller is dropped, and the server starts the session before
        the caller joins.
        """
        try:
            await self._clock.sleep(CALLER_JOIN_TIMEOUT_MS / 1000)
        except asyncio.CancelledError:
            return
        if not self._caller_present and not self._closing_event.is_set():
            logger.info(
                "session %s: caller never joined within %d ms",
                self.session_id,
                CALLER_JOIN_TIMEOUT_MS,
            )
            await self.close("caller_never_joined")

    async def _caller_joined(self, *, via_hello: bool) -> None:
        """Record the caller's presence, replay ``session.ready`` and open the call.

        The first presence (a frame or a ``client.hello``) sends one ready and
        starts the disclosure; every later ``client.hello`` sends ready again so
        a reconnecting or late-joining client learns the session identity and
        the disclosure text. The disclosure itself never restarts.
        """
        first = not self._caller_present
        if first:
            self._caller_present = True
            self._cancel_join_wait()
        if via_hello or first:
            self._emit_ready()
        if first and not self._opening_started and not self._closing_event.is_set():
            self._opening_started = True
            await self._start_opening_turn()

    def _emit_ready(self) -> None:
        self._emit(
            SessionReadyEvent(
                session_id=self.session_id,
                seq=self._next_seq(),
                disclosure_text=self._texts.disclosure,
                recording=self._recording,
            )
        )

    def _cancel_join_wait(self) -> None:
        task = self._join_task
        self._join_task = None
        if task is not None and not task.done():
            task.cancel()

    # -- inbound streams -----------------------------------------------------

    async def _asr_loop(self) -> None:
        stream = self._asr_stream
        if stream is None:  # pragma: no cover - run() opens it first
            return
        async for event in stream.events():
            if self._closing_event.is_set():
                return
            await self._deliver(self._asr_q, event, "dropped_asr")

    async def _client_loop(self) -> None:
        async for event in self._transport.client_events():
            if self._closing_event.is_set():
                return
            await self._deliver(self._client_q, event, "dropped_client")

    async def _eot_loop(self) -> None:
        while not self._closing_event.is_set():
            eot_task = asyncio.ensure_future(self._endpointer.next_end_of_turn())
            stop_task = asyncio.ensure_future(self._closing_event.wait())
            try:
                done, _ = await asyncio.wait(
                    {eot_task, stop_task}, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                for task in (eot_task, stop_task):
                    if not task.done():
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await task
                        _raise_if_cancelled()
            if eot_task in done:
                await self._deliver(self._eot_q, eot_task.result(), "dropped_eot")

    async def _deliver(self, queue: asyncio.Queue[Any], item: Any, counter: str) -> None:
        """Put, dropping the oldest on overflow (bounded queues, counted drops)."""
        if not self._post(queue, item, counter):
            return

    # -- the main loop -------------------------------------------------------

    async def _main_loop(self) -> None:
        frames = self._transport.incoming_audio()
        frame_task: asyncio.Task[AudioFrame] | None = asyncio.ensure_future(anext(frames))
        while not self._closing_event.is_set():
            eot_task = asyncio.ensure_future(self._eot_q.get())
            asr_task = asyncio.ensure_future(self._asr_q.get())
            client_task = asyncio.ensure_future(self._client_q.get())
            ctl_task = asyncio.ensure_future(self._ctl_q.get())
            waiters: list[asyncio.Task[Any]] = [eot_task, asr_task, client_task, ctl_task]
            if frame_task is not None:
                waiters.append(frame_task)
            done, _ = await asyncio.wait(set(waiters), return_when=asyncio.FIRST_COMPLETED)
            for task in (eot_task, asr_task, client_task, ctl_task):
                if task in done:
                    continue
                # A getter can complete between wait() returning and here; its
                # item is already off the queue, so it must still be handled.
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                _raise_if_cancelled()
                if not task.cancelled() and task.exception() is None:
                    done.add(task)
            try:
                if eot_task in done:
                    await self._on_end_of_turn(eot_task.result())
                if asr_task in done:
                    await self._on_asr_event(asr_task.result())
                if client_task in done:
                    await self._on_client_event(client_task.result())
                if ctl_task in done:
                    await self._on_control(ctl_task.result())
                if frame_task is not None and frame_task in done:
                    next_frame: AudioFrame | None
                    try:
                        next_frame = frame_task.result()
                    except StopAsyncIteration:
                        next_frame = None
                        await self.close("transport_closed")
                    except Exception:  # pragma: no cover - transport failure
                        logger.exception("session %s: inbound audio failed", self.session_id)
                        next_frame = None
                        await self.close("transport_error")
                    if next_frame is None:
                        frame_task = None
                    else:
                        await self._on_frame(next_frame)
                        frame_task = asyncio.ensure_future(anext(frames))
            except Exception:  # pragma: no cover - defensive: never lose the loop
                logger.exception("session %s: error while handling an event", self.session_id)
        if frame_task is not None and not frame_task.done():
            frame_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration):
                await frame_task

    async def _on_control(self, item: object) -> None:
        """Control-queue hook: closing is reflected in the event; a deadline decides."""
        if isinstance(item, _BargeInDeadline):
            await self._on_bargein_deadline()
        elif isinstance(item, _StuckTurn):
            await self._on_stuck_turn(item)
        elif isinstance(item, _NoAnswer):
            await self._on_no_answer()
        elif isinstance(item, _DangerSuspected):
            await self._ask_if_suspected()

    async def _on_frame(self, frame: AudioFrame) -> None:
        await self._caller_joined(via_hello=False)
        frame = self._without_echo(frame)
        self._endpointer.on_frame(frame)
        for event in self._vad.process(frame):
            if isinstance(event, SpeechStart) and not self._endpointer.in_turn:
                self._open_turn_start_ns = event.t_mono_ns
            self._endpointer.on_vad(event)
            await self._on_vad(event)
        if not self._endpointer.in_turn:
            self._keep_for_next_turn(frame)
        elif self._asr_stream is not None:
            while self._preroll:
                await self._asr_stream.push(self._preroll.popleft())
            self._preroll_held_ms = 0.0
            await self._asr_stream.push(frame)

    def _keep_for_next_turn(self, frame: AudioFrame) -> None:
        """Hold the last ``preroll_ms`` of audio in case a turn is starting.

        Voice detection reports a start only after a stretch of speech, so by
        then the first sound has gone by. Only audio from between turns is
        held, so no frame reaches the recogniser twice.
        """
        self._preroll.append(frame)
        self._preroll_held_ms += frame.duration_ms
        while self._preroll_held_ms > self._config.preroll_ms:
            self._preroll_held_ms -= self._preroll.popleft().duration_ms

    # -- echo cancelling -----------------------------------------------------

    def _choose_echo_cancelling(self, hello: ClientHelloEvent) -> None:
        """Cancel echo only for a caller whose device leaves it in the audio.

        With no echo to remove, the canceller nearly mutes a caller who talks
        over the agent early in the call. So it stays off for a device that
        cancels echo itself, for headphones, and for a client that says nothing.
        """
        if hello.headphones:
            self._hears_itself = self._needs_words = False
            self._pauses_for_nothing = 0
        wanted = self._config.server_aec and not hello.aec and not hello.headphones
        if wanted or self._hears_itself:
            self._start_cancelling_echo()
        else:
            self._echo_canceller = None

    def _start_cancelling_echo(self) -> None:
        if self._echo_canceller is not None:
            return  # a reconnect keeps what it has learned
        try:
            self._echo_canceller = EchoCanceller()
        except Exception:
            logger.exception("session %s: no echo cancelling", self.session_id)

    def _notice_echo(self, bargein: BargeIn) -> None:
        """Count pauses in which nobody but the agent itself said a word.

        On a loudspeaker the agent can hear itself, although the caller's
        device said it cancels echo, or said nothing. The agent would then stop
        after the first sound of every sentence, for as long as the call lasts.
        """
        own = self._own_words()
        said = whose_words(bargein.last_text, own)
        # A word or two can be either's. The final transcript will tell.
        self._unclear_over = own if said == "unclear" else None
        self._count_echo(said)

    def _count_echo(self, said: str) -> None:
        if said == "caller":
            self._pauses_for_nothing = 0
        elif said != "unclear":
            self._pauses_for_nothing += 1
        cancelling = self._echo_canceller is not None
        if self._pauses_for_nothing < (1 if cancelling else PAUSES_FOR_NOTHING):
            return
        self._pauses_for_nothing = 0
        if not cancelling and not self._hears_itself:
            logger.info("session %s: the agent hears itself; cancelling echo", self.session_id)
            self._start_cancelling_echo()
        elif not self._needs_words:
            # Cancelling needs a second or so of echo to adjust to a new delay,
            # and pausing at every sound never gives it that.
            logger.info("session %s: echo gets through; only words interrupt", self.session_id)
            self._needs_words = True
        self._hears_itself = True

    def _on_agent_audio(self, frame: AudioFrame) -> None:
        if self._echo_canceller is not None:
            self._echo_canceller.push_far(frame)

    def _on_agent_audio_cleared(self) -> None:
        if self._echo_canceller is not None:
            self._echo_canceller.clear_far()

    def _without_echo(self, frame: AudioFrame) -> AudioFrame:
        canceller = self._echo_canceller
        if canceller is None:
            return frame
        try:
            # The canceller counts time in the caller's frames. If those stopped
            # for a while (a muted microphone), the agent audio it still holds
            # has long been played and would be compared too late.
            limit_ms = self._config.playback_lookahead_ms + ECHO_BACKLOG_SLACK_MS
            if canceller.waiting_ms > limit_ms:
                canceller.clear_far()
            return canceller.process(frame)
        except Exception:
            logger.exception("session %s: echo cancelling failed, now off", self.session_id)
            self._echo_canceller = None
            return frame

    async def _on_vad(self, event: VADEvent) -> None:
        """Pause on caller speech while speaking; decide when the segment ends."""
        if isinstance(event, SpeechStart):
            self._quiet_since_ns = None
            if self._turn_task is None or self._turn_task.done():
                self._drop_early()  # the caller goes on
        else:
            self._quiet_since_ns = event.t_mono_ns
            self._start_early_reply()
        if isinstance(event, SpeechStart):
            if self._bargein is None:
                if self._machine.state == "speaking":
                    self._begin_bargein(event)
                else:
                    self._open_turn_has_real_speech()
        elif self._bargein is not None:
            await self._finish_bargein(event)

    def _begin_bargein(self, event: SpeechStart) -> None:
        """Pause playback immediately and arm the decision deadline."""
        if self._needs_words:
            self._bargein = BargeIn(start_ns=event.t_mono_ns, needs_words=True)
            return
        self._playback.pause()  # stops forwarding and clears the transport queue
        now = self._clock.now_ns()  # the pause latency ends at clear_playback()
        latency_ms = max(0.0, (now - event.t_mono_ns) / 1_000_000)
        self._bargein = BargeIn(start_ns=event.t_mono_ns, pause_latency_ms=latency_ms)
        self.last_pause_latency_ms = latency_ms
        self.pause_latencies_ms.append(latency_ms)
        turn_id = self._machine.turn_id
        self._tracer.mark("bargein.speech_start", turn_id, event.t_mono_ns)
        self._machine.handle("speech_detected_while_speaking", now)
        self._tracer.mark("bargein.pause", turn_id, now)
        deadline_ns = event.t_mono_ns + self._config.bargein_decide_ms * 1_000_000
        self._decide_task = asyncio.create_task(
            self._decide_later(deadline_ns), name="duplex-bargein-decide"
        )

    async def _decide_later(self, deadline_ns: int) -> None:
        try:
            await self._clock.sleep_until(deadline_ns)
        except asyncio.CancelledError:
            return
        await self._ctl_q.put(_BargeInDeadline())

    def _cancel_decide_task(self) -> None:
        task = self._decide_task
        self._decide_task = None
        if task is not None and not task.done():
            task.cancel()

    async def _finish_bargein(self, event: SpeechEnd) -> None:
        """The caller's segment ended: resume for a backchannel, else confirm."""
        bargein = self._bargein
        if bargein is None:
            return
        # Both times are the start of a frame, and the last frame is sound too.
        sound_ns = event.t_mono_ns - bargein.start_ns + INBOUND_FRAME_NS
        duration_s = max(0.0, sound_ns / 1_000_000_000)
        if bargein.needs_words:
            await self._finish_without_pause(bargein, event.t_mono_ns)
            return
        verdict = decide_at_speech_end(self._backchannels, bargein.last_text, duration_s)
        if self._may_be_echo(bargein):
            verdict = "resume"
        if verdict == "resume" and not (
            self._answers_the_question(bargein) or self._answers_about_danger(bargein)
        ):
            self._reject_bargein(event.t_mono_ns)
        else:
            await self._confirm_bargein()

    def _may_be_echo(self, bargein: BargeIn) -> bool:
        """Whether a sound without words must not end the agent's reply."""
        return self._echo_canceller is not None and not bargein.last_text.strip()

    async def _finish_without_pause(self, bargein: BargeIn, speech_end_ns: int) -> None:
        """The sound that didn't pause the agent ended: interrupt it only for words."""
        self._sound_ended_over_agent = over = self._machine.state == "speaking"
        if over and (
            self._is_the_callers(bargein.last_text, over_agent=True)
            or self._answers_the_question(bargein)
        ):
            await self._confirm_bargein()
            return
        self._bargein = None
        if self._open_turn_start_ns is not None:
            # The words may still be missing, so the final is looked at too.
            self._backchannel_turns[self._open_turn_start_ns] = speech_end_ns

    def _is_the_callers(self, text: str, *, over_agent: bool) -> bool:
        """Whether these are words of the caller that the agent has to answer."""
        open_question = self._danger_task is not None
        said = whose_words(text, self._own_words(), one_word_at_most=open_question)
        if not over_agent:
            return said in ("caller", "unclear")  # it may be the answer
        if open_question:
            return said == "caller"  # an "mm-hm" is a yes to that question
        return said == "caller" and not may_still_be_backchannel(text)

    def _still_counts(self, eot: EndOfTurnPort, text: str) -> bool:
        """Whether a sound that didn't stop the agent was the caller after all."""
        if not self._needs_words:
            # Only a "yeah" or "mm-hm" comes here, and it may answer the question
            # about danger, even if its words came late.
            return self._danger_task is not None and bool(text.strip())
        over_agent = self._sound_ended_over_agent
        finished_ns = self._agent_finished_ns
        if text.strip() and not over_agent and finished_ns is not None:
            tail_ms = (eot.speech_end_ns - finished_ns) / 1_000_000
            if tail_ms > ECHO_TAIL_MS:
                return True  # too late for an echo, whatever the words are
        return self._is_the_callers(text, over_agent=over_agent)

    def _own_words(self) -> str:
        """What the agent is saying, or said last: its echo comes a little later."""
        return self._history.current_text() or self._history.previous_agent_text_played() or ""

    def _answers_the_question(self, bargein: BargeIn) -> bool:
        """Whether a backchannel came as the agent's closing question was ending.

        Then "sure" or "mm-hm" is an answer, not a sign to go on. Going on would
        end the turn, drop the answer and leave both sides waiting. The policy
        still books only if the read-back itself was heard in full.
        """
        turn_id = self._machine.turn_id
        if not (
            bargein.last_text.strip()
            and self._reply_complete
            and self._history.current_text().rstrip().endswith("?")
            and len(self._playback.stats(turn_id)) == self._next_chunk_index
        ):
            return False
        left_ms = self._playback.unheard_ms(turn_id)
        return left_ms is not None and left_ms <= ANSWER_OVERLAP_MS

    def _answers_about_danger(self, bargein: BargeIn) -> bool:
        """While that question is open, "yeah" is an answer from its first word on."""
        return self._danger_task is not None and bool(bargein.last_text.strip())

    async def _on_bargein_deadline(self) -> None:
        """Time is up: confirm unless the text is still a backchannel."""
        bargein = self._bargein
        if bargein is None:
            return
        if (
            bargein.last_text.strip()
            and may_still_be_backchannel(bargein.last_text)
            and not self._answers_about_danger(bargein)
        ):
            return  # a drawled backchannel may last up to 1.2 s (FR-1.12)
        if self._may_be_echo(bargein):
            # Go on, and leave it to the words to interrupt, if any come.
            self._reject_bargein(self._clock.now_ns())
            self._bargein = BargeIn(start_ns=bargein.start_ns, needs_words=True)
            return
        await self._confirm_bargein()

    async def _confirm_bargein(self) -> None:
        """Cancel the in-flight turn, keep what was played and resume listening."""
        if self._bargein is None:
            return
        self._notice_echo(self._bargein)
        needs_words = self._bargein.needs_words
        self._bargein = None
        self._cancel_decide_task()
        self._open_turn_has_real_speech()
        if needs_words and self._machine.state != "speaking":
            return  # the agent has finished by itself
        turn_id = self._machine.turn_id
        self._tracer.mark("bargein.cancel", turn_id, self._clock.now_ns())
        started = self._clock.now_ns()
        await self._interrupt_active_turn("bargein")
        if self._machine.state == "paused":
            self._finish_turn(turn_id, interrupted=True)
        # The pause belonged to the turn that is now gone. Left on, it would
        # hold back the audio of every later reply.
        self._playback.resume()
        latency_ms = (self._clock.now_ns() - started) / 1_000_000
        self.last_cancel_latency_ms = latency_ms
        self.cancel_latencies_ms.append(latency_ms)
        self.bargeins_confirmed += 1  # counted once the turn is really gone

    def _reject_bargein(self, speech_end_ns: int) -> None:
        """Resume the paused chunk and drop the backchannel's endpointer turn."""
        bargein = self._bargein
        if bargein is None:
            return
        self._notice_echo(bargein)
        self._bargein = None
        self._cancel_decide_task()
        self.false_pauses += 1
        self._playback.resume()
        self._machine.handle("bargein_rejected", self._clock.now_ns())
        # The endpointer may join several segments into one turn. That turn is
        # dropped only when every segment in it was a backchannel: anything
        # else the caller said in it is real, and its EOT must commit. Short
        # bursts without words are noise one at a time, but a row of them may
        # be speech the recogniser has not caught up with, so it commits too.
        turn_start_ns = self._open_turn_start_ns
        if turn_start_ns is None:  # pragma: no cover - a barge-in opens a turn
            return
        joins_backchannels = turn_start_ns in self._backchannel_turns and bool(
            bargein.last_text.strip()
        )
        if turn_start_ns == bargein.start_ns or joins_backchannels:
            self._backchannel_turns[turn_start_ns] = speech_end_ns

    def _open_turn_has_real_speech(self) -> None:
        """The open caller turn holds more than backchannels, so it must commit."""
        if self._open_turn_start_ns is not None:
            self._backchannel_turns.pop(self._open_turn_start_ns, None)

    async def _on_asr_event(self, event: ASREvent) -> None:
        if event.kind != "partial":
            return
        if self._endpointer.in_turn:
            self._emit(
                TranscriptPartialEvent(
                    session_id=self.session_id,
                    seq=self._next_seq(),
                    turn_id=self._machine.next_turn_id,
                    text=event.text,
                )
            )
            self._last_partial = event
            self._start_early_reply()
        bargein = self._bargein
        if bargein is None or event.t_mono_ns < bargein.start_ns:
            return
        bargein.last_text = event.text
        # The first partial covers about a quarter second and is often a wrong
        # guess. It is kept for the deadline and the end of the sound.
        covered_ms = (event.t_mono_ns - bargein.start_ns) / 1_000_000
        if covered_ms < self._config.bargein_words_after_ms:
            return
        if bargein.needs_words:
            # Once the agent is silent there is nothing to interrupt, and the first
            # words of its echo look like anyone's. The final transcript decides.
            interrupts = self._machine.state == "speaking" and self._is_the_callers(
                event.text, over_agent=True
            )
        else:
            interrupts = bool(event.text.strip()) and not may_still_be_backchannel(event.text)
        if interrupts:
            await self._confirm_bargein()

    # -- early replies -------------------------------------------------------

    def _start_early_reply(self) -> None:
        """Let the model start on the latest partial while the caller is quiet.

        Only a partial that covers everything they said counts. The reply
        stays unheard and unused until ``_stream_llm`` finds that it fits.
        """
        partial, quiet_since_ns = self._last_partial, self._quiet_since_ns
        if not self._config.speculative or partial is None or quiet_since_ns is None:
            return
        if partial.t_mono_ns < quiet_since_ns or not partial.text.strip():
            return
        if (
            not self._endpointer.in_turn
            or self._bargein is not None
            or self._history.in_assistant_turn
            or self._sent_changes  # their results will still change the history
            or self._emergency
            or self._closing_event.is_set()
            or classify_user_text(partial.text) == "emergency"
        ):
            return
        if self._early is not None and same_words(self._early.text, partial.text):
            return
        self._drop_early()
        if self._early_started >= EARLY_REPLIES_PER_TURN:
            return
        self._early_started += 1
        self._early = EarlyReply(
            self._llm,
            self._history.messages_for_llm(),
            partial.text,
            self._tool_specs,
            hint=self._hint_after_a_yes(partial.text),
        )

    def _drop_early(self) -> None:
        """Stop the early reply; one that was never used was for nothing."""
        early, self._early = self._early, None
        if early is None:
            return
        if not self._early_used:
            self._wasted_tokens += early.tokens
        early.drop()
        if not early.task.done():
            self._let_go.add(early.task)
            early.task.add_done_callback(self._let_go.discard)

    async def _on_client_event(self, event: ClientEvent) -> None:
        """Join replay, then recording consent (FR-1.27).

        A client may send its consent before ``client.hello``. That also proves
        the caller is there, so the call opens first: the disclosure is always
        the first sentence, and the recording notice queues behind it.
        """
        if isinstance(event, ClientHelloEvent):
            self._choose_echo_cancelling(event)
            await self._caller_joined(via_hello=True)
            return
        changed = event.recording != self._recording
        if changed:
            self._recording = event.recording  # before session.ready reports it
            self._notice_due = False
            if self._recording_hook is not None:
                self._recording_hook(self._recording)
        await self._caller_joined(via_hello=False)
        if changed and self._recording:
            await self._speak_notice(self._texts.recording_notice)

    async def _speak_notice(self, text: str, *, about_ai: bool = False) -> None:
        """Speak session-level text through the same pacer (consent notice)."""
        if self._closing_event.is_set():
            return
        task = asyncio.create_task(self._play_notice(text, about_ai=about_ai), name="duplex-notice")
        self._notice_tasks.add(task)
        task.add_done_callback(self._notice_tasks.discard)

    async def _play_notice(self, text: str, *, about_ai: bool) -> None:
        turn_id = self._machine.turn_id
        index = self._next_chunk_index
        self._next_chunk_index += 1
        cancel = CancelToken()
        try:
            result = await self._playback.submit(
                turn_id,
                index,
                text,
                self._tts.synthesize(text, self._voice, cancel),
                part_of_reply=False,
            )
            played = result.played
        except Exception:  # a notice must never kill the call
            logger.exception("session %s: could not speak the notice", self.session_id)
            played = False
        # The caller interrupted the turn it was queued in, or the voice failed.
        # They still have to hear it, so the next reply opens with it.
        if not played and about_ai:
            self._introduction_due = True
        elif not played and self._recording:
            self._notice_due = True
        self._emit(
            AgentTextEvent(
                session_id=self.session_id,
                seq=self._next_seq(),
                turn_id=turn_id,
                chunk_index=index,
                text=text,
                played=played,
            )
        )

    # -- turn commit ---------------------------------------------------------

    async def _on_end_of_turn(self, eot: EndOfTurnPort) -> None:
        self._last_partial = None
        self._quiet_since_ns = None
        final: ASREvent | None = None
        speaking = self._needs_words and self._machine.state == "speaking"
        self._sound_ended_over_agent = self._sound_ended_over_agent or speaking
        if self._is_suppressed(eot) or speaking:
            self._drop_early()
            final = await self._discard_transcript()
            if final is None or not self._still_counts(eot, final.text):
                await self._ask_if_suspected()
                return
        if self._turn_task is not None and not self._turn_task.done():
            await self._interrupt_active_turn("superseded")
        await self._commit_user_turn(eot, final)

    def _is_suppressed(self, eot: EndOfTurnPort) -> bool:
        """Whether this EOT covers only backchannels that already resumed."""
        last_end_ns = self._backchannel_turns.pop(eot.speech_start_ns, None)
        return last_end_ns == eot.speech_end_ns

    async def _discard_transcript(self) -> ASREvent | None:
        """Empty the recogniser of speech that is not a turn.

        ``finalize()`` is the only way to reset the stream. Without it a "yeah"
        said over the agent opens the caller's next transcript, where it could
        pass for the yes that confirms a booking.
        """
        if self._asr_stream is None:
            return None
        return await self._final_transcript(self._asr_stream)

    async def _final_transcript(self, stream: ASRStream) -> ASREvent | None:
        """The recogniser's final, or ``None`` when it fails or takes too long.

        The main loop waits here, so a recogniser that never answers would leave
        the caller in silence, and nobody would notice when they hang up.
        """
        try:
            async with asyncio.timeout(None) as limit:
                watch = asyncio.create_task(self._end_the_wait(limit))
                try:
                    return await stream.finalize()
                finally:
                    watch.cancel()
        except Exception:
            if not self._closing_event.is_set():
                logger.exception("session %s: no final transcript", self.session_id)
        return None

    async def _end_the_wait(self, limit: asyncio.Timeout) -> None:
        """Let ``limit`` expire when the final takes too long or the session closes."""
        late = asyncio.ensure_future(self._clock.sleep(FINAL_TRANSCRIPT_TIMEOUT_MS / 1000))
        closing = asyncio.ensure_future(self._closing_event.wait())
        try:
            await asyncio.wait({late, closing}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            late.cancel()
            closing.cancel()
        limit.reschedule(asyncio.get_running_loop().time())

    def _mark_end_of_turn(self, turn_id: int, eot: EndOfTurnPort) -> None:
        """Record the endpointing marks of a committed turn.

        The times are the endpointer's own (capture and decision times), not the
        moment this session processes them, so the endpoint stage is exact.
        """
        self._tracer.mark("speech_start", turn_id, eot.speech_start_ns)
        self._tracer.mark("speech_end", turn_id, eot.speech_end_ns)
        self._tracer.mark("eot", turn_id, eot.decided_ns)
        if eot.detector_start_ns is not None:
            self._tracer.mark("eot_detector_start", turn_id, eot.detector_start_ns)
        if eot.detector_end_ns is not None:
            self._tracer.mark("eot_detector_end", turn_id, eot.detector_end_ns)

    async def _commit_user_turn(self, eot: EndOfTurnPort, final: ASREvent | None = None) -> None:
        turn_id = self._machine.next_turn_id
        self._machine.handle("user_turn_committed", eot.decided_ns)
        assert self._machine.turn_id == turn_id
        assert self._asr_stream is not None
        if final is None:
            final = await self._final_transcript(self._asr_stream)
        if final is None and self._closing_event.is_set():
            return
        text = final.text if final is not None else ""
        asr_final_ns = self._clock.now_ns()
        self.turns_committed += 1
        if final is not None and final.language is not None:
            self._speak(final.language)
        elif only_a_french_emergency(text):
            self._speak("fr")
        if self._unclear_over is not None:
            self._count_echo(whose_words(text, self._unclear_over))
            self._unclear_over = None
        self._history.append_user_turn(text, turn_id=turn_id)
        self._emit(
            TranscriptFinalEvent(
                session_id=self.session_id,
                seq=self._next_seq(),
                turn_id=turn_id,
                text=text,
            )
        )
        self._tracer.begin_turn(turn_id, user_text=text, engines=self._engines)
        self._mark_end_of_turn(turn_id, eot)
        self._tracer.mark("asr_final", turn_id, asr_final_ns)
        kind = classify_user_text(text)
        asked, self._danger_task = self._danger_task, None
        if asked is not None:
            asked.cancel()
            nobody = nobody_in_danger(without_asking_back(text))
            if (
                self._may_ask_again
                and not nobody
                and is_no_answer_yet(text, heard_it_all=self._heard_the_danger_question())
            ):
                self._may_ask_again = False
                await self._ask_about_danger(turn_id)
                return
            # The answer decides alone: "No, there's no emergency." is a no.
            kind = None if nobody else "emergency"
        elif not self._emergency and (
            emergency_is_over(text) if kind == "emergency" else self._danger_suspected
        ):
            self._may_ask_again = True
            await self._ask_about_danger(turn_id)
            return
        else:
            self._unjudged = f"{self._unjudged} {text}".strip()
        if kind is not None:
            self._emit(
                GuardrailEvent(
                    session_id=self.session_id,
                    seq=self._next_seq(),
                    kind=kind,
                )
            )
        self._emergency = self._emergency or kind == "emergency"
        if self._emergency:
            self._unjudged = ""
            # No LLM: the emergency script is spoken verbatim and the call ends.
            await self._start_turn(turn_id, fixed_text=self._texts.emergency, end_call_after=True)
            return
        # Asked about nothing, the model would make up what the caller wants.
        no_words = not text.strip()
        await self._start_turn(turn_id, fixed_text=self._texts.no_reply if no_words else None)

    def _ask_the_model(self) -> None:
        """Let the model judge what the caller said, once the reply has begun.

        The local model does one thing at a time. Asked earlier, it would hold up
        the reply's first word; words that were never asked about because the
        caller went on are asked about together with the next ones.
        """
        said, self._unjudged = self._unjudged, ""
        if self._judge is None or not said or self._closing_event.is_set():
            return
        task = asyncio.create_task(self._wait_for_the_judgement(self._judge, said))
        self._judging.add(task)
        task.add_done_callback(self._judging.discard)

    async def _wait_for_the_judgement(self, judge: DangerQuestionPort, said: str) -> None:
        try:
            danger = await judge.ask(said, self._judge_cancel, language=self._language)
        except Exception:
            logger.exception("session %s: the model could not judge a turn", self.session_id)
            return
        if danger and not self._emergency and self._danger_task is None:
            self._danger_suspected = True
            await self._ctl_q.put(_DangerSuspected())

    async def _ask_if_suspected(self) -> None:
        """Ask the caller about danger, as soon as it can be done.

        While the caller speaks, the end of their turn brings the question. A
        reply after a confirmed change is heard first: the caller has to know
        that they are booked. A reply that already tells them to get help gives
        way to the emergency text, which is always complete, and ends the call.
        """
        if not self._danger_suspected or self._closing_event.is_set():
            return
        if self._bargein is not None or self._endpointer.in_turn:
            return
        reply = self._history.previous_agent_text_played()
        if self._turn_task is not None and not self._turn_task.done():
            reply = self._history.current_text()
            advice = _EMERGENCY_ADVICE.search(reply) is not None
            if self._confirmed_in_turn or (advice and _ONLY_IF.search(reply)):
                return  # asked when it has finished
            await self._interrupt_active_turn("danger")
        if _EMERGENCY_ADVICE.search(reply) and not _ONLY_IF.search(reply):
            await self._end_with_the_emergency_text()
            return
        self._may_ask_again = True
        await self._ask_about_danger(self._machine.turn_id, second_try=True)

    async def _ask_about_danger(self, turn_id: int, *, second_try: bool = False) -> None:
        logger.info("session %s: asking whether anyone is in danger", self.session_id)
        self._danger_suspected = False
        self._unjudged = ""
        self._danger_question = self._texts.danger_question
        await self._start_turn(turn_id, fixed_text=self._danger_question, second_try=second_try)
        self._start_waiting_for_the_answer()

    def _heard_the_danger_question(self) -> bool:
        return self._danger_question in self._history.previous_agent_text_played()

    def _start_waiting_for_the_answer(self) -> None:
        self._danger_task = asyncio.create_task(self._wait_for_the_answer(), name="duplex-danger")

    async def _wait_for_the_answer(self) -> None:
        """Report it when both sides have been silent for too long."""
        silent_ms = 0
        while silent_ms < DANGER_ANSWER_MS:
            await self._clock.sleep(0.1)
            speaking = self._turn_task is not None and not self._turn_task.done()
            silent_ms = 0 if speaking or self._endpointer.in_turn else silent_ms + 100
        await self._ctl_q.put(_NoAnswer())

    async def _on_no_answer(self) -> None:
        """Say the emergency text to a caller who doesn't answer, and end the call."""
        if self._danger_task is None or self._closing_event.is_set():
            return  # an answer has come, or the call is over
        if self._endpointer.in_turn:
            # The caller has just begun to speak. If it's only noise, keep waiting.
            self._start_waiting_for_the_answer()
            return
        self._danger_task = None
        logger.info("session %s: nobody answered; treating it as an emergency", self.session_id)
        await self._end_with_the_emergency_text()

    async def _end_with_the_emergency_text(self) -> None:
        """Say it in the turn that was already answered, and end the call."""
        self._danger_suspected = False
        self._emergency = True
        turn_id = self._machine.turn_id
        self._emit(
            GuardrailEvent(session_id=self.session_id, seq=self._next_seq(), kind="emergency")
        )
        await self._start_turn(
            turn_id, fixed_text=self._texts.emergency, end_call_after=True, second_try=True
        )

    def _speak(self, language: str) -> None:
        """Answer in ``language`` from now on, or in English if the agent can't.

        A turn that doesn't show its language, like "OK" or a name, never gets
        here, so the agent goes on in the language it was speaking.
        """
        language = language.lower().split("-")[0]
        if language not in LANGUAGES:
            language = DEFAULT_LANGUAGE
        if language == self._language:
            return
        self._language = language
        self._voice = self._config.voice if language == DEFAULT_LANGUAGE else voice_for(language)
        self._texts = fixed_texts(language)
        if isinstance(self._tools, Multilingual):
            self._tools = self._tools.speaking(language)
        if isinstance(self._policy, Multilingual):
            self._policy = self._policy.speaking(language)
        self._history.set_system_prompt(system_prompt(self._today_iso, language=language))
        if language not in self._introduced_in:
            # Nobody knows the language before the caller speaks, so the greeting
            # was English, and not everyone understands that.
            self._introduced_in.add(language)
            self._introduction_due = True
            self._notice_due = self._recording
        logger.info("session %s: going on in %r", self.session_id, language)

    async def _start_opening_turn(self) -> None:
        """Speak the AI disclosure as turn 0 (FR-1.27)."""
        self._tracer.begin_turn(self._machine.turn_id, engines=self._engines)
        await self._start_turn(self._machine.turn_id, fixed_text=self._texts.disclosure)

    async def _start_turn(
        self,
        turn_id: int,
        *,
        fixed_text: str | None,
        end_call_after: bool = False,
        second_try: bool = False,
    ) -> None:
        """Open ``turn_id``: a fresh token, history turn and worker task.

        ``second_try`` speaks once more in a turn that was already answered or
        got stuck.
        """
        if fixed_text is not None:
            self._drop_early()
        self._fixed_text = fixed_text
        self._second_try = second_try
        self._end_call_requested = end_call_after
        self._confirmed_in_turn.clear()
        self._answered_in_turn = False
        self._tool_called_in_turn = False
        self._reply_complete = False
        self._turn_cancel = CancelToken()
        # Not shared with the turn before, which may never give its places back.
        self._chunk_slots = asyncio.Semaphore(self._config.chunk_queue_max)
        if not second_try:
            self._next_chunk_index = 0
        self._chunker.reset()
        self._history.begin_assistant_turn(turn_id)
        self._machine.handle("llm_started", self._clock.now_ns())
        if self._introduction_due and fixed_text in (None, self._texts.no_reply):
            self._introduction_due = False
            await self._speak_notice(introduction(self._texts.disclosure), about_ai=True)
        if self._notice_due and fixed_text is None:  # an emergency text goes first
            self._notice_due = False
            await self._speak_notice(self._texts.recording_notice)
        self._turn_task = asyncio.create_task(
            self._turn_worker(turn_id, fixed_text=fixed_text), name=f"duplex-turn-{turn_id}"
        )
        self._watch_task = asyncio.create_task(
            self._watch_turn(self._turn_cancel), name=f"duplex-watch-{turn_id}"
        )
        # Let the worker start (and call the provider) before anything can
        # cancel it, so one committed turn is always exactly one LLM call.
        await asyncio.sleep(0)

    def _require_cancel(self) -> CancelToken:
        cancel = self._turn_cancel
        if cancel is None:  # pragma: no cover - defensive
            msg = "no turn is active"
            raise RuntimeError(msg)
        return cancel

    async def _turn_worker(self, turn_id: int, *, fixed_text: str | None) -> None:
        """Produce one agent turn and, on normal completion, finish it."""
        cancel = self._turn_cancel
        group = asyncio.TaskGroup()
        try:
            async with group:
                self._turn_group = group
                if fixed_text is not None:
                    await self._spawn_chunk(turn_id, fixed_text, group)
                else:
                    await self._answer(turn_id, group)
                    self._reply_complete = True
        except* asyncio.CancelledError:
            pass  # a hard-cancelled turn is cleaned up by its interrupter
        except* Exception as errors:  # pragma: no cover - engine failures
            for error in errors.exceptions:
                logger.error(
                    "session %s: turn %d failed",
                    self.session_id,
                    turn_id,
                    exc_info=error,
                )
        finally:
            if self._turn_group is group:
                self._turn_group = None
            if cancel is not None and not cancel.is_set and not self._closing_event.is_set():
                self._finish_turn(turn_id, interrupted=False)
                if self._end_call_requested and not self._closing_event.is_set():
                    await self.close("agent_end_call")
            if self._turn_task is asyncio.current_task():
                self._turn_task = None

    async def _answer(self, turn_id: int, group: asyncio.TaskGroup) -> None:
        """Generate the reply, and say so when a failure left none.

        After an error or a tool call the caller is waiting for an answer, so a
        turn that said nothing but the filler ends with the ``no_reply`` text. A
        model that returns nothing at all, without either, still ends the turn
        quietly.

        A model error is handled here, inside the turn's task group: raised
        through it, it would also cancel the sentences already being spoken.
        """
        failed = False
        try:
            await self._generate(turn_id, group)
        except Exception:
            failed = True
            logger.exception("session %s: turn %d: the model failed", self.session_id, turn_id)
        if (
            not (failed or self._tool_called_in_turn)
            or self._answered_in_turn
            or self._end_call_requested
            or self._is_over(group)
            or self._closing_event.is_set()
        ):
            return
        await self._spawn_chunk(turn_id, self._texts.no_reply, group)

    async def _generate(self, turn_id: int, group: asyncio.TaskGroup) -> None:
        """Stream the LLM, chunk it and hand every chunk to synthesis."""
        await self._settle_sent_changes(turn_id, group)
        if self._is_over(group):
            return
        rounds = 0
        first_token_seen = False
        while True:
            used_tool = False
            async for event in self._stream_llm(first=rounds == 0):
                if self._is_over(group):
                    return
                self._turn_progress += 1
                if not first_token_seen and isinstance(event, (TextDelta, ToolCallEvent)):
                    first_token_seen = True
                    self._tracer.mark("llm_first_token", turn_id, self._clock.now_ns())
                if isinstance(event, TextDelta):
                    for chunk in self._chunker.push(event.text):
                        await self._spawn_chunk(turn_id, chunk, group)
                elif isinstance(event, ToolCallEvent):
                    used_tool = True
                    for chunk in self._chunker.flush():
                        await self._spawn_chunk(turn_id, chunk, group)
                    await self._handle_tool_call(turn_id, event, group)
                    if self._end_call_requested:
                        return
            if self._turn_group is not group:
                return
            self._tracer.mark("llm_done", turn_id, self._clock.now_ns())
            for chunk in self._chunker.flush():
                await self._spawn_chunk(turn_id, chunk, group)
            if not used_tool or self._is_over(group):
                return
            rounds += 1
            if rounds >= MAX_TOOL_ROUNDS:  # pragma: no cover - runaway model guard
                logger.warning("session %s: tool-round limit reached", self.session_id)
                return

    def _is_over(self, group: asyncio.TaskGroup) -> bool:
        """Whether the worker with ``group`` was interrupted or let go."""
        return self._turn_group is not group or self._require_cancel().is_set

    def _hint_after_a_yes(self, last_user_text: str) -> list[Message]:
        """Tells the model to confirm when the caller has just agreed to a proposal.

        A small model sometimes answers "Yes." to a yes and calls nothing. The
        rules check the call again like any other.
        """
        hint = self._policy.agreed(self._turn_context(last_user_text))
        return [Message(role="system", content=hint)] if hint else []

    def _turn_context(self, last_user_text: str) -> TurnContext:
        return TurnContext(
            previous_agent_text_played=self._history.previous_agent_text_played(),
            last_user_text=last_user_text,
        )

    def _stream_llm(self, *, first: bool) -> AsyncIterator[LLMEvent]:
        """The model's answer: the early reply if it's the one to this request.

        Only the ``first`` request of a turn can carry the hint after a yes.
        Later ones follow a tool call, and after a confirm that failed it would
        ask for the same one again. The hint stays out of the history.
        """
        self.llm_calls += 1
        messages = self._history.messages_for_llm()
        if first:
            messages += self._hint_after_a_yes(self._history.last_user_text())
        if self._early is not None and not self._early_used and self._early.answers(messages):
            self._early_used = True
            return self._early.events()
        self._drop_early()
        return self._llm.stream(messages, self._tool_specs, self._require_cancel())

    async def _spawn_chunk(self, turn_id: int, text: str, group: asyncio.TaskGroup) -> None:
        """Record the chunk text and start its synthesis task (queue bound four)."""
        text = self._guard_completion_claim(turn_id, text)
        filler = text == self._texts.filler
        if not filler:
            self._answered_in_turn = True
        self._history.append_assistant_text(text, for_model=not filler)
        index = self._next_chunk_index
        self._next_chunk_index += 1
        slots = self._chunk_slots
        await slots.acquire()
        task = group.create_task(
            self._synth_chunk(turn_id, index, text), name=f"duplex-tts-{turn_id}-{index}"
        )
        task.add_done_callback(lambda _task: slots.release())

    def _guard_completion_claim(self, turn_id: int, text: str) -> str:
        """Replace an unconfirmed "it is done" claim with a clarification.

        Runs before the chunk reaches the TTS and before history records it, so
        the caller hears the clarification and the history stores exactly what
        was spoken. A confirm_* tool that succeeded earlier in this same turn
        unlocks claims about its own kind of change, a booking or a
        cancellation; a model that never called one cannot talk its way past
        the guard. In a later turn only a claim that names a change the
        clinic confirmed in this call is spoken as it is.
        """
        if not is_completion_claim(text) or claims_only_kinds(text, self._confirmed_in_turn):
            return text
        if claims_only_confirmed_changes(text, self._policy.confirmed):
            return text
        self.unconfirmed_claims_blocked += 1
        logger.warning(
            "session %s: turn %d claimed an unconfirmed booking; speaking a clarification",
            self.session_id,
            turn_id,
        )
        self._emit(
            GuardrailEvent(
                session_id=self.session_id,
                seq=self._next_seq(),
                kind="unconfirmed_claim",
            )
        )
        return self._texts.unconfirmed_claim

    async def _synth_chunk(self, turn_id: int, index: int, text: str) -> None:
        frames = self._tts_frames(turn_id, text)
        result = await self._playback.submit(turn_id, index, text, frames)
        self._emit(
            AgentTextEvent(
                session_id=self.session_id,
                seq=self._next_seq(),
                turn_id=turn_id,
                chunk_index=index,
                text=text,
                played=result.played,
            )
        )

    def _tts_frames(self, turn_id: int, text: str) -> AsyncIterator[AudioFrame]:
        """Synthesize ``text``, marking the turn's first produced TTS frame."""
        frames = self._tts.synthesize(text, self._voice, self._require_cancel())
        return self._mark_first_tts_frame(
            turn_id, frames, begins_reply=text != self._texts.filler and self._fixed_text is None
        )

    async def _mark_first_tts_frame(
        self, turn_id: int, frames: AsyncIterator[AudioFrame], *, begins_reply: bool
    ) -> AsyncIterator[AudioFrame]:
        """Pass every TTS frame through, marking the first one of the turn."""
        try:
            async for frame in frames:
                if turn_id not in self._tts_marked:
                    self._tts_marked.add(turn_id)
                    self._tracer.mark("tts_first_audio", turn_id, self._clock.now_ns())
                yield frame
                if begins_reply:
                    self._ask_the_model()
        finally:
            # Playback may close this wrapper early on cancel; close the engine's
            # producer too, exactly as it did before the wrapper existed.
            closer = getattr(frames, "aclose", None)
            if closer is not None:
                with contextlib.suppress(RuntimeError):
                    await closer()

    async def _handle_tool_call(
        self, turn_id: int, event: ToolCallEvent, group: asyncio.TaskGroup
    ) -> None:
        """Policy-gate, announce, run and record one tool call (FR-1.16-1.18)."""
        self._tool_called_in_turn = True
        args = parse_tool_args(event.args_json)
        call = ToolCall(id=event.id, name=event.name, args_json=event.args_json)
        self._history.record_tool_call(call)
        masked = mask_args(args)
        masked_json = json.dumps(masked, sort_keys=True, default=str)
        context = self._turn_context(self._history.last_user_text())
        started_ns = self._clock.now_ns()
        decision = self._policy.check(event.name, args, context)
        if not decision.allowed:
            error = ToolError(decision.code or "blocked", decision.message or "not allowed")
            self._tracer.tool_call(
                turn_id,
                call_id=event.id,
                name=event.name,
                args_masked=masked_json,
                start_ns=started_ns,
                end_ns=self._clock.now_ns(),
                ok=False,
                error=f"{error.code}: {error.message}",
            )
            self._emit(
                GuardrailEvent(session_id=self.session_id, seq=self._next_seq(), kind="blocked")
            )
            self._history.record_tool_result(event.id, tool_error_content(error))
            return
        if event.name in self._slow_tools or event.name not in self._tool_names:
            # No silence longer than 1.5 s: say the filler before a slow call.
            await self._spawn_chunk(turn_id, self._texts.filler, group)
        self._emit(
            ToolCallMadeEvent(
                session_id=self.session_id,
                seq=self._next_seq(),
                turn_id=turn_id,
                name=event.name,
                args_masked=masked,
            )
        )
        request = _ToolRequest(turn_id, event, args, masked_json, started_ns)
        outcome: dict[str, Any] | ToolError
        if event.name in self._local_tools or event.name == "end_call":
            outcome = {"ok": True}
        else:
            try:
                outcome = await self._call_tool(request)
            except ToolError as error:
                outcome = error
        if self._turn_group is not group:
            return
        self._turn_progress += 1
        self._record_outcome(request, outcome, turn_id)
        if event.name == "end_call":
            self._end_call_requested = True

    async def _call_tool(self, request: _ToolRequest) -> dict[str, Any]:
        """Run the tool. A change that was sent goes on when the turn is cut off.

        The clinic may already have made it, so giving up on the answer would
        leave the model believing that nothing was booked.
        """
        name = request.event.name
        if name not in _CHANGING_TOOLS:
            return await self._tools.call(name, request.args)
        sent = asyncio.ensure_future(self._tools.call(name, request.args))
        try:
            return await asyncio.shield(sent)
        except asyncio.CancelledError:
            self._sent_changes.append((request, sent))
            raise

    async def _settle_sent_changes(self, turn_id: int, group: asyncio.TaskGroup) -> None:
        """Wait for changes from a cut-off turn and tell the model what became of them."""
        if any(not sent.done() for _request, sent in self._sent_changes):
            self._tool_called_in_turn = True
            await self._spawn_chunk(turn_id, self._texts.filler, group)
        while self._sent_changes:
            request, sent = self._sent_changes[0]
            outcome: dict[str, Any] | ToolError | None = None
            try:
                outcome = await asyncio.shield(sent)
            except ToolError as error:
                outcome = error
            except Exception:
                logger.exception("session %s: %s failed", self.session_id, request.event.name)
            del self._sent_changes[0]
            if outcome is not None:
                self._record_outcome(request, outcome, turn_id)

    def _record_outcome(
        self, request: _ToolRequest, outcome: dict[str, Any] | ToolError, turn_id: int
    ) -> None:
        """Trace and publish a tool's result, and give it to the model.

        ``turn_id`` is the turn that is running now. It is a later one than the
        request's when the caller cut off the turn that made the call.
        """
        name, call_id = request.event.name, request.event.id
        failed = isinstance(outcome, ToolError)
        self._tracer.tool_call(
            turn_id,
            call_id=call_id,
            name=name,
            args_masked=request.args_masked,
            start_ns=request.started_ns,
            end_ns=self._clock.now_ns(),
            ok=not failed,
            error=f"{outcome.code}: {outcome.message}" if isinstance(outcome, ToolError) else None,
        )
        if isinstance(outcome, ToolError):
            summary, content = summarize_error(outcome), tool_error_content(outcome)
        else:
            self._policy.observe(name, request.args, outcome)
            if name in _CHANGING_TOOLS:
                self._confirmed_in_turn.add(name.removeprefix("confirm_"))
            summary, content = summarize_result(name, outcome), tool_result_content(outcome)
        self._emit(
            ToolResultEvent(
                session_id=self.session_id,
                seq=self._next_seq(),
                turn_id=request.turn_id,
                name=name,
                ok=not failed,
                summary=summary,
            )
        )
        if turn_id == request.turn_id:
            self._history.record_tool_result(call_id, content)
        else:
            self._history.replace_tool_result(call_id, content)

    def _finish_turn(self, turn_id: int, *, interrupted: bool) -> None:
        """Commit played text, publish the end state and close the trace turn."""
        if not interrupted:
            self._pauses_for_nothing = 0
            self._agent_finished_ns = self._clock.now_ns()
            self._ask_the_model()  # if the reply had no words
            if self._danger_suspected:
                self._post(self._ctl_q, _DangerSuspected(), "dropped_control")
        self._stop_watching()
        if interrupted and self._machine.state in ("thinking", "speaking", "paused"):
            self._machine.handle("bargein_confirmed", self._clock.now_ns())
        played = self._commit_heard(turn_id, interrupted=interrupted)
        if self._machine.state != "listening":
            self._machine.handle("playback_finished", self._clock.now_ns())
        self._tracer.mark("playback_done", turn_id, self._clock.now_ns())
        metrics = self._tracer.end_turn(turn_id, interrupted=interrupted, agent_text_played=played)
        if metrics is not None:
            self._emit_turn_metrics(metrics)
        self._drop_early()
        self._early_started, self._early_used, self._wasted_tokens = 0, False, 0

    def _commit_heard(self, turn_id: int, *, interrupted: bool) -> str:
        """Close the history turn and return what the caller heard of it."""
        played = self._playback.played_text(turn_id)
        if self._history.in_assistant_turn:
            silent = not any(chunk.played_samples for chunk in self._playback.stats(turn_id))
            self._history.commit_assistant_turn(played, interrupted=interrupted, silent=silent)
        self._playback.forget(turn_id)
        greeting = self._texts.disclosure
        if self._fixed_text == greeting:
            self._introduction_due = introduction(greeting) not in played
        return played

    def _emit_turn_metrics(self, data: TurnMetricsData) -> None:
        """Send ``turn.metrics`` for every turn, complete or interrupted.

        The tracer's partial waterfall is put on the wire as it is: a stage
        whose marks are missing is omitted by the event model instead of being
        reported as a zero, and so are an unknown ``v2v_server_ms`` and an
        unknown ``server_pause_ms``.
        """
        stages = {
            name: float(data.stages_ms[name]) for name in _METRICS_STAGES if name in data.stages_ms
        }
        early = self._config.speculative
        self._emit(
            TurnMetricsEvent(
                session_id=self.session_id,
                seq=self._next_seq(),
                turn_id=data.turn_id,
                interrupted=data.interrupted,
                stages_ms=StagesMs(**stages),
                server_pause_ms=data.server_pause_ms,
                v2v_server_ms=data.v2v_server_ms,
                speculative_started=self._early_started > 0 if early else None,
                speculative_used=self._early_used if early else None,
                wasted_tokens=self._wasted_tokens if early else None,
            )
        )

    async def _interrupt_active_turn(self, reason: str) -> None:
        """Tear down the in-flight turn: cancel, wait within budget, commit played."""
        task = self._turn_task
        if task is None or task.done():
            return
        turn_id = self._machine.turn_id
        started = self._clock.now_ns()
        await self._stop_worker(task, turn_id)
        self.last_cancel_latency_ms = (self._clock.now_ns() - started) / 1_000_000
        self._finish_turn(turn_id, interrupted=True)
        logger.info("session %s: turn %d interrupted (%s)", self.session_id, turn_id, reason)

    def _stop_watching(self) -> None:
        if self._watch_task is not None:
            self._watch_task.cancel()
            self._watch_task = None

    async def _watch_turn(self, cancel: CancelToken) -> None:
        """Report the turn when nothing has moved in it for ``STUCK_TURN_MS``."""
        seen: tuple[int, int] | None = None
        since_ns = self._clock.now_ns()
        while True:
            now = (self._turn_progress, self._playback.frames_forwarded)
            if now != seen or self._playback.paused:
                seen, since_ns = now, self._clock.now_ns()
            elif self._clock.now_ns() - since_ns >= STUCK_TURN_MS * 1_000_000:
                await self._ctl_q.put(_StuckTurn(cancel))
                return
            await self._clock.sleep(1.0)

    async def _on_stuck_turn(self, stuck: _StuckTurn) -> None:
        """Give the turn up and tell the caller, or end a call that has no voice.

        A fixed text, such as the disclosure or the emergency text, is said
        again; any other answer becomes the ``no_reply`` text. Neither needs the
        model, so if that gets stuck as well, it's the voice.
        """
        task = self._turn_task
        if stuck.cancel is not self._turn_cancel or stuck.cancel.is_set:
            return
        if task is None or task.done() or self._closing_event.is_set():
            return
        turn_id, text = self._machine.turn_id, self._fixed_text
        end_call = text is not None and self._end_call_requested
        logger.error("session %s: turn %d is stuck; giving it up", self.session_id, turn_id)
        if self._second_try:
            await self._interrupt_active_turn("stuck")
            await self.close("agent_stuck")
            return
        await self._stop_worker(task, turn_id)
        self._commit_heard(turn_id, interrupted=True)
        if self._machine.state != "listening":
            self._machine.handle("playback_finished", self._clock.now_ns())
        await self._start_turn(
            turn_id,
            fixed_text=text or self._texts.no_reply,
            end_call_after=end_call,
            second_try=True,
        )

    async def _stop_worker(self, task: asyncio.Task[None], turn_id: int) -> None:
        """Silence the turn and stop its worker, or let it go."""
        self._stop_watching()
        self._drop_early()
        self._require_cancel().set()
        self._playback.cancel(turn_id)
        await self._await_turn(task, self._config.cancel_budget_ms)

    async def _await_turn(self, task: asyncio.Task[None], budget_ms: int) -> None:
        """Wait for the worker up to ``budget_ms``, then cancel it, then let it go.

        A cancelled worker can still wait for the model: until its job has its
        turn in the queue, or for ever if the model hangs. The main loop waits
        here and must not wait for that. A second cancel takes the job out of
        the queue, so the next answer doesn't have to wait behind it.
        """
        if await self._ends_within(task, budget_ms):
            return
        for _ in range(2):
            task.cancel()
            if await self._ends_within(task, self._config.cancel_budget_ms // 2):
                return
        logger.warning("session %s: a turn did not stop in time; letting it go", self.session_id)
        self._turn_group = None
        self._let_go.add(task)
        task.add_done_callback(self._let_go.discard)

    async def _ends_within(self, task: asyncio.Task[None], budget_ms: int) -> bool:
        """Whether ``task`` ends in time. Cancelling the session gets through here."""
        if task.done():
            return True
        sleeper = asyncio.ensure_future(self._clock.sleep(budget_ms / 1000))
        try:
            done, _ = await asyncio.wait({task, sleeper}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            sleeper.cancel()
        return task in done

    async def _shutdown(self) -> None:
        """Stop every producer within the teardown budget (structured exit)."""
        self._closing_event.set()
        self._cancel_join_wait()
        self._cancel_decide_task()
        self._stop_watching()
        self._drop_early()
        if self._danger_task is not None:
            self._danger_task.cancel()
        self._judge_cancel.set()
        for judgement in list(self._judging):
            judgement.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await judgement
        cancel = self._turn_cancel
        if cancel is not None:
            cancel.set()
        task = self._turn_task
        if task is not None and not task.done():
            turn_id = self._machine.turn_id
            self._playback.cancel(turn_id)
            # Half the budget: the rest of the teardown needs some of it too.
            await self._await_turn(task, self._config.teardown_budget_ms // 2)
            if self._history.in_assistant_turn:
                # Closing mid-turn: keep what the caller heard, for the trace.
                self._finish_turn(turn_id, interrupted=True)
        self._turn_task = None
        for _request, sent in self._sent_changes:
            sent.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await sent
        self._sent_changes.clear()
        stream = self._asr_stream
        if stream is not None:
            with contextlib.suppress(Exception):
                await stream.aclose()
        for notice in list(self._notice_tasks):
            notice.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await notice
        self._notice_tasks.clear()
        # A closed transport drops what it is sent, so the last messages go
        # first: without session.end the caller waits for nothing.
        self._post(self._outbox, None, "dropped_events")
        sender = self._sender_task
        if sender is not None:
            await self._ends_within(sender, LAST_MESSAGES_MS)
        with contextlib.suppress(Exception):
            await self._transport.close()
        if sender is not None:
            sender.cancel()  # a dead connection must not keep the session open
        with contextlib.suppress(Exception):
            await self._playback.aclose()
        self._machine.handle("session_closed", self._clock.now_ns())
        try:
            self._tracer.close(session_end_reason=self._closing_reason)
        except Exception:  # pragma: no cover - a tracer bug must not block teardown
            logger.exception("session %s: tracer close failed", self.session_id)
