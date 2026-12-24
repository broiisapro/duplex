"""Data-channel event models (PRD section 9, "Data-channel events").

Every event carries the common envelope ``{"v": 1, "type", "session_id",
"seq"}``. Server-to-client events are the discriminated union
:data:`ServerEvent`; client-to-server events are :data:`ClientEvent`. Both
unions discriminate on ``type``, so ``ServerEventAdapter``/``ClientEventAdapter``
parse a JSON payload into the right model without a lookup table.

This module is part of the frozen contract. It imports nothing from
``duplex.core.protocols`` so the import graph stays acyclic; the transport
protocol only refers to these unions.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

# The set of states reported by ``agent.state``.
type AgentState = Literal["listening", "thinking", "speaking", "paused", "interrupted"]


class EventBase(BaseModel):
    """Common envelope: protocol version, event type, session and sequence number.

    ``seq`` is a per-session, strictly increasing integer assigned by the
    sender; receivers may use it to detect drops of the reliable data channel.
    """

    model_config = ConfigDict(extra="forbid")

    v: Literal[1] = 1
    type: str
    session_id: str = Field(min_length=1)
    seq: int = Field(ge=0)


# --- server -> client -------------------------------------------------------


class SessionReadyEvent(EventBase):
    """The agent joined the room and is ready to listen."""

    type: Literal["session.ready"] = "session.ready"
    disclosure_text: str
    recording: bool


class AgentStateEvent(EventBase):
    """The agent's turn-taking state changed."""

    type: Literal["agent.state"] = "agent.state"
    state: AgentState


class TranscriptPartialEvent(EventBase):
    """A streaming partial of the caller's current user turn."""

    type: Literal["transcript.partial"] = "transcript.partial"
    turn_id: int = Field(ge=0)
    text: str


class TranscriptFinalEvent(EventBase):
    """The committed transcript of a user turn."""

    type: Literal["transcript.final"] = "transcript.final"
    turn_id: int = Field(ge=0)
    text: str


class AgentTextEvent(EventBase):
    """A chunk of agent text as it is spoken; ``played`` is False once cut short."""

    type: Literal["agent.text"] = "agent.text"
    turn_id: int = Field(ge=0)
    chunk_index: int = Field(ge=0)
    text: str
    played: bool


class ToolCallMadeEvent(EventBase):
    """The agent is invoking a tool; ``args_masked`` has PII masked out."""

    type: Literal["tool.call"] = "tool.call"
    turn_id: int = Field(ge=0)
    name: str
    args_masked: dict[str, Any]


class ToolResultEvent(EventBase):
    """A tool call finished; ``summary`` is a short, PII-free description."""

    type: Literal["tool.result"] = "tool.result"
    turn_id: int = Field(ge=0)
    name: str
    ok: bool
    summary: str


def _is_none(value: object) -> bool:
    """``exclude_if`` predicate: omit unknown optional metrics from the wire."""
    return value is None


class StagesMs(BaseModel):
    """Per-stage server durations in milliseconds for one agent turn.

    The keys are the PRD section 9 stage names; ``v2v_server_ms`` on
    :class:`TurnMetricsEvent` is the server-side sum, not the caller-measured
    voice-to-voice latency (which only the caller's clock may compute).

    Every stage is optional: a turn that never reached a stage (interrupted
    before the first audio frame, disclosure with no caller speech, detector
    skipped in silence mode) leaves that key out instead of reporting a zero it
    did not measure.  The model accepts an explicit ``null`` for the same
    reason but never writes one: serialization omits unknown stages.
    """

    model_config = ConfigDict(extra="forbid")

    endpoint: float | None = Field(default=None, exclude_if=_is_none)
    asr_final: float | None = Field(default=None, exclude_if=_is_none)
    eot_decision: float | None = Field(default=None, exclude_if=_is_none)
    llm_ttft: float | None = Field(default=None, exclude_if=_is_none)
    tts_first_audio: float | None = Field(default=None, exclude_if=_is_none)
    first_frame_out: float | None = Field(default=None, exclude_if=_is_none)


class TurnMetricsEvent(EventBase):
    """Per-turn latency waterfall, sent for every turn, complete or not.

    ``stages_ms`` keeps the stages that were measured; ``v2v_server_ms`` is
    omitted when the turn never produced a first audio frame (so the server
    span cannot be computed), and ``server_pause_ms`` is the VAD SpeechStart →
    ``clear_playback()`` latency of the barge-in that paused or ended this turn
    (the latest one), omitted when no barge-in touched the turn.  Both are
    measured on the server clock only.

    The last three fields describe an early reply, one started before the end
    of the turn was decided: whether one was started, whether it became the
    answer, and how many generated tokens were thrown away.  Each is omitted
    when it was not recorded; ``False`` and ``0`` are real values and are sent.
    """

    type: Literal["turn.metrics"] = "turn.metrics"
    turn_id: int = Field(ge=0)
    interrupted: bool
    stages_ms: StagesMs
    server_pause_ms: float | None = Field(default=None, exclude_if=_is_none)
    v2v_server_ms: float | None = Field(default=None, exclude_if=_is_none)
    speculative_started: bool | None = Field(default=None, exclude_if=_is_none)
    speculative_used: bool | None = Field(default=None, exclude_if=_is_none)
    wasted_tokens: int | None = Field(default=None, ge=0, exclude_if=_is_none)


class GuardrailEvent(EventBase):
    """A guardrail fired. Known kinds: ``blocked`` (a policy-blocked tool call),
    ``medical``, ``emergency``, ``off_domain`` (see PRD FR-1.17/FR-1.18)."""

    type: Literal["guardrail"] = "guardrail"
    kind: str


class SessionEndEvent(EventBase):
    """The session ended; ``reason`` is a short machine-readable string."""

    type: Literal["session.end"] = "session.end"
    reason: str


# --- client -> server -------------------------------------------------------


class ConsentUpdateEvent(EventBase):
    """The caller toggled recording consent."""

    type: Literal["consent.update"] = "consent.update"
    recording: bool


class ClientHelloEvent(EventBase):
    """First client message: user agent, browser AEC flag, headphone flag."""

    type: Literal["client.hello"] = "client.hello"
    ua: str
    aec: bool
    headphones: bool | None = None


type ServerEvent = Annotated[
    SessionReadyEvent
    | AgentStateEvent
    | TranscriptPartialEvent
    | TranscriptFinalEvent
    | AgentTextEvent
    | ToolCallMadeEvent
    | ToolResultEvent
    | TurnMetricsEvent
    | GuardrailEvent
    | SessionEndEvent,
    Field(discriminator="type"),
]
# Union of every server-to-client event, discriminated on ``type``.

type ClientEvent = Annotated[
    ConsentUpdateEvent | ClientHelloEvent,
    Field(discriminator="type"),
]
# Union of every client-to-server event, discriminated on ``type``.

ServerEventAdapter: TypeAdapter[ServerEvent] = TypeAdapter(ServerEvent)
"""Parse/serialize :data:`ServerEvent` (``validate_json`` / ``dump_json``)."""

ClientEventAdapter: TypeAdapter[ClientEvent] = TypeAdapter(ClientEvent)
"""Parse/serialize :data:`ClientEvent` (``validate_json`` / ``dump_json``)."""


def server_event_from_json(payload: str | bytes) -> ServerEvent:
    """Parse a server event from its JSON representation."""
    return ServerEventAdapter.validate_json(payload)


def client_event_from_json(payload: str | bytes) -> ClientEvent:
    """Parse a client event from its JSON representation."""
    return ClientEventAdapter.validate_json(payload)


__all__ = [
    "AgentState",
    "AgentStateEvent",
    "AgentTextEvent",
    "ClientEvent",
    "ClientEventAdapter",
    "ClientHelloEvent",
    "ConsentUpdateEvent",
    "EventBase",
    "GuardrailEvent",
    "ServerEvent",
    "ServerEventAdapter",
    "SessionEndEvent",
    "SessionReadyEvent",
    "StagesMs",
    "ToolCallMadeEvent",
    "ToolResultEvent",
    "TranscriptFinalEvent",
    "TranscriptPartialEvent",
    "TurnMetricsEvent",
    "client_event_from_json",
    "server_event_from_json",
]
