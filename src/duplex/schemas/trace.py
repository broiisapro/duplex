"""Trace file models: ``trace.v1.json`` as defined by PRD section 9.

A trace records one session: the engines used, one entry per user turn with
the text the caller and agent exchanged, which turns were interrupted, the
stage timing marks, and every tool call.  Every ``t`` value is an integer
number of nanoseconds on the **server's monotonic clock**, relative to session
start; wall-clock time is never used for durations.

Naming note: this file keeps the PRD section 9 mark names (``llm_first_token``,
``tts_first_audio``); the data-channel ``turn.metrics`` event uses the shorter
stage names (``llm_ttft``, ``tts_first_audio``).  Consumers of the timeline
view (``web/src/timeline.ts``) read this file's names.

The shape is frozen after wave 02: changing a field requires an
orchestrator-approved contract PR.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION: Literal["trace.v1"] = "trace.v1"

# The pipeline stages that a turn's marks must respect, in order.  Not every
# stage is present for every turn (an interrupted turn may never reach
# ``first_frame_out``), but whatever is present must respect this order:
#   speech_end <= eot <= llm_first_token <= tts_first_audio <= first_frame_out
# and ``asr_final`` may land anywhere between ``speech_end`` and
# ``llm_first_token`` (the final transcript and the end-of-turn decision are
# produced concurrently after the turn commits).
PIPELINE_ORDER: tuple[str, ...] = (
    "speech_end",
    "eot",
    "llm_first_token",
    "tts_first_audio",
    "first_frame_out",
)


class TurnMarks(BaseModel):
    """Stage timing marks for one turn: int ns, server monotonic, from session start."""

    model_config = ConfigDict(extra="allow")

    speech_end: int | None = Field(
        default=None,
        ge=0,
        description="Time of the last caller speech sample of the turn, per the VAD segment.",
    )
    eot: int | None = Field(
        default=None,
        ge=0,
        description="End-of-turn decision (the endpointer committed the turn).",
    )
    asr_final: int | None = Field(
        default=None,
        ge=0,
        description="The turn's final ASR transcript was produced.",
    )
    llm_first_token: int | None = Field(
        default=None,
        ge=0,
        description="The LLM emitted its first output token (PRD 'llm_first_token').",
    )
    tts_first_audio: int | None = Field(
        default=None,
        ge=0,
        description="First synthesized audio frame for the turn was ready.",
    )
    first_frame_out: int | None = Field(
        default=None,
        ge=0,
        description="The first outbound audio frame for the turn reached the transport.",
    )

    @model_validator(mode="after")
    def _check_order(self) -> TurnMarks:
        values = {name: getattr(self, name) for name in PIPELINE_ORDER}
        previous_name: str | None = None
        previous: int | None = None
        for name in PIPELINE_ORDER:
            value = values[name]
            if value is None:
                continue
            if previous is not None and value < previous:
                raise ValueError(f"mark {name} ({value}) is before {previous_name} ({previous})")
            previous_name, previous = name, value
        speech_end = self.speech_end
        asr_final = self.asr_final
        llm_first_token = self.llm_first_token
        if asr_final is not None and speech_end is not None and asr_final < speech_end:
            raise ValueError(f"mark asr_final ({asr_final}) is before speech_end ({speech_end})")
        if asr_final is not None and llm_first_token is not None and asr_final > llm_first_token:
            raise ValueError(
                f"mark asr_final ({asr_final}) is after llm_first_token ({llm_first_token})"
            )
        for name, value in (self.model_extra or {}).items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"extra mark {name!r} must be a non-negative integer of ns")
        return self


class ToolCallTrace(BaseModel):
    """One tool call made during a turn."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(description="Provider-assigned tool call id.")
    name: str = Field(description="Tool name as exposed to the LLM.")
    args_json: str | None = Field(
        default=None,
        description="JSON-encoded tool arguments, as emitted by the LLM.",
    )
    ok: bool | None = Field(default=None, description="False when the tool returned an error.")
    error: str | None = Field(default=None, description="Tool error code or message when ok=False.")
    t_ms: int | None = Field(
        default=None,
        ge=0,
        description="Tool call duration in integer milliseconds (server monotonic).",
    )


class TurnTrace(BaseModel):
    """One user turn: text, interruption flag, stage marks and tool calls."""

    model_config = ConfigDict(extra="forbid")

    turn_id: int = Field(ge=0, description="Monotonic per-session turn number.")
    user_text: str = Field(
        default="",
        description="Final ASR transcript of the caller for this turn ('' when none).",
    )
    agent_text_played: str = Field(
        default="",
        description=(
            "Agent text actually played, tracked at chunk granularity. When the turn was "
            "interrupted the entry ends with an em dash."
        ),
    )
    interrupted: bool = Field(
        default=False,
        description="True when a confirmed barge-in cancelled the turn.",
    )
    t: TurnMarks = Field(default_factory=TurnMarks, description="Stage timing marks (int ns).")
    tool_calls: list[ToolCallTrace] = Field(
        default_factory=list,
        description="Every tool call attempted during the turn, in order.",
    )


class TraceFile(BaseModel):
    """A whole session trace: ``runs/<session_id>/trace.v1.json``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["trace.v1"] = Field(
        default=SCHEMA_VERSION,
        description="Trace schema version; always 'trace.v1' for this shape.",
    )
    session_id: str = Field(description="Session identifier, e.g. 's-0001'.")
    engines: dict[str, str] = Field(
        default_factory=dict,
        description="Engines used by role, e.g. {'asr': 'parakeet', 'llm': 'qwen3-4b'}.",
    )
    turns: list[TurnTrace] = Field(default_factory=list, description="Turns in session order.")
    session_end_reason: str | None = Field(
        default=None,
        description=(
            "Why the session ended: caller_hangup | agent_end_call | max_turns | error | timeout."
        ),
    )

    @model_validator(mode="after")
    def _check_turns(self) -> TraceFile:
        seen: set[int] = set()
        for turn in self.turns:
            if turn.turn_id in seen:
                raise ValueError(f"duplicate turn_id {turn.turn_id}")
            seen.add(turn.turn_id)
        ids = [turn.turn_id for turn in self.turns]
        if ids != sorted(ids):
            raise ValueError("turns must be ordered by turn_id")
        return self


def validate_trace(data: Any) -> TraceFile:
    """Validate a decoded JSON object as a trace and return the model."""
    return TraceFile.model_validate(data)
