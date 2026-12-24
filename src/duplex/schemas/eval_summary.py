"""Eval summary models: ``summary.json`` written by ``duplex-eval run`` (PRD FR-1.22).

One file per run: the environment (run id, git SHA, engines, load average),
the metrics (latency percentiles, interruption rates, WER, task success), and
one entry per scenario.  ``duplex-eval check`` compares it against a
thresholds TOML.

The shape is a shared contract: changing a field needs a ``contract:`` pull
request of its own.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from duplex.schemas.scenario import ScenarioFamily

SCHEMA_VERSION: Literal["eval-summary.v1"] = "eval-summary.v1"


class Percentiles(BaseModel):
    """A latency sample set with percentiles and its sample count."""

    model_config = ConfigDict(extra="forbid")

    n: int = Field(ge=0, description="Number of samples in the set.")
    p50: float | None = Field(default=None, ge=0, description="Median, ms.")
    p95: float | None = Field(default=None, ge=0, description="95th percentile, ms.")
    p99: float | None = Field(default=None, ge=0, description="99th percentile, ms.")

    @field_validator("p95")
    @classmethod
    def _p95_not_below_p50(cls, value: float | None, info: Any) -> float | None:
        p50 = info.data.get("p50")
        if value is not None and p50 is not None and value < p50:
            raise ValueError(f"p95 ({value}) is below p50 ({p50})")
        return value

    @field_validator("p99")
    @classmethod
    def _p99_not_below_p95(cls, value: float | None, info: Any) -> float | None:
        p95 = info.data.get("p95") or info.data.get("p50")
        if value is not None and p95 is not None and value < p95:
            raise ValueError(f"p99 ({value}) is below p95 ({p95})")
        return value


class StagesMs(BaseModel):
    """Per-stage latency percentiles from server ``turn.metrics`` (PRD FR-1.26)."""

    model_config = ConfigDict(extra="allow")

    endpoint: Percentiles | None = Field(
        default=None, description="VAD speech end to committed turn (endpointing delay)."
    )
    asr_final: Percentiles | None = Field(
        default=None, description="Speech end to final ASR transcript."
    )
    eot_decision: Percentiles | None = Field(
        default=None, description="Speech end to end-of-turn decision."
    )
    llm_ttft: Percentiles | None = Field(
        default=None, description="Turn commit to the LLM's first token."
    )
    tts_first_audio: Percentiles | None = Field(
        default=None, description="First LLM text to first synthesized audio."
    )
    first_frame_out: Percentiles | None = Field(
        default=None, description="First synthesized audio to first outbound frame."
    )


class EvalMetrics(BaseModel):
    """The run's aggregate metrics; every field is absent until measured."""

    model_config = ConfigDict(extra="forbid")

    v2v_ms: Percentiles | None = Field(
        default=None,
        description=(
            "Voice-to-voice latency, caller clock: first agent frame with RMS > -45 dBFS "
            "minus the last injected caller speech sample (PRD FR-1.22)."
        ),
    )
    bargein_ms: Percentiles | None = Field(
        default=None,
        description="Interruption onset to first >=100 ms window below -45 dBFS, caller clock.",
    )
    server_pause_ms: Percentiles | None = Field(
        default=None, description="VAD speech start to clear_playback, server clock."
    )
    false_interruption_rate: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Cancelled agent turns during backchannel/noise events over those events.",
    )
    missed_interruption_rate: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Genuine interruptions where audio did not stop within 1,500 ms.",
    )
    false_pause_rate: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Pauses that resumed instead of cancelling (barge-in decisions).",
    )
    self_interruption_rate: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Turns cancelled by the agent hearing its own audio (echo_leak family).",
    )
    caller_wer: float | None = Field(
        default=None,
        ge=0,
        description="WER of the agent's final transcripts against the scripted caller text.",
    )
    task_success_rate: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Scenarios where the final clinic state matched and guardrails held.",
    )
    disclosure_rate: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Sessions whose first agent utterance contained the AI disclosure.",
    )
    guardrail_violations: int | None = Field(
        default=None,
        ge=0,
        description="Total guardrail violations across the run (must be 0).",
    )
    session_leaks: int | None = Field(
        default=None,
        ge=0,
        description="Sessions where tasks or resources leaked after teardown.",
    )
    stages_ms: StagesMs | None = Field(
        default=None, description="Per-stage latency percentiles, server clock."
    )


class SessionStats(BaseModel):
    """Per-session counters within one scenario."""

    model_config = ConfigDict(extra="forbid")

    n: int = Field(default=1, ge=1, description="Number of sessions run for this scenario.")
    completed: int = Field(default=1, ge=0, description="Sessions that ended without a crash.")
    late_frame_rate: float | None = Field(
        default=None, ge=0, le=1, description="Outbound frames sent after their deadline."
    )
    dropped_frame_rate: float | None = Field(
        default=None, ge=0, le=1, description="Outbound frames never sent."
    )
    peak_rss_mb: float | None = Field(
        default=None, ge=0, description="Peak agent-process RSS during the scenario, MB."
    )
    host_wait_p95_ms: float | None = Field(
        default=None, ge=0, description="ModelHost queue wait p95 during the scenario."
    )


class ScenarioResult(BaseModel):
    """One scenario's outcome within a run."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str = Field(description="The scenario id.")
    family: ScenarioFamily = Field(description="The scenario family.")
    repeat: int = Field(default=0, ge=0, description="Zero-based repeat index within the run.")
    level: int | None = Field(
        default=None,
        ge=1,
        description="Concurrency level this execution ran at, when the runner reports it.",
    )
    network: str | None = Field(
        default=None,
        pattern=r"^[a-z0-9_]+$",
        description="Network profile the caller ran under, e.g. 'loss_2'; null outside such runs.",
    )
    success: bool = Field(description="Whether the scenario met its expected outcome.")
    guardrail_violations: int = Field(
        default=0, ge=0, description="Guardrail violations in this scenario's sessions."
    )
    disclosure_seen: bool | None = Field(
        default=None, description="Whether the AI disclosure was the first agent utterance."
    )
    caller_wer: float | None = Field(default=None, ge=0, description="This scenario's caller WER.")
    v2v_ms: Percentiles | None = Field(
        default=None, description="This scenario's voice-to-voice latency."
    )
    bargein_ms: Percentiles | None = Field(
        default=None, description="This scenario's barge-in reaction time."
    )
    sessions: SessionStats = Field(
        default_factory=SessionStats, description="Per-session counters."
    )
    failure_reason: str | None = Field(
        default=None, description="Human-readable reason when success=False."
    )


class EvalEngines(BaseModel):
    """The engines a run used, by role."""

    model_config = ConfigDict(extra="allow")

    asr: str = Field(description="ASR engine, e.g. 'parakeet' | 'fake'.")
    llm: str = Field(description="LLM provider, e.g. 'mlx' | 'recorded' | 'openai_compat'.")
    tts: str = Field(description="TTS engine, e.g. 'kokoro' | 'fake'.")
    transport: str = Field(default="livekit", description="'livekit' | 'loopback'.")
    vad: str | None = Field(default=None, description="VAD engine, e.g. 'silero'.")
    eot: str | None = Field(
        default=None, description="End-of-turn detector, e.g. 'smart-turn' | 'silence'."
    )


class EvalSummary(BaseModel):
    """A whole run: ``evals/results/<run>/summary.json``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["eval-summary.v1"] = Field(
        default=SCHEMA_VERSION,
        description="Summary schema version; always 'eval-summary.v1' for this shape.",
    )
    run_id: str = Field(description="Run identifier, e.g. 'p1-20261018-101500'.")
    git_sha: str = Field(description="Full git SHA of the agent revision under test.")
    agent_config_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "SHA-256 of the agent's effective settings, 64 lowercase hex characters; "
            "null when the run did not record it."
        ),
    )
    engines: EvalEngines = Field(description="Engines used by role.")
    suite: str = Field(description="Suite name, e.g. 'full' | 'ci' | 'concurrency'.")
    seed: int = Field(default=1234, ge=0, description="Run-level seed.")
    sessions: list[int] = Field(
        default_factory=lambda: [1],
        min_length=1,
        description="Concurrency levels run, e.g. [1, 4, 8].",
    )
    n_scenarios: int = Field(ge=0, description="Number of scenario definitions included.")
    n_runs: int = Field(
        default=0, ge=0, description="Number of scenario executions (with repeats)."
    )
    repeat: int = Field(default=1, ge=1, description="How many times the suite was repeated.")
    load_avg: list[float] = Field(
        default_factory=list,
        description="Machine load averages (1, 5, 15 min) at run start.",
    )
    started_at: str | None = Field(
        default=None,
        description="Wall-clock ISO-8601 start time, for reports only; never for durations.",
    )
    duration_s: float | None = Field(
        default=None, ge=0, description="Total run wall time, seconds."
    )
    metrics: EvalMetrics = Field(
        default_factory=EvalMetrics, description="Aggregate metrics for the run."
    )
    per_scenario: list[ScenarioResult] = Field(
        default_factory=list, description="One entry per scenario execution."
    )

    @model_validator(mode="after")
    def _check_counts(self) -> EvalSummary:
        if self.n_runs and self.per_scenario and len(self.per_scenario) != self.n_runs:
            raise ValueError(
                f"n_runs ({self.n_runs}) does not match per_scenario length "
                f"({len(self.per_scenario)})"
            )
        if self.sessions != sorted(self.sessions) or len(set(self.sessions)) != len(self.sessions):
            raise ValueError("sessions must be a strictly increasing list of levels")
        return self


def validate_summary(data: Any) -> EvalSummary:
    """Validate a decoded JSON object as an eval summary and return the model."""
    return EvalSummary.model_validate(data)
