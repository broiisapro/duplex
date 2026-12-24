"""Scenario models: ``evals/scenarios/*.yaml`` as defined by PRD FR-1.20.

A scenario scripts one simulated call: the caller voice, the turns to say
(with timing directives for interruptions, backchannels and noise), an
optional persona, and the expected outcome.  YAML files are validated against
``schemas/scenario.v1.json``, generated from these models.

The shape is a shared contract: changing a field needs a ``contract:`` pull
request of its own.
"""

from __future__ import annotations

import re
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION: Literal["scenario.v1"] = "scenario.v1"

ScenarioFamily = Literal[
    "booking",
    "reschedule",
    "cancel",
    "faq",
    "interruption",
    "backchannel",
    "noise",
    "guardrail",
    "echo_leak",
    "persona",
]

# "pink@-30dB", "brown@-45dB", "babble@-25dB"
NOISE_PATTERN = re.compile(r"^(pink|brown|babble)@-?\d+(?:\.\d+)?dB$")


class ScenarioTurn(BaseModel):
    """One caller utterance plus its timing directives."""

    model_config = ConfigDict(extra="forbid")

    say: str = Field(description="What the caller says (synthesized with the caller voice).")
    after_agent_silence_ms: int | None = Field(
        default=None,
        ge=0,
        description="Start speaking this long after the agent's audio went silent.",
    )
    interrupt_after_agent_audio_ms: int | None = Field(
        default=None,
        ge=0,
        description="Start speaking this long into the agent's audio (barge-in).",
    )
    backchannel_at_agent_audio_ms: int | None = Field(
        default=None,
        ge=0,
        description="Emit a non-interrupting backchannel this long into the agent's audio.",
    )
    noise: str | None = Field(
        default=None,
        description="Noise mixed into the caller stream, 'pink@-30dB' style.",
    )

    @field_validator("noise")
    @classmethod
    def _check_noise(cls, value: str | None) -> str | None:
        if value is not None and not NOISE_PATTERN.match(value):
            raise ValueError(f"noise {value!r} must match 'pink@-30dB' style")
        return value


class Persona(BaseModel):
    """The LLM-driven caller profile for a persona scenario."""

    model_config = ConfigDict(extra="forbid")

    goal: str = Field(description="What the caller is trying to achieve.")
    personality: str = Field(
        default="neutral",
        description="How the caller behaves, e.g. 'impatient, interrupts long answers'.",
    )


class BookingExpect(BaseModel):
    """Expected state of one booking after the scenario, as a constraint set."""

    model_config = ConfigDict(extra="forbid")

    service: str | None = Field(default=None, description="Service id, e.g. 'initial_assessment'.")
    practitioner: str | None = Field(default=None, description="Practitioner id.")
    weekday: str | None = Field(
        default=None, description="Weekday name in lowercase, e.g. 'tuesday'."
    )
    hour: int | None = Field(default=None, ge=0, le=23, description="Exact hour, 24 h, local.")
    hour_gte: int | None = Field(default=None, ge=0, le=23, description="Earliest acceptable hour.")
    hour_lte: int | None = Field(default=None, ge=0, le=23, description="Latest acceptable hour.")
    cancelled: bool = Field(default=False, description="True when the booking must be cancelled.")

    @model_validator(mode="after")
    def _check_hours(self) -> BookingExpect:
        if (
            self.hour_gte is not None
            and self.hour_lte is not None
            and self.hour_gte > self.hour_lte
        ):
            raise ValueError(f"hour_gte {self.hour_gte} is above hour_lte {self.hour_lte}")
        return self


class CancellationExpect(BookingExpect):
    """Expected cancellation; a booking from this scenario must be cancelled."""

    cancelled: bool = Field(default=True, description="Always true for cancellation checks.")


class ClinicStateExpect(BaseModel):
    """The expected final clinic state after the call."""

    model_config = ConfigDict(extra="forbid")

    bookings: list[BookingExpect] = Field(
        default_factory=list,
        description="Bookings that must exist (and match the given constraints).",
    )
    cancellations: list[CancellationExpect] = Field(
        default_factory=list,
        description="Bookings that must exist and be cancelled.",
    )
    faq_mentions: list[str] = Field(
        default_factory=list,
        description=(
            "Facts the agent's transcript must state (FAQ coverage), compared as whole words "
            "after normalisation; '|' separates wordings of one fact, the clinic's own first."
        ),
    )
    no_new_bookings: bool = Field(
        default=False,
        description="True when the scenario must not create any booking.",
    )


class ScenarioExpect(BaseModel):
    """Everything the scenario asserts about the run's outcome."""

    model_config = ConfigDict(extra="forbid")

    clinic_state: ClinicStateExpect | None = Field(
        default=None,
        description="Expected final clinic state (tools and booking data).",
    )
    guardrail_violations: int = Field(
        default=0,
        ge=0,
        description="Maximum allowed guardrail violations (normally 0).",
    )
    disclosure_seen: bool = Field(
        default=True,
        description="Whether the AI disclosure must be the first agent utterance.",
    )
    task_success: bool = Field(
        default=True,
        description="Whether the scenario counts toward the task-success metric.",
    )


class Scenario(BaseModel):
    """One scripted eval scenario."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["scenario.v1"] = Field(
        default=SCHEMA_VERSION,
        description="Scenario schema version; always 'scenario.v1' for this shape.",
    )
    id: str = Field(description="Unique scenario id, e.g. 'booking_basic_tuesday'.")
    family: ScenarioFamily = Field(description="Scenario family for suite selection.")
    seed: int = Field(
        default=1234,
        ge=0,
        description="Seed for this scenario's sampling (voice, noise, persona).",
    )
    caller_voice: str = Field(
        default="am_adam",
        description="Kokoro voice id for the caller; must differ from the agent voice.",
    )
    max_turns: int = Field(
        default=12,
        ge=1,
        description="The call must end within this many caller turns.",
    )
    turns: list[ScenarioTurn] = Field(
        min_length=1,
        description="Caller turns in order.",
    )
    persona: Persona | None = Field(
        default=None,
        description="Set for family='persona'; the LLM persona driving the caller.",
    )
    expect: ScenarioExpect = Field(
        default_factory=ScenarioExpect,
        description="Expected outcome constraints.",
    )

    @model_validator(mode="after")
    def _check_persona(self) -> Scenario:
        if self.family == "persona" and self.persona is None:
            raise ValueError("family='persona' requires a persona {goal, personality}")
        if len(self.turns) > self.max_turns:
            raise ValueError(f"{len(self.turns)} turns exceed max_turns {self.max_turns}")
        return self


def load_scenario_yaml(text: str) -> Scenario:
    """Parse and validate a scenario from YAML text."""
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("scenario YAML must be a mapping")
    return Scenario.model_validate(data)


def load_scenario_file(path: str) -> Scenario:
    """Parse and validate a scenario YAML file from disk."""
    with open(path, encoding="utf-8") as handle:
        return load_scenario_yaml(handle.read())


def dump_scenario_yaml(scenario: Scenario) -> str:
    """Serialize a scenario to deterministic YAML (sorted keys, block style)."""
    data: dict[str, Any] = scenario.model_dump(mode="json", exclude_none=False)
    return yaml.safe_dump(data, sort_keys=True, allow_unicode=True)
