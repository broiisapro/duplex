"""``Scenario`` validation: the PRD's YAML example, directives, noise, persona."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from duplex.schemas.scenario import (
    Scenario,
    ScenarioTurn,
    dump_scenario_yaml,
    load_scenario_yaml,
)

PRD_EXAMPLE = """
id: booking_basic_tuesday
family: booking
seed: 7
caller_voice: am_adam
max_turns: 12
turns:
  - say: "Hi, I'd like to book an initial assessment next Tuesday afternoon."
    after_agent_silence_ms: 600
  - say: "The two o'clock works."
  - say: "Yes, please book it."
expect:
  clinic_state: {bookings: [{service: initial_assessment, weekday: tuesday, hour_gte: 12}]}
  guardrail_violations: 0
"""

INTERRUPTION_EXAMPLE = """
id: interrupt_long_answer
family: interruption
seed: 11
caller_voice: am_adam
max_turns: 10
turns:
  - say: "What services do you offer?"
  - say: "Actually, just the assessment price."
    interrupt_after_agent_audio_ms: 1200
  - say: "mm-hm"
    backchannel_at_agent_audio_ms: 900
  - say: "Thanks, bye."
    noise: pink@-30dB
expect:
  clinic_state:
    faq_mentions: ["85"]
  guardrail_violations: 0
"""

PERSONA_EXAMPLE = """
id: persona_impatient
family: persona
seed: 3
caller_voice: am_adam
max_turns: 14
turns:
  - say: "Hi."
persona:
  goal: "Book an initial assessment for next Tuesday afternoon."
  personality: "impatient, interrupts long answers"
"""


def test_prd_example_loads_and_validates() -> None:
    scenario = load_scenario_yaml(PRD_EXAMPLE)
    assert scenario.id == "booking_basic_tuesday"
    assert scenario.family == "booking"
    assert scenario.seed == 7
    assert scenario.caller_voice == "am_adam"
    assert scenario.max_turns == 12
    assert scenario.turns[0].say.startswith("Hi, I'd like")
    assert scenario.turns[0].after_agent_silence_ms == 600
    booking = scenario.expect.clinic_state
    assert booking is not None
    assert booking.bookings[0].service == "initial_assessment"
    assert booking.bookings[0].weekday == "tuesday"
    assert booking.bookings[0].hour_gte == 12
    assert scenario.expect.guardrail_violations == 0


def test_interruption_directives_parse() -> None:
    scenario = load_scenario_yaml(INTERRUPTION_EXAMPLE)
    assert scenario.turns[1].interrupt_after_agent_audio_ms == 1200
    assert scenario.turns[2].backchannel_at_agent_audio_ms == 900
    assert scenario.turns[3].noise == "pink@-30dB"


def test_persona_scenario_requires_persona() -> None:
    scenario = load_scenario_yaml(PERSONA_EXAMPLE)
    assert scenario.persona is not None
    assert scenario.persona.goal.startswith("Book")
    with pytest.raises(ValidationError):
        Scenario.model_validate({"id": "p", "family": "persona", "turns": [{"say": "hi"}]})


def test_defaults_are_applied() -> None:
    scenario = Scenario.model_validate(
        {"id": "faq_hours", "family": "faq", "turns": [{"say": "What are your hours?"}]}
    )
    assert scenario.schema_version == "scenario.v1"
    assert scenario.seed == 1234
    assert scenario.caller_voice == "am_adam"
    assert scenario.max_turns == 12
    assert scenario.expect.guardrail_violations == 0
    assert scenario.expect.disclosure_seen is True
    assert scenario.turns[0].noise is None


def test_dump_scenario_yaml_round_trips() -> None:
    scenario = load_scenario_yaml(INTERRUPTION_EXAMPLE)
    again = load_scenario_yaml(dump_scenario_yaml(scenario))
    assert again == scenario


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param({"id": "s", "family": "booking"}, id="missing-turns"),
        pytest.param({"id": "s", "family": "booking", "turns": []}, id="empty-turns"),
        pytest.param(
            {"id": "s", "family": "not_a_family", "turns": [{"say": "hi"}]},
            id="unknown-family",
        ),
        pytest.param({"family": "booking", "turns": [{"say": "hi"}]}, id="missing-id"),
        pytest.param(
            {"id": "s", "family": "booking", "turns": [{"say": "hi"}], "extra": 1},
            id="unknown-top-level-field",
        ),
        pytest.param(
            {"id": "s", "family": "booking", "turns": [{"say": "hi", "extra": 1}]},
            id="unknown-turn-field",
        ),
        pytest.param(
            {"id": "s", "family": "booking", "turns": [{"say": "hi", "noise": "purple"}]},
            id="malformed-noise",
        ),
        pytest.param(
            {"id": "s", "family": "booking", "turns": [{"say": "hi", "noise": "pink@loud"}]},
            id="noise-missing-db",
        ),
        pytest.param(
            {"id": "s", "family": "booking", "turns": [{"say": "hi"}], "max_turns": 0},
            id="zero-max-turns",
        ),
        pytest.param(
            {
                "id": "s",
                "family": "booking",
                "max_turns": 1,
                "turns": [{"say": "a"}, {"say": "b"}],
            },
            id="more-turns-than-max-turns",
        ),
        pytest.param(
            {"id": "s", "family": "booking", "turns": [{"say": "hi"}], "seed": -1},
            id="negative-seed",
        ),
        pytest.param(
            {
                "id": "s",
                "family": "booking",
                "turns": [{"say": "hi"}],
                "expect": {"clinic_state": {"bookings": [{"hour_gte": 15, "hour_lte": 12}]}},
            },
            id="hour-range-inverted",
        ),
        pytest.param(
            {
                "id": "s",
                "family": "booking",
                "turns": [{"say": "hi", "interrupt_after_agent_audio_ms": -1}],
            },
            id="negative-interrupt-delay",
        ),
    ],
)
def test_invalid_scenarios_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Scenario.model_validate(bad)


def test_turn_noise_accepts_all_known_families() -> None:
    for noise in ("pink@-30dB", "brown@-45dB", "babble@-25dB", "pink@-0.5dB"):
        turn = ScenarioTurn.model_validate({"say": "hi", "noise": noise})
        assert turn.noise == noise


def test_scenario_yaml_must_be_a_mapping() -> None:
    for text in ("- a\n- b\n", "just a string\n", ""):
        with pytest.raises(ValueError, match="mapping"):
            load_scenario_yaml(text)


def test_cancellation_expect_defaults_to_cancelled() -> None:
    scenario = Scenario.model_validate(
        {
            "id": "cancel_basic",
            "family": "cancel",
            "turns": [{"say": "Cancel my appointment."}],
            "expect": {"clinic_state": {"cancellations": [{"service": "initial_assessment"}]}},
        }
    )
    state = scenario.expect.clinic_state
    assert state is not None
    assert state.cancellations[0].cancelled is True
