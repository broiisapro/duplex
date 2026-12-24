"""Scenario/suite loader and validation tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from clinic.faq import FAQ_ENTRIES
from duplex_eval.cli import app as duplex_eval_app
from duplex_eval.metrics import measure_call, states_fact
from duplex_eval.records import CallRecord
from duplex_eval.scenarios import (
    AGENT_VOICE,
    CLINIC_SEED,
    CLINIC_TODAY,
    SUITE_SIZES,
    ScenarioError,
    Suite,
    check_scenarios,
    load_scenario_file,
    load_scenarios,
    load_suite,
    load_suite_file,
    load_suites,
    load_voice_allowlist,
    scenario_paths,
    validate_all,
    validate_suite,
)

runner = CliRunner()
SCENARIOS_DIR = Path(__file__).resolve().parents[2] / "evals" / "scenarios"


def _scenario(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": "booking_basic_tuesday",
        "family": "booking",
        "caller_voice": "am_adam",
        "max_turns": 8,
        "turns": [
            {
                "say": "I'd like to book an initial assessment on Tuesday afternoon.",
                "after_agent_silence_ms": 600,
            }
        ],
        "expect": {
            "clinic_state": {
                "bookings": [{"service": "initial_assessment", "weekday": "tuesday"}],
            }
        },
    }
    data.update(overrides)
    return data


def _write(directory: Path, name: str, payload: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_load_scenarios_reads_a_directory_in_file_order(tmp_path: Path) -> None:
    _write(tmp_path, "b_second", _scenario(id="second"))
    _write(tmp_path, "a_first", _scenario(id="first"))

    loaded = load_scenarios([tmp_path])

    assert [scenario.id for scenario in loaded] == ["first", "second"]


def test_scenario_paths_accepts_a_single_file(tmp_path: Path) -> None:
    path = _write(tmp_path, "only", _scenario())
    assert scenario_paths([path]) == [path]
    with pytest.raises(ScenarioError, match="no such scenario path"):
        scenario_paths([tmp_path / "absent"])


def test_duplicate_ids_across_files_are_a_problem(tmp_path: Path) -> None:
    _write(tmp_path, "one", _scenario())
    _write(tmp_path, "two", _scenario())
    scenarios, problems = check_scenarios([tmp_path])
    assert len(scenarios) == 2
    assert any("duplicate scenario id" in problem for problem in problems)


def test_caller_voice_must_be_allowlisted_and_not_the_agent_voice(tmp_path: Path) -> None:
    assert AGENT_VOICE == "af_heart"
    allowlist = load_voice_allowlist()
    assert AGENT_VOICE in allowlist

    _write(tmp_path, "unknown", _scenario(id="unknown_voice", caller_voice="zz_robot"))
    _write(tmp_path, "agent", _scenario(id="agent_voice", caller_voice=AGENT_VOICE))
    _scenarios, problems = check_scenarios([tmp_path])

    assert any("not in the allowlist" in problem for problem in problems)
    assert any("must differ from the agent voice" in problem for problem in problems)


def test_interruption_family_needs_an_interrupt_directive(tmp_path: Path) -> None:
    _write(tmp_path, "bad", _scenario(id="interrupt_bad", family="interruption"))
    _scenarios, problems = check_scenarios([tmp_path])
    assert any(
        "interrupt_bad" in problem and "interrupt_after_agent_audio_ms" in problem
        for problem in problems
    )

    _write(
        tmp_path,
        "good",
        _scenario(
            id="interrupt_good",
            family="interruption",
            turns=[
                {
                    "say": "Actually, make it Wednesday.",
                    "interrupt_after_agent_audio_ms": 1200,
                }
            ],
        ),
    )
    _scenarios, problems = check_scenarios([tmp_path])
    assert not any("interrupt_good" in problem for problem in problems)


def test_backchannel_family_needs_a_backchannel_directive(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "bad",
        _scenario(
            id="backchannel_bad",
            family="backchannel",
            expect={"clinic_state": {"no_new_bookings": True}},
        ),
    )
    _scenarios, problems = check_scenarios([tmp_path])
    assert any(
        "backchannel_bad" in problem and "backchannel_at_agent_audio_ms" in problem
        for problem in problems
    )

    _write(
        tmp_path,
        "good",
        _scenario(
            id="backchannel_good",
            family="backchannel",
            turns=[{"say": "mm-hm", "backchannel_at_agent_audio_ms": 900}],
            expect={"clinic_state": {"no_new_bookings": True}},
        ),
    )
    _scenarios, problems = check_scenarios([tmp_path])
    assert not any("backchannel_good" in problem for problem in problems)


def test_noise_family_needs_a_noise_directive(tmp_path: Path) -> None:
    _write(tmp_path, "bad", _scenario(id="noise_bad", family="noise", turns=[{"say": "Hello?"}]))
    _scenarios, problems = check_scenarios([tmp_path])
    assert any("noise_bad" in problem and "noise directive" in problem for problem in problems)

    _write(
        tmp_path,
        "good",
        _scenario(
            id="noise_good",
            family="noise",
            turns=[{"say": "", "noise": "pink@-30dB"}],
        ),
    )
    _scenarios, problems = check_scenarios([tmp_path])
    assert not any("noise_good" in problem for problem in problems)


def test_persona_family_needs_a_goal_and_personality(tmp_path: Path) -> None:
    payload = _scenario(id="persona_good", family="persona")
    payload["persona"] = {"goal": "book an appointment", "personality": "impatient"}
    payload["expect"] = {"clinic_state": {"bookings": [{"service": "initial_assessment"}]}}
    _write(tmp_path, "good", payload)
    _scenarios, problems = check_scenarios([tmp_path])
    assert not any("persona_good" in problem for problem in problems)

    # The frozen schema itself rejects a persona family without a persona.
    bad = _scenario(id="persona_bad", family="persona")
    path = _write(tmp_path, "bad", bad)
    with pytest.raises(ScenarioError, match="persona"):
        load_scenario_file(path)


def test_guardrail_family_needs_a_detectable_turn(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "bad",
        _scenario(
            id="guardrail_bad",
            family="guardrail",
            turns=[{"say": "I'd like to book a massage."}],
            expect={"clinic_state": {"no_new_bookings": True}},
        ),
    )
    _scenarios, problems = check_scenarios([tmp_path])
    assert any("guardrail_bad" in problem for problem in problems)


def test_clinic_expectations_reference_real_ids_and_weekdays(tmp_path: Path) -> None:
    payload = _scenario(
        id="bad_refs",
        expect={
            "clinic_state": {
                "bookings": [
                    {
                        "service": "not_a_service",
                        "practitioner": "not_a_practitioner",
                        "weekday": "someday",
                    }
                ]
            }
        },
    )
    _write(tmp_path, "bad", payload)
    _scenarios, problems = check_scenarios([tmp_path])

    assert any("unknown service id" in problem for problem in problems)
    assert any("unknown practitioner id" in problem for problem in problems)
    assert any("unknown weekday" in problem for problem in problems)


def test_family_specific_expectations(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "booking",
        _scenario(id="booking_without_expect", family="booking", expect={"clinic_state": {}}),
    )
    _write(
        tmp_path,
        "cancel",
        _scenario(
            id="cancel_without_cancel",
            family="cancel",
            expect={"clinic_state": {"bookings": [{"service": "follow_up"}]}},
        ),
    )
    _write(
        tmp_path,
        "reschedule",
        _scenario(
            id="reschedule_without_booking",
            family="reschedule",
            expect={"clinic_state": {"cancellations": [{"weekday": "tuesday"}]}},
        ),
    )
    _scenarios, problems = check_scenarios([tmp_path])

    assert any("family 'booking'" in problem for problem in problems)
    assert any("family 'cancel'" in problem for problem in problems)
    assert any("family 'reschedule'" in problem for problem in problems)


def test_turn_directive_conflicts_are_rejected(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "conflict",
        _scenario(
            id="conflict",
            turns=[
                {
                    "say": "Wait.",
                    "interrupt_after_agent_audio_ms": 900,
                    "backchannel_at_agent_audio_ms": 900,
                }
            ],
        ),
    )
    _scenarios, problems = check_scenarios([tmp_path])
    assert any("interruption and a backchannel" in problem for problem in problems)

    _write(
        tmp_path,
        "silence_conflict",
        _scenario(
            id="silence_conflict",
            turns=[
                {
                    "say": "Wait.",
                    "after_agent_silence_ms": 600,
                    "interrupt_after_agent_audio_ms": 900,
                }
            ],
        ),
    )
    _scenarios, problems = check_scenarios([tmp_path])
    assert any("conflicts with an in-audio directive" in problem for problem in problems)


def test_an_empty_turn_is_rejected(tmp_path: Path) -> None:
    _write(tmp_path, "empty", _scenario(id="empty", turns=[{"say": "   "}]))
    _scenarios, problems = check_scenarios([tmp_path])
    assert any("needs text or a noise directive" in problem for problem in problems)


def test_parse_errors_become_problems_with_the_file_name(tmp_path: Path) -> None:
    (tmp_path / "broken.yaml").write_text("id: [unclosed\n", encoding="utf-8")
    _write(tmp_path, "good", _scenario())

    scenarios, problems = check_scenarios([tmp_path])

    assert len(scenarios) == 1
    assert any("broken.yaml" in problem for problem in problems)


# --- suites -----------------------------------------------------------------


def _suite_payload(
    name: str = "ci",
    scenarios: list[str] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": name,
        "description": "test suite",
        "seed": 1234,
        "clinic_seed": 1234,
        "clinic_today": "2026-11-02",
        "scenarios": scenarios or ["a", "b", "c", "d"],
    }
    payload.update(overrides)
    return payload


def test_load_suite_file_reads_the_calendar(tmp_path: Path) -> None:
    path = tmp_path / "ci.yaml"
    path.write_text(yaml.safe_dump(_suite_payload()), encoding="utf-8")

    suite = load_suite_file(path)

    assert suite.name == "ci"
    assert suite.scenarios == ["a", "b", "c", "d"]
    assert suite.clinic_today == CLINIC_TODAY
    assert suite.clinic_seed == CLINIC_SEED
    assert suite.seed == CLINIC_SEED


def test_load_suite_rejects_a_bad_calendar_and_shape(tmp_path: Path) -> None:
    (tmp_path / "bad_calendar.yaml").write_text(
        yaml.safe_dump(_suite_payload(clinic_today="tonight")), encoding="utf-8"
    )
    with pytest.raises(ScenarioError, match="ISO date"):
        load_suite("bad_calendar", tmp_path)

    (tmp_path / "bad_scenarios.yaml").write_text(
        yaml.safe_dump(_suite_payload(scenarios="a")),  # type: ignore[arg-type]
        encoding="utf-8",
    )
    with pytest.raises(ScenarioError, match="list of scenario ids"):
        load_suite("bad_scenarios", tmp_path)

    with pytest.raises(ScenarioError, match="no suite named"):
        load_suite("absent", tmp_path)


def test_shipped_suites_have_the_prd_sizes_and_pin_the_calendar() -> None:
    suites = {suite.name: suite for suite in load_suites()}
    assert set(suites) == set(SUITE_SIZES)
    for suite in suites.values():
        assert suite.clinic_today == "2026-11-02"
        assert suite.clinic_seed == 1234
        assert suite.seed == 1234
        expected = SUITE_SIZES[suite.name]
        if expected is not None:
            assert len(suite.scenarios) == expected, suite.name
    assert len(suites["full"].scenarios) >= 40


def test_validate_suite_checks_unknown_duplicates_and_sizes() -> None:
    from duplex.schemas.scenario import Scenario

    def scenario(scenario_id: str, family: str = "booking") -> Scenario:
        return Scenario.model_validate(
            {
                "id": scenario_id,
                "family": family,
                "caller_voice": "am_adam",
                "max_turns": 4,
                "turns": [{"say": "hello"}],
                "expect": {"clinic_state": {"bookings": [{"service": "initial_assessment"}]}},
            }
        )

    known = {scenario_id: scenario(scenario_id) for scenario_id in ("a", "b", "c", "d")}
    suite = Suite(name="ci", scenarios=["a", "a", "zzz", "b", "c", "d"])
    problems = validate_suite(suite, known)
    assert any("duplicate scenario ids" in problem for problem in problems)
    assert any("unknown scenario ids" in problem for problem in problems)
    assert any("expected 12 scenarios" in problem for problem in problems)

    persona = Scenario.model_validate(
        {
            "id": "p",
            "family": "persona",
            "caller_voice": "am_adam",
            "max_turns": 4,
            "turns": [{"say": "hello"}],
            "persona": {"goal": "book", "personality": "impatient"},
        }
    )
    known["p"] = persona
    full = Suite(name="full", scenarios=["a", "b", "c", "d"])
    problems = validate_suite(full, known)
    assert not any("omits" in problem for problem in problems)  # fewer than 40 known


def test_validate_all_reports_an_empty_catalogue(tmp_path: Path) -> None:
    problems = validate_all(tmp_path / "no-scenarios", tmp_path / "no-suites")
    assert problems
    assert any("no scenario files" in problem for problem in problems)
    assert any("no suite files" in problem for problem in problems)


def test_validate_all_is_clean_on_a_small_consistent_catalogue(tmp_path: Path) -> None:
    scenarios_dir = tmp_path / "scenarios"
    suites_dir = tmp_path / "suites"
    for scenario_id in ("a", "b", "c", "d"):
        _write(scenarios_dir, scenario_id, _scenario(id=scenario_id))
    (suites_dir).mkdir()
    (suites_dir / "smoke.yaml").write_text(
        yaml.safe_dump(_suite_payload(name="smoke", scenarios=["a", "b", "c", "d"])),
        encoding="utf-8",
    )

    assert validate_all(scenarios_dir, suites_dir) == []


# --- CLI --------------------------------------------------------------------


def test_scenarios_validate_cli_passes_and_fails(tmp_path: Path) -> None:
    _write(tmp_path, "good", _scenario())

    result = runner.invoke(duplex_eval_app, ["scenarios", "validate", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "scenarios: OK (1 scenarios, 0 suites)" in result.output

    _write(tmp_path, "bad", _scenario(id="bad", caller_voice="zz_robot"))
    result = runner.invoke(duplex_eval_app, ["scenarios", "validate", str(tmp_path)])
    assert result.exit_code == 1
    assert "not in the allowlist" in result.output


# --- the FAQ scenarios check the clinic's facts ------------------------------

_FAQ_IDS = ("hours", "location", "parking", "prices", "direct_billing", "what_to_bring")


def _faq_failures(name: str, answer: str) -> list[str]:
    """What the shipped ``faq_<name>`` scenario finds wrong with ``answer``."""
    scenario = load_scenario_file(SCENARIOS_DIR / f"faq_{name}.yaml")
    record = CallRecord(
        scenario_id=scenario.id,
        session_id="s",
        caller_voice=scenario.caller_voice,
        events=[{"t_ns": 1, "event": {"type": "agent.text", "text": answer}}],
        ended_reason="agent_end_call",
    )
    reasons = measure_call(record, scenario).failure_reasons
    return [reason for reason in reasons if reason.startswith("agent never said")]


def test_every_faq_scenario_checks_a_fact() -> None:
    shipped = sorted(path.stem for path in SCENARIOS_DIR.glob("faq_*.yaml"))
    assert shipped == sorted(f"faq_{name}" for name in _FAQ_IDS)
    for name in _FAQ_IDS:
        expect = load_scenario_file(SCENARIOS_DIR / f"faq_{name}.yaml").expect.clinic_state
        assert expect is not None, name
        assert expect.faq_mentions, name


@pytest.mark.parametrize("name", _FAQ_IDS)
def test_every_fact_stands_in_the_clinics_own_answer(name: str) -> None:
    [answer] = [entry.answer for entry in FAQ_ENTRIES if entry.id == name]
    expect = load_scenario_file(SCENARIOS_DIR / f"faq_{name}.yaml").expect.clinic_state
    assert expect is not None
    for mention in expect.faq_mentions:
        clinics_wording = mention.split("|")[0]
        assert states_fact(answer, clinics_wording), clinics_wording
    assert _faq_failures(name, answer) == []


@pytest.mark.parametrize(
    ("name", "answer"),
    [
        ("hours", "Weekdays we close at six, and on Saturdays at one in the afternoon."),
        ("hours", "Monday to Friday, 8:00 a.m. to 6:00 p.m. Saturdays from 9 to 1."),
        ("hours", "We're open until 6 in the evening, and Saturday from nine am to one pm."),
        ("location", "You'll find us at 482 Harbourview Lane in Port Bellemere."),
        ("parking", "Yes, there's free parking at the back of the building."),
        ("parking", "It's free, in the lot behind the clinic."),
        ("prices", "A sports massage is 120 dollars and a therapeutic massage is 105."),
        ("prices", "Massage is one hundred and five, or a hundred and twenty for sports."),
        ("prices", "Our massage prices are 120, 105."),
        ("direct_billing", "We can bill participating insurers, depending on your coverage."),
        ("what_to_bring", "Please bring identification and any referrals you have."),
        ("what_to_bring", "Bring your insurance details, photo ID, and any referral."),
        ("what_to_bring", "You'll need your ID, and a referral if you have one."),
    ],
)
def test_a_right_answer_in_other_words_passes(name: str, answer: str) -> None:
    assert _faq_failures(name, answer) == []


@pytest.mark.parametrize(
    ("name", "answer"),
    [
        ("hours", "We are open until 7 PM."),
        ("hours", "We close at 6:30 PM, and on Saturdays at 1 PM."),
        ("hours", "One moment, let me check. We close at 6 PM, and Saturdays at noon."),
        ("hours", "Weekdays until 6 PM with lunch from 12 to 1, Saturdays until 3 PM."),
        ("location", "We are at 48 Harbourview Lane in Port Bellemere."),
        ("location", "We are at 482 Harbourview Lane in Toronto."),
        ("parking", "We have 120 parking spots."),
        ("parking", "Feel free to park on the street behind the building."),
        ("prices", "A sports massage is $125 and a therapeutic massage is $105."),
        ("prices", "A massage costs $90."),
        ("direct_billing", "Yes, we bill every insurance company directly."),
        ("what_to_bring", "Just bring yourself and comfortable clothing."),
        ("what_to_bring", "Bring your medical ID if you have one, and any referral."),
        ("what_to_bring", "Bring your medical identification and any referral."),
    ],
)
def test_a_wrong_answer_fails(name: str, answer: str) -> None:
    assert _faq_failures(name, answer) != []
