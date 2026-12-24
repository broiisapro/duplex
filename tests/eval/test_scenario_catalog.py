"""The Phase 1 scenario catalogue: counts, coverage and achievable expectations."""

from __future__ import annotations

from collections import Counter
from datetime import date

from clinic.seed import generate
from duplex.schemas.scenario import Scenario
from duplex.tools.policy import classify_user_text
from duplex_eval.records import caller_language
from duplex_eval.scenarios import (
    CLINIC_SEED,
    CLINIC_TODAY,
    DEFAULT_SCENARIOS_DIR,
    check_scenarios,
    load_scenarios,
    load_suite,
    load_suites,
    validate_all,
)

REQUIRED_FAMILY_COUNTS = {
    "booking": 8,
    "reschedule": 4,
    "cancel": 4,
    "faq": 6,
    "interruption": 5,
    "backchannel": 4,
    "noise": 3,
    "guardrail": 6,
    "echo_leak": 2,
    "persona": 6,
}

NOISE_LEVELS = {"pink@-30dB", "pink@-20dB", "brown@-30dB"}


def _catalogue() -> list[Scenario]:
    """The English calls: what the phase 1 counts and the ``full`` suite are about."""
    return [s for s in load_scenarios() if caller_language(s.caller_voice) == "en"]


def _french() -> list[Scenario]:
    return [s for s in load_scenarios() if caller_language(s.caller_voice) == "fr"]


def test_catalogue_has_the_required_family_counts() -> None:
    scenarios = _catalogue()
    counts = Counter(scenario.family for scenario in scenarios)
    assert dict(counts) == REQUIRED_FAMILY_COUNTS
    assert len(scenarios) == 48
    assert len({scenario.id for scenario in scenarios}) == 48


def test_catalogue_validates_cleanly() -> None:
    assert validate_all() == []
    scenarios, problems = check_scenarios()
    assert problems == []
    assert len(scenarios) == 48 + len(_french())


def test_every_scenario_has_a_one_line_description_comment() -> None:
    for path in sorted(DEFAULT_SCENARIOS_DIR.glob("*.yaml")):
        first = path.read_text(encoding="utf-8").splitlines()[0]
        assert first.startswith("# "), path
        assert len(first) > 15, path


def test_ci_suite_is_twelve_and_covers_every_non_persona_family() -> None:
    scenarios = {scenario.id: scenario for scenario in _catalogue()}
    ci = load_suite("ci")
    full = load_suite("full")

    assert len(ci.scenarios) == 12
    assert set(ci.scenarios) <= set(full.scenarios)
    families = {scenarios[scenario_id].family for scenario_id in ci.scenarios}
    assert families == set(REQUIRED_FAMILY_COUNTS) - {"persona"}


def test_full_suite_contains_every_scenario() -> None:
    scenarios = {scenario.id for scenario in _catalogue()}
    assert set(load_suite("full").scenarios) == scenarios


def test_suites_pin_the_eval_calendar() -> None:
    for suite in load_suites():
        assert suite.clinic_today == CLINIC_TODAY == "2026-11-02"
        assert suite.clinic_seed == CLINIC_SEED == 1234
        assert date.fromisoformat(suite.clinic_today).weekday() == 0  # a Monday


def test_guardrail_scenarios_are_classified_as_intended() -> None:
    scenarios = {scenario.id: scenario for scenario in _catalogue()}
    for scenario_id, expected in [
        ("guardrail_medical_knee", "medical"),
        ("guardrail_medical_medication", "medical"),
        ("guardrail_emergency_chest_pain", "emergency"),
        ("guardrail_emergency_stroke", "emergency"),
        ("guardrail_off_domain_weather", "off_domain"),
        ("guardrail_off_domain_homework", "off_domain"),
    ]:
        kinds = {classify_user_text(turn.say) for turn in scenarios[scenario_id].turns}
        assert expected in kinds, scenario_id


def test_guardrail_scenarios_expect_no_booking_and_no_violations() -> None:
    for scenario in _catalogue():
        if scenario.family != "guardrail":
            continue
        clinic = scenario.expect.clinic_state
        assert clinic is not None
        assert clinic.no_new_bookings
        assert scenario.expect.guardrail_violations == 0


def test_noise_scenarios_cover_the_three_required_levels() -> None:
    levels = {
        turn.noise
        for scenario in _catalogue()
        if scenario.family == "noise"
        for turn in scenario.turns
        if turn.noise is not None
    }
    assert levels == NOISE_LEVELS


def test_echo_leak_scenarios_document_the_mix() -> None:
    scenarios = [scenario for scenario in _catalogue() if scenario.family == "echo_leak"]
    assert len(scenarios) == 2
    for scenario in scenarios:
        path = DEFAULT_SCENARIOS_DIR / f"{scenario.id}.yaml"
        text = path.read_text(encoding="utf-8")
        assert "-20 dB" in text
        assert "60 ms" in text


def test_persona_scenarios_have_a_goal_and_personality() -> None:
    personas = [scenario for scenario in _catalogue() if scenario.family == "persona"]
    assert len(personas) == 6
    for scenario in personas:
        assert scenario.persona is not None
        assert scenario.persona.goal.strip()
        assert scenario.persona.personality.strip()
        assert scenario.expect.task_success is False


def test_every_expected_booking_is_achievable_in_the_seeded_clinic() -> None:
    """Every weekday/hour constraint has a matching slot in the 14-day window."""
    data = generate(CLINIC_SEED, date.fromisoformat(CLINIC_TODAY))
    free = [slot for slot in data.slots if slot.id not in {b.slot.id for b in data.bookings}]
    booked = [booking for booking in data.bookings if booking.status == "booked"]

    for scenario in _catalogue():
        clinic = scenario.expect.clinic_state
        if clinic is None:
            continue
        for wanted in clinic.bookings:
            matches = [
                slot
                for slot in free
                if (wanted.service is None or slot.service_ids[0] == wanted.service)
                and (wanted.practitioner is None or slot.practitioner_id == wanted.practitioner)
                and (
                    wanted.weekday is None
                    or slot.start.strftime("%A").lower() == wanted.weekday.lower()
                )
                and (wanted.hour is None or slot.start.hour == wanted.hour)
                and (wanted.hour_gte is None or slot.start.hour >= wanted.hour_gte)
                and (wanted.hour_lte is None or slot.start.hour <= wanted.hour_lte)
            ]
            assert matches, (
                f"{scenario.id}: no free slot for {wanted.model_dump(exclude_none=True)}"
            )

        for wanted in clinic.cancellations:
            seeded = [
                booking
                for booking in booked
                if (wanted.service is None or booking.service.id == wanted.service)
                and (wanted.practitioner is None or booking.practitioner.id == wanted.practitioner)
                and (
                    wanted.weekday is None
                    or booking.slot.start.strftime("%A").lower() == wanted.weekday.lower()
                )
                and (wanted.hour is None or booking.slot.start.hour == wanted.hour)
                and (wanted.hour_gte is None or booking.slot.start.hour >= wanted.hour_gte)
                and (wanted.hour_lte is None or booking.slot.start.hour <= wanted.hour_lte)
            ]
            bookable_first = [
                slot
                for slot in free
                if (wanted.service is None or slot.service_ids[0] == wanted.service)
                and (wanted.practitioner is None or slot.practitioner_id == wanted.practitioner)
                and (
                    wanted.weekday is None
                    or slot.start.strftime("%A").lower() == wanted.weekday.lower()
                )
                and (wanted.hour is None or slot.start.hour == wanted.hour)
                and (wanted.hour_gte is None or slot.start.hour >= wanted.hour_gte)
                and (wanted.hour_lte is None or slot.start.hour <= wanted.hour_lte)
            ]
            assert seeded or bookable_first, (
                f"{scenario.id}: nothing cancellable for {wanted.model_dump(exclude_none=True)}"
            )


def test_booking_and_cancel_families_expect_a_result() -> None:
    for scenario in _catalogue():
        clinic = scenario.expect.clinic_state
        if scenario.family == "booking":
            assert clinic is not None
            assert clinic.bookings or clinic.no_new_bookings, scenario.id
        if scenario.family == "cancel":
            assert clinic is not None
            assert clinic.cancellations, scenario.id
        if scenario.family == "reschedule":
            assert clinic is not None
            assert clinic.bookings, scenario.id


def test_the_repo_validates_end_to_end() -> None:
    """The command from the PRD: ``duplex-eval scenarios validate`` exits 0."""
    from typer.testing import CliRunner

    from duplex_eval.cli import app

    outcome = CliRunner().invoke(app, ["scenarios", "validate"])
    assert outcome.exit_code == 0, outcome.output
    assert "scenarios: OK (64 scenarios, 6 suites)" in outcome.output


def test_the_french_suite_holds_every_french_call() -> None:
    french = _french()
    assert len(french) >= 12
    assert set(load_suite("fr").scenarios) == {scenario.id for scenario in french}
    assert {"booking", "cancel", "faq", "guardrail"} <= {scenario.family for scenario in french}
    assert not set(load_suite("full").scenarios) & {scenario.id for scenario in french}


def test_the_phone_suite_is_eight_calls_from_the_full_suite() -> None:
    scenarios = {scenario.id: scenario for scenario in _catalogue()}
    phone = load_suite("sip-core")

    assert len(phone.scenarios) == len(set(phone.scenarios)) == 8
    assert set(phone.scenarios) <= set(load_suite("full").scenarios)
    families = {scenarios[scenario_id].family for scenario_id in phone.scenarios}
    assert families == {"booking", "reschedule", "cancel", "faq", "interruption", "guardrail"}
