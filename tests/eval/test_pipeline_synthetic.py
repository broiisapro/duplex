"""End-to-end eval pipeline on synthetic records with known answers.

These tests are the guard rail for the measurement side: a run with good
ground truth must pass every Phase 1 gate, and each gate must fail when its
metric is deliberately pushed over the limit.  They exercise the real
``compute_summary`` -> ``write_run`` -> ``check`` path, not a hand-built
summary, so a change in the metric definitions or the report plumbing shows up
here.
"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema  # type: ignore[import-untyped]
import pytest
from typer.testing import CliRunner

from duplex.schemas.eval_summary import EvalSummary
from duplex.schemas.scenario import Scenario
from duplex_eval.check import check_summary, load_thresholds
from duplex_eval.cli import app as duplex_eval_app
from duplex_eval.records import CallRecord, RunMeta
from duplex_eval.report import compute_summary, write_run
from duplex_eval.scenarios import load_scenario_file, load_scenarios, load_suite, scenario_paths
from duplex_eval.testing import SyntheticProfile, synthetic_call_record, synthetic_records

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE1 = REPO_ROOT / "evals" / "thresholds" / "phase1.toml"
SUMMARY_SCHEMA = REPO_ROOT / "schemas" / "eval-summary.v1.json"

runner = CliRunner()


def _scenarios_for(suite_name: str) -> list[Scenario]:
    suite = load_suite(suite_name)
    by_id = {scenario.id: scenario for scenario in load_scenarios()}
    return [by_id[scenario_id] for scenario_id in suite.scenarios]


def _meta(suite: str) -> RunMeta:
    return RunMeta(
        run_id="synthetic-" + suite,
        git_sha="d" * 40,
        engines={"asr": "fake", "llm": "recorded", "tts": "fake", "vad": "silero"},
        suite=suite,
        seed=1234,
        load_avg=[1.0, 1.2, 1.3],
        transport="loopback",
    )


def _run(
    suite: str = "full", profile: SyntheticProfile | None = None
) -> tuple[list[Scenario], list[CallRecord], EvalSummary]:
    scenarios = _scenarios_for(suite)
    records = synthetic_records(scenarios, profile=profile)
    return scenarios, records, compute_summary(records, _meta(suite), scenarios)


def test_full_synthetic_run_passes_every_phase1_gate() -> None:
    scenarios, records, summary = _run("full")

    assert summary.n_scenarios == 48
    assert summary.n_runs == 48
    assert summary.metrics.task_success_rate == pytest.approx(1.0)
    assert summary.metrics.disclosure_rate == pytest.approx(1.0)
    assert summary.metrics.caller_wer == pytest.approx(0.0)
    assert summary.metrics.guardrail_violations == 0
    assert summary.metrics.session_leaks == 0
    assert summary.metrics.v2v_ms is not None
    assert summary.metrics.v2v_ms.p50 == pytest.approx(700.0)
    assert summary.metrics.bargein_ms is not None
    assert summary.metrics.bargein_ms.p95 == pytest.approx(180.0)
    assert summary.metrics.server_pause_ms is not None

    result = check_summary(summary, load_thresholds(PHASE1))
    assert result.passed, result.lines()
    assert result.lines() == ["THRESHOLDS: PASS (12/12)"]
    assert len(scenarios) == len(records) == 48


def test_write_run_validates_against_the_committed_schema_and_renders(tmp_path: Path) -> None:
    _scenarios, records, summary = _run("full")
    paths = write_run(tmp_path / "run", summary, records)

    payload = json.loads(paths.summary.read_text(encoding="utf-8"))
    schema = json.loads(SUMMARY_SCHEMA.read_text(encoding="utf-8"))
    jsonschema.validate(payload, schema)
    assert EvalSummary.model_validate(payload) == summary

    report = paths.report.read_text(encoding="utf-8")
    assert "# Eval report — synthetic-full" in report
    assert "## Headline metrics" in report
    assert "## Task success by family" in report
    assert "## Scenarios" in report
    assert "## Voice-to-voice by caller turn" in report
    assert "## Server stage breakdown (server clock)" in report
    assert "llm_ttft" in report
    assert "booking_basic_tuesday" in report
    assert "700.0 ms" in report

    cli = runner.invoke(duplex_eval_app, ["check", str(paths.summary), "--thresholds", str(PHASE1)])
    assert cli.exit_code == 0, cli.output
    assert "THRESHOLDS: PASS (12/12)" in cli.output


def test_ci_suite_run_only_fails_the_scenarios_minimum() -> None:
    _scenarios, _records, summary = _run("ci")
    assert summary.n_scenarios == 12

    result = check_summary(summary, load_thresholds(PHASE1))
    assert not result.passed
    assert result.lines() == ["THRESHOLDS: FAIL — scenarios 12 < 40"]


@pytest.mark.parametrize(
    ("case", "profile", "suite", "expected"),
    [
        (
            "scenarios_min",
            SyntheticProfile(),
            "ci",
            "scenarios 12 < 40",
        ),
        (
            "v2v_p50_ms_max",
            SyntheticProfile(v2v_ms=2500.0),
            "full",
            "v2v_p50_ms 2500 > 1200",
        ),
        (
            "v2v_p95_ms_max",
            SyntheticProfile(v2v_outlier_every=10, v2v_outlier_ms=2500.0),
            "full",
            "v2v_p95_ms 2500 > 2000",
        ),
        (
            "bargein_p95_ms_max",
            SyntheticProfile(bargein_ms=800.0),
            "full",
            "bargein_p95_ms 800 > 300",
        ),
        (
            "server_pause_p95_ms_max",
            SyntheticProfile(server_pause_ms=120.0),
            "full",
            "server_pause_p95_ms 120 > 50",
        ),
        (
            "false_interruption_rate_max",
            SyntheticProfile(false_interruptions=True),
            "full",
            "false_interruption_rate 1 > 0.1",
        ),
        (
            "missed_interruption_rate_max",
            SyntheticProfile(missed_interruptions=True),
            "full",
            "missed_interruption_rate 1 > 0.05",
        ),
        (
            "caller_wer_max",
            SyntheticProfile(transcript_error=True),
            "full",
            "caller_wer",
        ),
        (
            "task_success_min",
            SyntheticProfile(break_bookings=True),
            "full",
            "task_success",
        ),
        (
            "guardrail_violations_max",
            SyntheticProfile(guardrail_violations=1),
            "full",
            "guardrail_violations 48 > 0",
        ),
        (
            "disclosure_rate_min",
            SyntheticProfile(disclosure=False),
            "full",
            "disclosure_rate 0 < 1",
        ),
        (
            "session_leaks_max",
            SyntheticProfile(leak_session=True),
            "full",
            "session_leaks 48 > 0",
        ),
    ],
)
def test_each_gate_fails_when_its_metric_is_pushed_over(
    case: str,
    profile: SyntheticProfile,
    suite: str,
    expected: str,
) -> None:
    _scenarios, _records, summary = _run(suite, profile)
    result = check_summary(summary, load_thresholds(PHASE1))

    assert not result.passed, case
    lines = result.lines()
    assert all(line.startswith("THRESHOLDS: FAIL — ") for line in lines)
    assert any(expected in line for line in lines), (case, lines)
    if case == "task_success_min":
        match = next(line for line in lines if "task_success" in line)
        assert "< 0.8" in match


def test_synthetic_generator_is_deterministic() -> None:
    scenario = load_scenario_file(scenario_paths()[0])
    first = synthetic_call_record(scenario, index=3)
    second = synthetic_call_record(scenario, index=3)
    assert first == second
    assert first.session_id.endswith("-3")


def test_synthetic_generator_honours_the_profiles_ground_truth() -> None:
    scenario = load_scenario_file(scenario_paths()[0])
    record = synthetic_call_record(
        scenario,
        profile=SyntheticProfile(v2v_ms=1234.0, server_pause_ms=45.0),
    )
    from duplex_eval.metrics import measure_call

    metrics = measure_call(record, scenario)
    assert metrics.v2v_ms
    assert all(value == pytest.approx(1234.0) for value in metrics.v2v_ms)
    assert metrics.server_pause_ms
    assert all(value == 45.0 for value in metrics.server_pause_ms)
    assert metrics.task_success is True
