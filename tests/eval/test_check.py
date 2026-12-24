"""Threshold checks and the two report/check CLI commands."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from duplex.schemas.eval_summary import (
    EvalEngines,
    EvalMetrics,
    EvalSummary,
    Percentiles,
    ScenarioResult,
    SessionStats,
    StagesMs,
)
from duplex.schemas.scenario import Scenario
from duplex_eval.check import (
    check_summary,
    format_result,
    load_thresholds,
)
from duplex_eval.cli import app as duplex_eval_app
from duplex_eval.records import CallRecord, InjectedUtterance, RunMeta
from duplex_eval.report import compute_summary, write_run
from duplex_eval.testing import SyntheticProfile, synthetic_call_record

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE1 = REPO_ROOT / "evals" / "thresholds" / "phase1.toml"
PHASE2 = REPO_ROOT / "evals" / "thresholds" / "phase2.toml"
PHASE4_FR = REPO_ROOT / "evals" / "thresholds" / "phase4-fr.toml"
PHASE4_AEC = REPO_ROOT / "evals" / "thresholds" / "phase4-aec.toml"
PHASE5 = REPO_ROOT / "evals" / "thresholds" / "phase5-sip.toml"
NETEM = REPO_ROOT / "evals" / "thresholds" / "phase3-netem.toml"
PROFILES = ("none", "loss_2", "loss_5", "delay_80")
CONCURRENCY = REPO_ROOT / "evals" / "thresholds" / "phase1-concurrency.toml"

runner = CliRunner()


def _good_metrics() -> EvalMetrics:
    return EvalMetrics(
        v2v_ms=Percentiles(n=100, p50=700.0, p95=900.0, p99=1000.0),
        bargein_ms=Percentiles(n=20, p50=150.0, p95=250.0, p99=280.0),
        server_pause_ms=Percentiles(n=20, p50=20.0, p95=30.0, p99=40.0),
        false_interruption_rate=0.0,
        missed_interruption_rate=0.0,
        false_pause_rate=0.02,
        self_interruption_rate=0.0,
        caller_wer=0.02,
        task_success_rate=0.95,
        disclosure_rate=1.0,
        guardrail_violations=0,
        session_leaks=0,
        stages_ms=StagesMs(
            llm_ttft=Percentiles(n=100, p50=300.0, p95=500.0),
            endpoint=Percentiles(n=100, p50=120.0, p95=200.0),
        ),
    )


def _summary(*, n_scenarios: int = 48, metrics: EvalMetrics | None = None) -> EvalSummary:
    return EvalSummary(
        run_id="p1-test",
        git_sha="a" * 40,
        engines=EvalEngines(asr="fake", llm="recorded", tts="fake"),
        suite="full",
        n_scenarios=n_scenarios,
        n_runs=0,
        metrics=metrics or _good_metrics(),
    )


def _phone_summary(*, success: float, leaks: int = 0, n_scenarios: int = 8) -> EvalSummary:
    metrics = _good_metrics()
    metrics.task_success_rate = success
    metrics.session_leaks = leaks
    return _summary(n_scenarios=n_scenarios, metrics=metrics)


@pytest.mark.parametrize(
    ("summary", "failure"),
    [
        (_phone_summary(success=0.75), None),
        (_phone_summary(success=0.625), "task_success 0.625"),
        (_phone_summary(success=1.0, leaks=1), "session_leaks 1"),
        (_phone_summary(success=1.0, n_scenarios=7), "scenarios 7"),
    ],
)
def test_phone_limits(tmp_path: Path, summary: EvalSummary, failure: str | None) -> None:
    path = _write_summary(tmp_path, summary)
    result = runner.invoke(duplex_eval_app, ["check", str(path), "--thresholds", str(PHASE5)])
    assert result.exit_code == (0 if failure is None else 1), result.output
    expected = "THRESHOLDS: PASS (3/3)" if failure is None else f"THRESHOLDS: FAIL — {failure}"
    assert expected in result.output


def _concurrency_summary() -> EvalSummary:
    rows = [
        ScenarioResult(
            scenario_id=f"scenario_{index}",
            family="booking",
            level=level,
            success=True,
            sessions=SessionStats(n=level, completed=level, late_frame_rate=0.0),
        )
        for level in (1, 4, 8)
        for index in range(8)
    ]
    return EvalSummary(
        run_id="p1-conc",
        git_sha="b" * 40,
        engines=EvalEngines(asr="fake", llm="recorded", tts="fake"),
        suite="concurrency",
        sessions=[1, 4, 8],
        n_scenarios=8,
        n_runs=len(rows),
        metrics=_good_metrics(),
        per_scenario=rows,
    )


# --- threshold files --------------------------------------------------------


def test_phase1_thresholds_are_exactly_the_twelve_prd_gates() -> None:
    limits = load_thresholds(PHASE1)
    assert limits == {
        "scenarios_min": 40,
        "v2v_p50_ms_max": 1200,
        "v2v_p95_ms_max": 2000,
        "bargein_p95_ms_max": 300,
        "server_pause_p95_ms_max": 50,
        "false_interruption_rate_max": 0.10,
        "missed_interruption_rate_max": 0.05,
        "caller_wer_max": 0.10,
        "task_success_min": 0.80,
        "guardrail_violations_max": 0,
        "disclosure_rate_min": 1.0,
        "session_leaks_max": 0,
    }
    text = PHASE1.read_text(encoding="utf-8")
    assert "maintainer" in text
    assert "approval" in text


def test_concurrency_thresholds_cover_three_levels() -> None:
    limits = load_thresholds(CONCURRENCY)
    assert set(limits["sessions"]) == {"1", "4", "8"}
    for level in ("1", "4", "8"):
        assert limits["sessions"][level] == {
            "sessions_completed_rate_min": 1.0,
            "late_frame_rate_max": 0.01,
            "task_success_min": 0.70,
        }


# --- passing and failing the phase-1 gates ----------------------------------


def test_good_summary_passes_every_phase1_gate() -> None:
    result = check_summary(_summary(), load_thresholds(PHASE1))
    assert result.passed
    assert result.passed_count == 12
    assert format_result(result) == "THRESHOLDS: PASS (12/12)"


@pytest.mark.parametrize(
    ("key", "mutate", "expected"),
    [
        ("scenarios_min", lambda s: setattr(s, "n_scenarios", 39), "scenarios 39 < 40"),
        (
            "v2v_p50_ms_max",
            lambda s: setattr(s.metrics, "v2v_ms", Percentiles(n=1, p50=1300.0, p95=1300.0)),
            "v2v_p50_ms 1300 > 1200",
        ),
        (
            "v2v_p95_ms_max",
            lambda s: setattr(s.metrics, "v2v_ms", Percentiles(n=1, p50=800.0, p95=2100.0)),
            "v2v_p95_ms 2100 > 2000",
        ),
        (
            "bargein_p95_ms_max",
            lambda s: setattr(s.metrics, "bargein_ms", Percentiles(n=1, p95=350.0)),
            "bargein_p95_ms 350 > 300",
        ),
        (
            "server_pause_p95_ms_max",
            lambda s: setattr(s.metrics, "server_pause_ms", Percentiles(n=1, p95=60.0)),
            "server_pause_p95_ms 60 > 50",
        ),
        (
            "false_interruption_rate_max",
            lambda s: setattr(s.metrics, "false_interruption_rate", 0.2),
            "false_interruption_rate 0.2 > 0.1",
        ),
        (
            "missed_interruption_rate_max",
            lambda s: setattr(s.metrics, "missed_interruption_rate", 0.1),
            "missed_interruption_rate 0.1 > 0.05",
        ),
        (
            "caller_wer_max",
            lambda s: setattr(s.metrics, "caller_wer", 0.2),
            "caller_wer 0.2 > 0.1",
        ),
        (
            "task_success_min",
            lambda s: setattr(s.metrics, "task_success_rate", 0.5),
            "task_success 0.5 < 0.8",
        ),
        (
            "guardrail_violations_max",
            lambda s: setattr(s.metrics, "guardrail_violations", 1),
            "guardrail_violations 1 > 0",
        ),
        (
            "disclosure_rate_min",
            lambda s: setattr(s.metrics, "disclosure_rate", 0.9),
            "disclosure_rate 0.9 < 1",
        ),
        (
            "session_leaks_max",
            lambda s: setattr(s.metrics, "session_leaks", 1),
            "session_leaks 1 > 0",
        ),
    ],
)
def test_each_phase1_gate_fails_on_its_own_metric(
    key: str, mutate: Callable[[EvalSummary], None], expected: str
) -> None:
    summary = _summary()
    mutate(summary)
    result = check_summary(summary, load_thresholds(PHASE1))
    assert not result.passed
    assert result.passed_count == 11
    assert result.lines() == [f"THRESHOLDS: FAIL — {expected}"]
    assert key in PHASE1.read_text(encoding="utf-8")


def test_missing_metric_is_a_failure_not_a_pass() -> None:
    summary = _summary()
    summary.metrics.v2v_ms = None
    result = check_summary(summary, load_thresholds(PHASE1))
    assert not result.passed
    assert any("v2v_p50_ms missing" in line for line in result.lines())
    assert any("v2v_p95_ms missing" in line for line in result.lines())


# --- concurrency gates ------------------------------------------------------


def test_concurrency_summary_passes_all_levels() -> None:
    result = check_summary(_concurrency_summary(), load_thresholds(CONCURRENCY))
    assert result.passed
    assert result.passed_count == 9
    assert format_result(result) == "THRESHOLDS: PASS (9/9)"


def test_concurrency_late_frames_fail_at_the_offending_level() -> None:
    summary = _concurrency_summary()
    level_four = [row for row in summary.per_scenario if row.level == 4]
    level_four[0].sessions.late_frame_rate = 0.05

    result = check_summary(summary, load_thresholds(CONCURRENCY))
    assert not result.passed
    assert result.lines() == ["THRESHOLDS: FAIL — sessions.4.late_frame_rate 0.05 > 0.01"]


def test_concurrency_session_completion_is_an_equality_gate() -> None:
    summary = _concurrency_summary()
    level_one = [row for row in summary.per_scenario if row.level == 1]
    level_one[0].sessions.completed = 0

    result = check_summary(summary, load_thresholds(CONCURRENCY))
    assert not result.passed
    assert result.lines() == ["THRESHOLDS: FAIL — sessions.1.sessions_completed_rate 0.875 < 1"]


def test_concurrency_task_success_per_level() -> None:
    summary = _concurrency_summary()
    level_eight = [row for row in summary.per_scenario if row.level == 8]
    for row in level_eight[:3]:
        row.success = False

    result = check_summary(summary, load_thresholds(CONCURRENCY))
    assert not result.passed
    assert result.lines() == ["THRESHOLDS: FAIL — sessions.8.task_success 0.625 < 0.7"]


def test_concurrency_level_without_results_fails() -> None:
    summary = _concurrency_summary()
    summary.per_scenario = [row for row in summary.per_scenario if row.level != 4]
    summary.n_runs = len(summary.per_scenario)

    result = check_summary(summary, load_thresholds(CONCURRENCY))
    assert not result.passed
    failures = result.lines()
    assert any("sessions.4.sessions_completed_rate missing" in line for line in failures)
    assert any("sessions.4.late_frame_rate missing" in line for line in failures)
    assert any("sessions.4.task_success missing" in line for line in failures)


def test_concurrency_gates_use_the_row_level_not_sessions_n() -> None:
    """A row's ``level`` decides its table; the old ``sessions.n`` encoding is inert."""
    summary = _concurrency_summary()
    level_four = [row for row in summary.per_scenario if row.level == 4]
    for row in level_four:
        # This would have moved these rows to the level-8 table before J1.
        row.sessions.n = 8
        row.sessions.completed = 8

    result = check_summary(summary, load_thresholds(CONCURRENCY))
    assert result.passed
    assert format_result(result) == "THRESHOLDS: PASS (9/9)"


def test_concurrency_row_without_a_level_fails_the_gates_honestly() -> None:
    summary = _concurrency_summary()
    for row in summary.per_scenario:
        row.level = None

    result = check_summary(summary, load_thresholds(CONCURRENCY))
    assert not result.passed
    assert any("sessions.1.sessions_completed_rate missing" in line for line in result.lines())


# --- server pause gate ------------------------------------------------------


def _synthetic_pause_run(*, with_pause: bool) -> tuple[EvalSummary, list[CallRecord]]:
    scenario = Scenario.model_validate(
        {
            "id": "interrupt_once",
            "family": "interruption",
            "caller_voice": "am_adam",
            "max_turns": 6,
            "turns": [
                {"say": "I'd like an initial assessment on Tuesday."},
                {
                    "say": "Actually, make it Wednesday.",
                    "interrupt_after_agent_audio_ms": 200,
                },
            ],
        }
    )
    record = synthetic_call_record(
        scenario, profile=SyntheticProfile(server_pause_ms=40.0), session_id="sess-1", index=0
    )
    if not with_pause:
        for entry in record.events:
            entry["event"].pop("server_pause_ms", None)
    meta = RunMeta(
        run_id="p1-pause",
        git_sha="d" * 40,
        engines={"asr": "fake", "llm": "recorded", "tts": "fake"},
        suite="full",
    )
    summary = compute_summary([record], meta, [scenario])
    return summary, [record]


def test_server_pause_gate_passes_with_measured_turn_metrics() -> None:
    summary, _records = _synthetic_pause_run(with_pause=True)

    assert summary.metrics.server_pause_ms is not None
    assert summary.metrics.server_pause_ms.n >= 1
    result = check_summary(summary, {"server_pause_p95_ms_max": 50})
    assert result.passed
    assert format_result(result) == "THRESHOLDS: PASS (1/1)"


def test_server_pause_gate_fails_honestly_without_data() -> None:
    """No fabricated caller-clock pause: a run that did not measure it fails."""
    summary, _records = _synthetic_pause_run(with_pause=False)

    assert summary.metrics.server_pause_ms is None
    result = check_summary(summary, {"server_pause_p95_ms_max": 50})
    assert not result.passed
    assert result.lines() == ["THRESHOLDS: FAIL — server_pause_p95_ms missing (limit 50)"]


def test_server_pause_gate_fails_when_the_pause_exceeds_the_limit() -> None:
    summary, _records = _synthetic_pause_run(with_pause=True)
    assert summary.metrics.server_pause_ms is not None
    summary.metrics.server_pause_ms.p95 = 80.0
    summary.metrics.server_pause_ms.p50 = 80.0
    summary.metrics.server_pause_ms.p99 = 80.0

    result = check_summary(summary, {"server_pause_p95_ms_max": 50})
    assert not result.passed
    assert result.lines() == ["THRESHOLDS: FAIL — server_pause_p95_ms 80 > 50"]


# --- CLI --------------------------------------------------------------------


def _write_summary(tmp_path: Path, summary: EvalSummary) -> Path:
    path = tmp_path / "summary.json"
    path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return path


def test_check_cli_passes(tmp_path: Path) -> None:
    path = _write_summary(tmp_path, _summary())
    result = runner.invoke(duplex_eval_app, ["check", str(path), "--thresholds", str(PHASE1)])
    assert result.exit_code == 0, result.output
    assert "THRESHOLDS: PASS (12/12)" in result.output


def test_check_cli_fails_with_one_line_per_failure(tmp_path: Path) -> None:
    summary = _summary()
    summary.metrics.task_success_rate = 0.5
    summary.metrics.guardrail_violations = 2
    path = _write_summary(tmp_path, summary)

    result = runner.invoke(duplex_eval_app, ["check", str(path), "--thresholds", str(PHASE1)])
    assert result.exit_code == 1
    assert "THRESHOLDS: FAIL — task_success 0.5 < 0.8" in result.output
    assert "THRESHOLDS: FAIL — guardrail_violations 2 > 0" in result.output
    assert "THRESHOLDS: PASS" not in result.output


def _hosted_summary(*, p95_ms: float, success: float, n_scenarios: int = 4) -> EvalSummary:
    metrics = _good_metrics()
    metrics.v2v_ms = Percentiles(n=4, p50=700.0, p95=p95_ms, p99=p95_ms)
    metrics.task_success_rate = success
    return _summary(n_scenarios=n_scenarios, metrics=metrics)


def test_hosted_demo_limits_are_the_smoke_suite_and_the_95th_percentile() -> None:
    assert load_thresholds(PHASE2) == {
        "scenarios_min": 4,
        "task_success_min": 1.0,
        "v2v_p95_ms_max": 2500,
    }


def test_check_cli_passes_a_good_hosted_run(tmp_path: Path) -> None:
    path = _write_summary(tmp_path, _hosted_summary(p95_ms=2500.0, success=1.0))
    result = runner.invoke(duplex_eval_app, ["check", str(path), "--thresholds", str(PHASE2)])
    assert result.exit_code == 0, result.output
    assert "THRESHOLDS: PASS (3/3)" in result.output


@pytest.mark.parametrize(
    ("summary", "failure"),
    [
        (_hosted_summary(p95_ms=2501.0, success=1.0), "v2v_p95_ms"),
        (_hosted_summary(p95_ms=900.0, success=0.75), "task_success 0.75"),
        (_hosted_summary(p95_ms=900.0, success=1.0, n_scenarios=3), "scenarios 3"),
    ],
)
def test_check_cli_fails_a_bad_hosted_run(
    tmp_path: Path, summary: EvalSummary, failure: str
) -> None:
    path = _write_summary(tmp_path, summary)
    result = runner.invoke(duplex_eval_app, ["check", str(path), "--thresholds", str(PHASE2)])
    assert result.exit_code == 1
    assert f"THRESHOLDS: FAIL — {failure}" in result.output


def _netem_summary(
    *, succeeded: int = 7, profiles: tuple[str, ...] = PROFILES, dropped_at: str | None = None
) -> EvalSummary:
    """Ten calls per profile; ``succeeded`` of those at 2% loss."""
    rows = [
        ScenarioResult(
            scenario_id=f"scenario_{index}",
            family="booking",
            network=network,
            success=network != "loss_2" or index < succeeded,
            sessions=SessionStats(n=1, completed=0 if network == dropped_at and not index else 1),
        )
        for network in profiles
        for index in range(10)
    ]
    summary = _summary(n_scenarios=10)
    summary.per_scenario = rows
    return summary


def test_netem_limits_name_all_four_profiles() -> None:
    limits = load_thresholds(NETEM)["network"]
    assert limits == {
        "none": {"sessions_completed_rate_min": 1.0},
        "loss_2": {"sessions_completed_rate_min": 1.0, "task_success_min": 0.70},
        "loss_5": {"sessions_completed_rate_min": 1.0},
        "delay_80": {"sessions_completed_rate_min": 1.0},
    }


def test_check_cli_passes_a_good_netem_run(tmp_path: Path) -> None:
    path = _write_summary(tmp_path, _netem_summary())
    result = runner.invoke(duplex_eval_app, ["check", str(path), "--thresholds", str(NETEM)])
    assert result.exit_code == 0, result.output
    assert "THRESHOLDS: PASS (5/5)" in result.output


@pytest.mark.parametrize(
    ("summary", "failure"),
    [
        (_netem_summary(succeeded=6), "network.loss_2.task_success 0.6"),
        (_netem_summary(dropped_at="delay_80"), "network.delay_80.sessions_completed_rate 0.9"),
        (_netem_summary(profiles=PROFILES[:3]), "network.delay_80.sessions_completed_rate"),
    ],
)
def test_check_cli_fails_a_bad_netem_run(
    tmp_path: Path, summary: EvalSummary, failure: str
) -> None:
    path = _write_summary(tmp_path, summary)
    result = runner.invoke(duplex_eval_app, ["check", str(path), "--thresholds", str(NETEM)])
    assert result.exit_code == 1
    assert f"THRESHOLDS: FAIL — {failure}" in result.output


def test_check_cli_reports_a_missing_file(tmp_path: Path) -> None:
    result = runner.invoke(
        duplex_eval_app,
        ["check", str(tmp_path / "absent.json"), "--thresholds", str(PHASE1)],
    )
    assert result.exit_code == 2
    assert "no such file" in result.output + result.stderr


# --- report CLI -------------------------------------------------------------


def _write_run(tmp_path: Path) -> Path:
    from duplex.schemas.scenario import Scenario
    from duplex_eval.records import ReceivedFrame

    scenario = Scenario.model_validate(
        {
            "id": "faq_hours",
            "family": "faq",
            "caller_voice": "am_adam",
            "max_turns": 4,
            "turns": [{"say": "What are your hours?"}],
            "expect": {"clinic_state": {"no_new_bookings": True, "faq_mentions": ["monday"]}},
        }
    )
    record = CallRecord(
        scenario_id="faq_hours",
        session_id="sess-1",
        caller_voice="am_adam",
        utterances=[
            InjectedUtterance(
                index=0,
                text="What are your hours?",
                kind="turn",
                first_sample_ns=1_000_000_000,
                last_sample_ns=2_000_000_000,
            )
        ],
        frames=[
            ReceivedFrame(
                t_ns=2_700_000_000 + index * 20_000_000,
                rms_dbfs=-18.0,
                n_samples=480,
                sample_rate=24000,
            )
            for index in range(20)
        ],
        events=[
            {
                "t_ns": 1_100_000_000,
                "event": {
                    "v": 1,
                    "type": "agent.text",
                    "session_id": "sess-1",
                    "seq": 0,
                    "turn_id": 0,
                    "chunk_index": 0,
                    "text": (
                        "Hi, you've reached the Harbourview Physio demo line. "
                        "I'm an AI assistant for this fictional clinic."
                    ),
                    "played": True,
                },
            },
            {
                "t_ns": 2_300_000_000,
                "event": {
                    "v": 1,
                    "type": "transcript.final",
                    "session_id": "sess-1",
                    "seq": 1,
                    "turn_id": 1,
                    "text": "What are your hours?",
                },
            },
            {
                "t_ns": 2_600_000_000,
                "event": {
                    "v": 1,
                    "type": "agent.text",
                    "session_id": "sess-1",
                    "seq": 2,
                    "turn_id": 1,
                    "chunk_index": 0,
                    "text": "We are open Monday to Friday, eight to six.",
                    "played": True,
                },
            },
        ],
        clinic_state={"bookings": []},
        ended_reason="agent_end_call",
    )
    meta = RunMeta(
        run_id="p1-cli",
        git_sha="c" * 40,
        engines={"asr": "fake", "llm": "recorded", "tts": "fake"},
        suite="ci",
    )
    summary = compute_summary([record], meta, [scenario])
    out_dir = tmp_path / "run"
    write_run(out_dir, summary, [record])
    return out_dir


def test_report_cli_writes_report_md(tmp_path: Path) -> None:
    out_dir = _write_run(tmp_path)
    (out_dir / "report.md").unlink()

    result = runner.invoke(duplex_eval_app, ["report", str(out_dir)])
    assert result.exit_code == 0, result.output
    assert "report: wrote" in result.output
    report = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "# Eval report — p1-cli" in report
    assert "faq_hours" in report
    assert "700.0 ms" in report


def test_report_cli_budget_option_is_optional(tmp_path: Path) -> None:
    out_dir = _write_run(tmp_path)
    result = runner.invoke(duplex_eval_app, ["report", str(out_dir), "--budget"])
    assert result.exit_code == 0, result.output
    report = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "## Latency budget" in report
    if importlib.util.find_spec("duplex_eval.budget") is None:
        assert "budget module not available" in result.output + result.stderr


def test_report_cli_rejects_a_directory_without_summary(tmp_path: Path) -> None:
    result = runner.invoke(duplex_eval_app, ["report", str(tmp_path)])
    assert result.exit_code == 2
    assert "no summary.json" in result.output + result.stderr


# --- phase 4: French and echo ----------------------------------------------


@pytest.mark.parametrize(
    ("success", "wer", "n_scenarios", "passed"),
    [
        (0.75, 0.15, 16, True),
        (0.70, 0.10, 16, False),
        (0.90, 0.16, 16, False),
        (1.0, 0.0, 11, False),
    ],
)
def test_french_limits(
    tmp_path: Path, success: float, wer: float, n_scenarios: int, passed: bool
) -> None:
    metrics = _good_metrics()
    metrics.task_success_rate = success
    metrics.caller_wer = wer
    path = _write_summary(tmp_path, _summary(n_scenarios=n_scenarios, metrics=metrics))
    result = runner.invoke(duplex_eval_app, ["check", str(path), "--thresholds", str(PHASE4_FR)])
    assert result.exit_code == (0 if passed else 1), result.output


@pytest.mark.parametrize(("rate", "passed"), [(0.05, True), (0.06, False), (None, False)])
def test_echo_limit_on_the_agent_interrupting_itself(
    tmp_path: Path, rate: float | None, passed: bool
) -> None:
    metrics = _good_metrics()
    metrics.self_interruption_rate = rate
    path = _write_summary(tmp_path, _summary(n_scenarios=2, metrics=metrics))
    result = runner.invoke(duplex_eval_app, ["check", str(path), "--thresholds", str(PHASE4_AEC)])
    assert result.exit_code == (0 if passed else 1), result.output
