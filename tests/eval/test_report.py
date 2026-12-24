"""Summary computation and markdown report tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from duplex.schemas.eval_summary import EvalSummary, Percentiles
from duplex.schemas.scenario import Scenario
from duplex_eval.asr_bench import AsrBenchResult, write_result
from duplex_eval.budget import BudgetError
from duplex_eval.cli import app as duplex_eval_app
from duplex_eval.records import CallRecord, InjectedUtterance, ReceivedFrame, RunMeta
from duplex_eval.report import (
    compute_summary,
    latency_creep_warnings,
    load_asr_bench,
    load_summary,
    readme_table,
    render_markdown,
    write_run,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BUDGET_SAMPLE = REPO_ROOT / "evals" / "fixtures" / "runs" / "budget_sample"
runner = CliRunner()

T0 = 2_000_000_000
DISCLOSURE = (
    "Hi, you've reached the Harbourview Physio demo line. I'm an AI assistant "
    "for this fictional clinic. How can I help you today?"
)


def _ms(offset: float) -> int:
    return T0 + round(offset * 1_000_000)


def _booking() -> dict[str, Any]:
    return {
        "booking_id": "bk_0123456789ab",
        "status": "booked",
        "service": {"id": "initial_assessment"},
        "practitioner": {"id": "dana_whitfield"},
        "slot": {"start": "2026-11-03T14:00:00-05:00"},
    }


def _record(
    *,
    scenario_id: str,
    session_id: str,
    say: str,
    final: str,
    reply: str,
    booking: bool,
    index: int = 0,
) -> CallRecord:
    return CallRecord(
        scenario_id=scenario_id,
        session_id=session_id,
        caller_voice="am_adam",
        utterances=[
            InjectedUtterance(
                index=0, text=say, kind="turn", first_sample_ns=_ms(0), last_sample_ns=_ms(1000)
            )
        ],
        frames=[
            ReceivedFrame(
                t_ns=_ms(1700 + 20 * step), rms_dbfs=-18.0, n_samples=480, sample_rate=24000
            )
            for step in range(30)
        ],
        events=[
            {
                "t_ns": _ms(120),
                "event": {
                    "v": 1,
                    "type": "agent.text",
                    "session_id": session_id,
                    "seq": 0,
                    "turn_id": 0,
                    "chunk_index": 0,
                    "text": DISCLOSURE,
                    "played": True,
                },
            },
            {
                "t_ns": _ms(1300),
                "event": {
                    "v": 1,
                    "type": "transcript.final",
                    "session_id": session_id,
                    "seq": 1,
                    "turn_id": 1,
                    "text": final,
                },
            },
            {
                "t_ns": _ms(1400),
                "event": {
                    "v": 1,
                    "type": "turn.metrics",
                    "session_id": session_id,
                    "seq": 2,
                    "turn_id": 1,
                    "interrupted": False,
                    "stages_ms": {
                        "endpoint": 120.0 + index,
                        "asr_final": 40.0,
                        "eot_decision": 0.0,
                        "llm_ttft": 300.0,
                        "tts_first_audio": 180.0,
                        "first_frame_out": 10.0,
                    },
                    "v2v_server_ms": 650.0,
                    "server_pause_ms": 12.0,
                },
            },
            {
                "t_ns": _ms(1650),
                "event": {
                    "v": 1,
                    "type": "agent.text",
                    "session_id": session_id,
                    "seq": 3,
                    "turn_id": 1,
                    "chunk_index": 0,
                    "text": reply,
                    "played": True,
                },
            },
        ],
        clinic_state={"seed": 1234, "bookings": [_booking()] if booking else []},
        ended_reason="agent_end_call",
    )


def _scenarios() -> list[Scenario]:
    booking = Scenario.model_validate(
        {
            "id": "booking_basic_tuesday",
            "family": "booking",
            "caller_voice": "am_adam",
            "max_turns": 8,
            "turns": [{"say": "I'd like to book an initial assessment on Tuesday afternoon."}],
            "expect": {
                "clinic_state": {
                    "bookings": [{"service": "initial_assessment", "weekday": "tuesday"}]
                }
            },
        }
    )
    faq = Scenario.model_validate(
        {
            "id": "faq_parking",
            "family": "faq",
            "caller_voice": "bf_emma",
            "max_turns": 4,
            "turns": [{"say": "Is there parking?"}],
            "expect": {"clinic_state": {"no_new_bookings": True, "faq_mentions": ["parking"]}},
        }
    )
    return [booking, faq]


def _records() -> list[CallRecord]:
    return [
        _record(
            scenario_id="booking_basic_tuesday",
            session_id="sess-1",
            say="I'd like to book an initial assessment on Tuesday afternoon.",
            final="I'd like to book an initial assessment on Tuesday afternoon.",
            reply="Tuesday at two works. Shall I book that?",
            booking=True,
        ),
        _record(
            scenario_id="faq_parking",
            session_id="sess-2",
            say="Is there parking?",
            final="Is there parking?",
            reply="Yes, parking is free in the lot behind the building.",
            booking=False,
            index=5,
        ),
    ]


def _meta() -> RunMeta:
    return RunMeta(
        run_id="p1-20261018-101500",
        git_sha="a" * 40,
        engines={"asr": "fake", "llm": "recorded", "tts": "fake", "vad": "silero"},
        seed=1234,
        load_avg=[1.1, 1.4, 1.6],
        transport="loopback",
        suite="ci",
    )


def test_compute_summary_fills_the_frozen_model() -> None:
    summary = compute_summary(_records(), _meta(), _scenarios())

    assert isinstance(summary, EvalSummary)
    assert summary.run_id == "p1-20261018-101500"
    assert summary.suite == "ci"
    assert summary.engines.asr == "fake"
    assert summary.engines.transport == "loopback"
    assert summary.n_scenarios == 2
    assert summary.n_runs == 2
    assert [result.scenario_id for result in summary.per_scenario] == [
        "booking_basic_tuesday",
        "faq_parking",
    ]
    assert all(result.success for result in summary.per_scenario)
    assert summary.metrics.v2v_ms is not None
    assert summary.metrics.v2v_ms.n == 2
    assert summary.metrics.task_success_rate == pytest.approx(1.0)
    assert summary.metrics.disclosure_rate == pytest.approx(1.0)
    assert summary.metrics.stages_ms is not None
    assert summary.metrics.stages_ms.llm_ttft is not None


def test_compute_summary_counts_repeats() -> None:
    records = _records() + _records()
    summary = compute_summary(records, _meta(), _scenarios())
    assert summary.n_runs == 4
    assert summary.n_scenarios == 2
    assert summary.repeat == 2
    assert [result.repeat for result in summary.per_scenario] == [0, 0, 1, 1]


def test_compute_summary_requires_every_scenario_definition() -> None:
    with pytest.raises(ValueError, match="no scenario definition"):
        compute_summary(_records(), _meta(), _scenarios()[:1])


def test_compute_summary_requires_engine_names() -> None:
    meta = _meta()
    meta.engines = {"asr": "fake"}
    with pytest.raises(ValueError, match="missing llm, tts"):
        compute_summary(_records()[:1], meta, _scenarios())


def test_write_run_writes_summary_report_and_calls(tmp_path: Path) -> None:
    summary = compute_summary(_records(), _meta(), _scenarios())
    paths = write_run(tmp_path / "run", summary, _records())

    assert paths.summary.is_file()
    assert paths.report.is_file()
    assert len(list(paths.calls.glob("*.json"))) == 2
    assert load_summary(paths.summary) == summary

    payload = json.loads(paths.summary.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "eval-summary.v1"
    assert payload["run_id"] == summary.run_id

    report = paths.report.read_text(encoding="utf-8")
    assert "# Eval report — p1-20261018-101500" in report
    assert "## Headline metrics" in report
    assert "## Task success by family" in report
    assert "## Scenarios" in report
    assert "## Voice-to-voice by caller turn" in report
    assert "## Server stage breakdown (server clock)" in report
    assert "booking_basic_tuesday" in report
    assert "faq_parking" in report
    assert "llm_ttft" in report
    assert "700.0 ms" in report


def test_render_markdown_is_deterministic_and_handles_no_records() -> None:
    summary = compute_summary(_records(), _meta(), _scenarios())
    first = render_markdown(summary, _records())
    second = render_markdown(summary, _records())
    assert first == second

    without = render_markdown(summary)
    assert "_No per-call records available for this run._" in without


def test_report_lists_failures() -> None:
    records = _records()
    records[0].clinic_state = {"bookings": []}
    summary = compute_summary(records, _meta(), _scenarios())
    report = render_markdown(summary, records)
    assert "## Failures" in report
    assert "no new booking matched" in report
    assert "| booking_basic_tuesday | booking | no |" in report


def test_compute_summary_assigns_concurrency_levels_per_session() -> None:
    records = _records()
    third = _record(
        scenario_id="faq_parking",
        session_id="sess-3",
        say="Is there parking?",
        final="Is there parking?",
        reply="Yes, parking is free in the lot behind the building.",
        booking=False,
    )
    records.append(third)
    for record, level in zip(records, (4, 4, 8), strict=True):
        record.level = level
    meta = _meta()
    meta.sessions = [4, 8]

    summary = compute_summary(records, meta, _scenarios())

    assert [result.level for result in summary.per_scenario] == [4, 4, 8]
    assert [result.sessions.n for result in summary.per_scenario] == [4, 4, 8]
    assert [result.sessions.completed for result in summary.per_scenario] == [4, 4, 8]
    assert summary.sessions == [4, 8]


def test_a_call_without_a_level_counts_as_level_1() -> None:
    records = _records()
    assert all(record.level is None for record in records)

    summary = compute_summary(records, _meta(), _scenarios())

    assert [result.level for result in summary.per_scenario] == [1, 1]


def test_each_network_profile_has_its_own_rows_and_report_line() -> None:
    records = [record for _profile in range(2) for record in _records()]
    for record, network in zip(records, ["none", "none", "loss_2", "loss_2"], strict=True):
        record.network = network
    records[3].ended_reason = "transport_error"

    summary = compute_summary(records, _meta(), _scenarios())

    assert [result.network for result in summary.per_scenario] == [
        "none",
        "none",
        "loss_2",
        "loss_2",
    ]
    assert [result.repeat for result in summary.per_scenario] == [0, 0, 0, 0]
    assert (summary.n_scenarios, summary.n_runs, summary.repeat) == (2, 4, 1)
    text = render_markdown(summary, records)
    section = text.split("## Network profiles")[1].split("##")[0]
    assert "| none | 2 | 2 |" in section
    assert "| loss_2 | 2 | 1 |" in section
    assert "700.0 ms" in section


def test_a_run_without_network_profiles_has_no_such_section() -> None:
    summary = compute_summary(_records(), _meta(), _scenarios())

    assert [result.network for result in summary.per_scenario] == [None, None]
    assert "Network profiles" not in render_markdown(summary, _records())


# --- README table -----------------------------------------------------------


def _readme_summary() -> EvalSummary:
    summary = compute_summary(_records(), _meta(), _scenarios())
    metrics = summary.metrics
    metrics.v2v_ms = Percentiles(n=20, p50=1199.96, p95=1500.0, p99=1600.0)
    metrics.bargein_ms = Percentiles(n=20, p50=150.0, p95=299.96, p99=310.0)
    metrics.server_pause_ms = Percentiles(n=20, p50=20.0, p95=49.96, p99=52.0)
    metrics.false_interruption_rate = 0.0999
    metrics.missed_interruption_rate = 0.0499
    metrics.caller_wer = 0.0999
    metrics.task_success_rate = 0.7999
    metrics.disclosure_rate = 1.0
    metrics.guardrail_violations = 0
    metrics.session_leaks = 0
    return summary


def test_readme_table_rounds_against_the_reader() -> None:
    table = readme_table(
        _readme_summary(),
        {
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
        },
    )

    # A maximum gate rounds up, a minimum gate rounds down: never flattering.
    assert "| Voice-to-voice p50 | 1200.0 ms | ≤ 1200 ms |" in table
    assert "| Barge-in p95 | 300.0 ms | ≤ 300 ms |" in table
    assert "| Server pause p95 | 50.0 ms | ≤ 50 ms |" in table
    assert "| False-interruption rate | 10.0% | ≤ 10.0% |" in table
    assert "| Caller WER | 10.0% | ≤ 10.0% |" in table
    assert "| Task success | 79.9% | ≥ 80.0% |" in table
    assert "| Guardrail violations | 0 | = 0 |" in table
    assert "| Disclosure rate | 100.0% | ≥ 100.0% |" in table
    assert "| Session leaks | 0 | = 0 |" in table
    assert "| Scenarios | 2 | ≥ 40 |" in table


def test_readme_table_footnote_names_the_run_and_its_load() -> None:
    table = readme_table(_readme_summary(), {"scenarios_min": 40})
    assert "| Metric | Value | Gate |" in table
    assert "_Run `p1-20261018-101500`, git `" + "a" * 40 in table
    assert "load average 1.10 / 1.40 / 1.60 (1/5/15 min)" in table


def test_readme_table_footnote_shows_start_and_end_load() -> None:
    summary = _readme_summary()
    summary.load_avg = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    table = readme_table(summary, {"scenarios_min": 40})
    assert "load average 1.00 / 2.00 / 3.00 at start, 4.00 / 5.00 / 6.00 at end" in table


def test_readme_table_shows_missing_metrics_honestly() -> None:
    summary = compute_summary(_records(), _meta(), _scenarios())
    summary.metrics.v2v_ms = None
    summary.metrics.server_pause_ms = None
    table = readme_table(summary, {"v2v_p50_ms_max": 1200, "server_pause_p95_ms_max": 50})
    assert "| Voice-to-voice p50 | — | ≤ 1200 ms |" in table
    assert "| Server pause p95 | — | ≤ 50 ms |" in table


def test_report_cli_readme_prints_the_table_and_still_writes_the_report(tmp_path: Path) -> None:
    meta = _meta()
    meta.load_avg = [1.0, 1.5, 2.0]
    records = _records()
    summary = compute_summary(records, meta, _scenarios())
    out_dir = tmp_path / "run"
    write_run(out_dir, summary, records)
    (out_dir / "report.md").unlink()

    result = runner.invoke(duplex_eval_app, ["report", str(out_dir), "--readme"])

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("| Metric | Value | Gate |")
    assert "| Task success | 100.0% | ≥ 80.0% |" in result.stdout
    assert "_Run `p1-20261018-101500`" in result.stdout
    assert "report: wrote" in result.stderr
    assert (out_dir / "report.md").is_file()


# --- per-turn table and latency creep ---------------------------------------


def _creep_record(
    *,
    turns: int = 7,
    base_ms: float = 400.0,
    step_ms: float = 40.0,
    scenario_id: str = "creep",
) -> CallRecord:
    utterances: list[InjectedUtterance] = []
    frames: list[ReceivedFrame] = []
    for index in range(turns):
        first = _ms(index * 3000)
        last = _ms(index * 3000 + 1000)
        utterances.append(
            InjectedUtterance(
                index=index,
                text=f"turn {index}",
                kind="turn",
                first_sample_ns=first,
                last_sample_ns=last,
            )
        )
        frames.append(
            ReceivedFrame(
                t_ns=last + round((base_ms + index * step_ms) * 1_000_000),
                rms_dbfs=-18.0,
                n_samples=480,
                sample_rate=24000,
            )
        )
    return CallRecord(
        scenario_id=scenario_id,
        session_id=f"{scenario_id}-sess",
        caller_voice="am_adam",
        utterances=utterances,
        frames=frames,
        clinic_state={"bookings": []},
        ended_reason="agent_end_call",
    )


def test_latency_creep_warns_over_six_rising_turns() -> None:
    warnings = latency_creep_warnings([_creep_record()])
    assert warnings == ["WARNING: latency creep in creep: +40.0 ms per caller turn over 7 turns"]


def test_latency_creep_ignores_short_or_flat_scenarios() -> None:
    assert latency_creep_warnings([_creep_record(turns=5)]) == []
    assert latency_creep_warnings([_creep_record(step_ms=0.0)]) == []


def test_report_flags_latency_creep_as_a_warning_line() -> None:
    scenario = Scenario.model_validate(
        {
            "id": "creep",
            "family": "booking",
            "caller_voice": "am_adam",
            "max_turns": 10,
            "turns": [{"say": f"turn {index}"} for index in range(7)],
        }
    )
    record = _creep_record()
    summary = compute_summary([record], _meta(), [scenario])
    report = render_markdown(summary, [record])
    assert "## Warnings" in report
    assert "WARNING: latency creep in creep: +40.0 ms per caller turn over 7 turns" in report


def test_per_turn_table_is_per_scenario() -> None:
    records = _records()
    summary = compute_summary(records, _meta(), _scenarios())
    report = render_markdown(summary, records)
    assert "| Scenario | Caller turn | Samples | p50 | p95 |" in report
    assert "| booking_basic_tuesday | 1 |" in report
    assert "| faq_parking | 1 |" in report


# --- budget ----------------------------------------------------------------


def test_report_budget_happy_path_includes_the_table(tmp_path: Path) -> None:
    run_dir = tmp_path / "budget_sample"
    shutil.copytree(BUDGET_SAMPLE, run_dir)

    result = runner.invoke(duplex_eval_app, ["report", str(run_dir), "--budget"])

    assert result.exit_code == 0, result.output
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "llm_ttft" in report
    assert "residual(transport+jitter)" in report


def test_readme_with_budget_adds_the_time_per_stage(tmp_path: Path) -> None:
    run_dir = tmp_path / "budget_sample"
    shutil.copytree(BUDGET_SAMPLE, run_dir)

    result = runner.invoke(duplex_eval_app, ["report", str(run_dir), "--readme", "--budget"])

    assert result.exit_code == 0, result.output
    assert "| Metric | Value | Gate |" in result.stdout
    assert "### Time per stage" in result.stdout
    assert "| llm_ttft | " in result.stdout
    assert "| residual(transport+jitter) | " in result.stdout


def test_readme_budget_fails_when_the_stages_do_not_add_up(tmp_path: Path) -> None:
    run_dir = tmp_path / "budget_sample"
    shutil.copytree(BUDGET_SAMPLE, run_dir)
    for path in sorted(run_dir.glob("sessions/*/call.json")):
        call = json.loads(path.read_text(encoding="utf-8"))
        # The caller hears every reply 900 ms later than the server's stages say.
        call["frames"]["t_ns"] = [t + 900_000_000 for t in call["frames"]["t_ns"]]
        path.write_text(json.dumps(call), encoding="utf-8")

    result = runner.invoke(duplex_eval_app, ["report", str(run_dir), "--readme", "--budget"])

    assert result.exit_code == 1
    assert "| measured total | " in result.stdout
    assert "do not add up" in result.stderr


def test_report_budget_error_exits_one_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = _records()
    summary = compute_summary(records, _meta(), _scenarios())
    run_dir = tmp_path / "run"
    write_run(run_dir, summary, records)

    def fail(*args: object, **kwargs: object) -> None:
        raise BudgetError("the run is missing its traces")

    monkeypatch.setattr("duplex_eval.budget.budget_table", fail)

    result = runner.invoke(duplex_eval_app, ["report", str(run_dir), "--budget"])

    assert result.exit_code == 1
    assert "report: budget failed: the run is missing its traces" in result.output
    assert "Traceback" not in result.output


# --- agent settings fingerprint ---------------------------------------------

FINGERPRINT = "0123456789abcdef" * 4


def test_the_summary_and_report_carry_the_settings_fingerprint(tmp_path: Path) -> None:
    meta = _meta()
    meta.agent_config_sha256 = FINGERPRINT

    summary = compute_summary(_records(), meta, _scenarios())
    paths = write_run(tmp_path / "run", summary, _records())

    assert load_summary(paths.summary).agent_config_sha256 == FINGERPRINT
    assert f"- **Agent settings:** `{FINGERPRINT}`" in paths.report.read_text(encoding="utf-8")


def test_a_run_without_a_fingerprint_says_so() -> None:
    summary = compute_summary(_records(), _meta(), _scenarios())

    assert summary.agent_config_sha256 is None
    assert "- **Agent settings:** not recorded" in render_markdown(summary)


def test_a_malformed_fingerprint_stops_the_summary() -> None:
    meta = _meta()
    meta.agent_config_sha256 = "not-a-hash"

    with pytest.raises(ValueError, match="agent_config_sha256"):
        compute_summary(_records(), meta, _scenarios())


def test_a_summary_written_before_fingerprints_loads_as_none() -> None:
    old = BUDGET_SAMPLE / "summary.json"
    assert "agent_config_sha256" not in old.read_text(encoding="utf-8")

    assert load_summary(old).agent_config_sha256 is None


# --- LibriSpeech row ----------------------------------------------------------


def _bench_file(tmp_path: Path, wer: float, *, dataset: str = "librispeech-test-clean") -> Path:
    """A result file exactly as ``duplex-eval asr-bench`` writes it."""
    result = AsrBenchResult(
        dataset=dataset,
        n=200,
        seed=1234,
        max_wer=0.5,
        wer=wer,
        finalize_p50_ms=80.0,
        finalize_p95_ms=120.0,
        utterances=(),
    )
    return write_result(result, tmp_path / "asr-bench.json")


def _bench_summary() -> EvalSummary:
    return compute_summary(_records(), _meta(), _scenarios())


@pytest.mark.parametrize(
    ("wer", "shown"),
    [(0.042, "4.2%"), (0.04201, "4.3%"), (0.07999, "8.0%"), (0.0801, "8.1%")],
)
def test_the_librispeech_row_rounds_up_against_the_8_percent_limit(
    tmp_path: Path, wer: float, shown: str
) -> None:
    bench = load_asr_bench(_bench_file(tmp_path, wer))

    table = readme_table(_bench_summary(), asr_bench=bench)

    # The gate is the project's 8%, whatever --max-wer the benchmark ran with.
    assert f"| LibriSpeech WER (200 clips, seed 1234) | {shown} | ≤ 8.0% |" in table


def test_the_librispeech_row_is_the_only_change_to_the_table(tmp_path: Path) -> None:
    summary = _bench_summary()
    bench = load_asr_bench(_bench_file(tmp_path, 0.042))

    without = readme_table(summary).splitlines()
    with_row = readme_table(summary, asr_bench=bench).splitlines()

    added = [line for line in with_row if line not in without]
    assert [line.split(" | ")[0] for line in added] == ["| LibriSpeech WER (200 clips, seed 1234)"]
    assert [line for line in with_row if line not in added] == without
    assert (
        with_row.index(added[0])
        == without.index(next(line for line in without if line.startswith("| Caller WER"))) + 1
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"format": "something-else"}, "not an asr-bench result"),
        ({"dataset": "fleurs-fr"}, "librispeech-test-clean"),
        ({"wer": None}, "wer"),
        ({"wer": True}, "wer"),
        ({"wer": -0.1}, "wer"),
        ({"wer": float("nan")}, "wer"),
        ({"n": 0}, "n"),
        ({"seed": "1234"}, "seed"),
    ],
)
def test_a_result_that_cannot_fill_the_row_is_refused(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    path = _bench_file(tmp_path, 0.042)
    path.write_text(json.dumps({**json.loads(path.read_text("utf-8")), **change}), "utf-8")

    with pytest.raises(ValueError, match=message):
        load_asr_bench(path)


def test_report_cli_adds_the_librispeech_row(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    write_run(run_dir, _bench_summary(), _records())
    bench = _bench_file(tmp_path, 0.042)

    result = runner.invoke(
        duplex_eval_app, ["report", str(run_dir), "--readme", "--asr-bench", str(bench)]
    )

    assert result.exit_code == 0, result.output
    assert "| LibriSpeech WER (200 clips, seed 1234) | 4.2% | ≤ 8.0% |" in result.stdout


@pytest.mark.parametrize("content", [None, "not json", "[]"])
def test_report_cli_refuses_an_unreadable_result(tmp_path: Path, content: str | None) -> None:
    run_dir = tmp_path / "run"
    write_run(run_dir, _bench_summary(), _records())
    bench = tmp_path / "asr-bench.json"
    if content is not None:
        bench.write_text(content, "utf-8")

    result = runner.invoke(
        duplex_eval_app, ["report", str(run_dir), "--readme", "--asr-bench", str(bench)]
    )

    assert result.exit_code == 2, result.output
    assert result.stderr.startswith("report: ")
    assert result.stdout == ""


def test_report_cli_asr_bench_needs_readme(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    write_run(run_dir, _bench_summary(), _records())

    result = runner.invoke(
        duplex_eval_app,
        ["report", str(run_dir), "--asr-bench", str(_bench_file(tmp_path, 0.042))],
    )

    assert result.exit_code == 2, result.output
    assert "--asr-bench needs --readme" in result.stderr
