"""The latency budget reconciles the two measurement systems (PRD FR-1.26).

The committed fixture is a two-session, four-turn run whose traces and call
records describe the same turns.  The stage sum is the server's own waterfall;
the caller v2v is computed only from the received frames and the injected
utterance's last sample.  Their difference is the residual, and every turn in
the fixture sits inside the 15% band.

The second half of the file proves the check has teeth: nudging one response
frame by 900 ms makes the fixture fail, and the strict mode names the run, the
turn and the size of the disagreement.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from duplex.schemas.eval_summary import validate_summary
from duplex.schemas.trace import validate_trace
from duplex_eval.budget import (
    STAGE_NAMES,
    SUM_STAGES,
    BudgetError,
    BudgetReconcileError,
    budget_table,
    readme_budget,
    render_markdown,
    stages_from_marks,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPO_ROOT / "evals" / "fixtures" / "runs" / "budget_sample"
MS = 1_000_000


def fixture_table() -> Any:
    return budget_table(FIXTURE)


def test_fixture_run_reconciles_within_15_percent() -> None:
    table = fixture_table()

    assert table.run_id == "budget-sample-0001"
    assert table.reconciles is True
    assert len(table.turns) == 4
    assert table.tolerance == 0.15
    for row in table.turns:
        assert row.stage_sum_ms is not None
        assert row.caller_v2v_ms is not None
        assert row.residual_ms is not None
        assert row.within_tolerance is True
        assert 0.0 < row.residual_ms / row.caller_v2v_ms <= 0.15


def test_stage_percentiles_are_reported_for_every_stage() -> None:
    table = fixture_table()

    assert set(table.stages) == set(STAGE_NAMES)
    assert table.stages["endpoint"].p50_ms == 250.0
    assert table.stages["eot_decision"].p50_ms == 35.0
    assert table.stages["asr_final"].p50_ms == 50.0
    assert table.stages["llm_ttft"].p50_ms == 600.0
    assert table.stages["tts_first_audio"].p50_ms == 400.0
    assert table.stages["first_frame_out"].p50_ms == 5.0
    assert table.stage_sum.p50_ms == 1305.0
    assert table.caller_v2v.p50_ms == 1340.0
    assert table.caller_v2v.p95_ms == 1560.0
    assert table.residual.p50_ms == 35.0
    assert table.summary_v2v_p50_ms == 1340.0

    assert table.stage_sum.n == 4
    assert table.caller_v2v.n == 4
    assert table.residual.n == 4


def test_turn_stage_numbers_equal_the_committed_trace_marks() -> None:
    table = fixture_table()
    traces = {}
    for path in sorted(FIXTURE.rglob("trace.v1.json")):
        trace = validate_trace(json.loads(path.read_text()))
        traces[trace.session_id] = trace
    turns_by_session = {
        session_id: {turn.turn_id: turn for turn in trace.turns}
        for session_id, trace in traces.items()
    }

    for row in table.turns:
        turn = turns_by_session[row.session_id][row.turn_id]
        marks = {
            name: getattr(turn.t, name)
            for name in (
                "speech_end",
                "eot",
                "asr_final",
                "llm_first_token",
                "tts_first_audio",
                "first_frame_out",
            )
        }
        marks.update(turn.t.model_extra or {})
        stages, stage_sum = stages_from_marks(marks)
        assert row.stages_ms == stages
        assert row.stage_sum_ms == stage_sum
        assert stage_sum == sum(stages[name] for name in SUM_STAGES)


def test_markdown_contains_the_required_labels_and_verdict() -> None:
    markdown = render_markdown(fixture_table())

    assert "llm_ttft" in markdown
    assert "residual(transport+jitter)" in markdown
    assert "eot_decision (informational)" in markdown
    assert "stage sum" in markdown
    assert "caller v2v" in markdown
    assert "reconciled: 4/4 turns within 15%" in markdown
    assert markdown.rstrip().splitlines()[-1] != ""


def test_summary_json_is_a_valid_eval_summary() -> None:
    summary = validate_summary(json.loads((FIXTURE / "summary.json").read_text()))
    assert summary.run_id == "budget-sample-0001"
    assert summary.metrics.v2v_ms is not None
    assert summary.metrics.v2v_ms.n == 4


def test_deliberately_inconsistent_fixture_fails_with_a_clear_message(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    shutil.copytree(FIXTURE, run)
    record_path = run / "sessions" / "s-0001" / "call.json"
    record: dict[str, Any] = json.loads(record_path.read_text())
    last = record["utterances"][0]["last_sample_ns"]
    times = record["frames"]["t_ns"]
    times[times.index(last + 1340 * MS)] += 900 * MS
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True))

    with pytest.raises(BudgetReconcileError, match="does not reconcile within 15%"):
        budget_table(run, strict=True)

    table = budget_table(run)
    assert table.reconciles is False
    failing = [row for row in table.turns if row.within_tolerance is False]
    assert len(failing) == 1
    assert failing[0].session_id == "s-0001"
    assert failing[0].turn_id == 0
    assert failing[0].caller_v2v_ms == pytest.approx(2240.0)
    assert failing[0].stage_sum_ms == pytest.approx(1305.0)
    assert any("outside 15%" in issue for issue in table.issues)


def test_missing_summary_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(BudgetError, match=r"no summary\.json"):
        budget_table(tmp_path)


def test_invalid_summary_is_a_clear_error(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text('{"schema_version": "eval-summary.v1"}')
    with pytest.raises(BudgetError, match="not a valid eval summary"):
        budget_table(tmp_path)


def test_summary_only_run_uses_the_aggregate_percentiles(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "eval-summary.v1",
                "run_id": "summary-only",
                "git_sha": "0" * 40,
                "engines": {"asr": "fake", "llm": "recorded", "tts": "fake"},
                "suite": "budget-sample",
                "n_scenarios": 1,
                "metrics": {
                    "v2v_ms": {"n": 10, "p50": 1340.0, "p95": 1500.0, "p99": 1600.0},
                    "stages_ms": {
                        "endpoint": {"n": 10, "p50": 250.0, "p95": 300.0, "p99": 320.0},
                        "eot_decision": {"n": 10, "p50": 35.0, "p95": 40.0, "p99": 45.0},
                        "asr_final": {"n": 10, "p50": 50.0, "p95": 60.0, "p99": 65.0},
                        "llm_ttft": {"n": 10, "p50": 600.0, "p95": 700.0, "p99": 720.0},
                        "tts_first_audio": {"n": 10, "p50": 400.0, "p95": 450.0, "p99": 470.0},
                        "first_frame_out": {"n": 10, "p50": 5.0, "p95": 6.0, "p99": 7.0},
                    },
                },
            }
        )
    )

    table = budget_table(tmp_path)
    assert table.turns == []
    assert table.reconciles is True
    assert table.stage_sum.p50_ms == 1305.0
    assert table.caller_v2v.p50_ms == 1340.0
    assert table.residual.n == 0
    assert any("aggregate" in issue for issue in table.issues)
    assert "residual(transport+jitter)" in render_markdown(table)


def test_turn_metrics_events_are_used_when_the_trace_is_missing(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "eval-summary.v1",
                "run_id": "events-only",
                "git_sha": "0" * 40,
                "engines": {"asr": "fake", "llm": "recorded", "tts": "fake"},
                "suite": "budget-sample",
                "n_scenarios": 1,
            }
        )
    )
    record: dict[str, Any] = {
        "scenario_id": "events-only",
        "session_id": "s-1",
        "caller_voice": "af_bella",
        "utterances": [
            {
                "index": 0,
                "text": "hello",
                "kind": "turn",
                "first_sample_ns": 0,
                "last_sample_ns": 1_000 * MS,
            }
        ],
        "frames": [
            {"t_ns": 1_040 * MS, "rms_dbfs": -20.0, "n_samples": 480, "sample_rate": 24_000}
        ],
        "events": [
            {
                "t_ns": 1_500 * MS,
                "event": {
                    "v": 1,
                    "type": "turn.metrics",
                    "session_id": "s-1",
                    "seq": 0,
                    "turn_id": 0,
                    "interrupted": False,
                    "stages_ms": {
                        "endpoint": 250.0,
                        "eot_decision": 35.0,
                        "asr_final": 50.0,
                        "llm_ttft": 600.0,
                        "tts_first_audio": 100.0,
                        "first_frame_out": 5.0,
                    },
                    "v2v_server_ms": 1005.0,
                },
            }
        ],
        "agent_audio_path": None,
        "clinic_state": {},
        "ended_reason": "caller_hangup",
        "errors": [],
    }
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "call.json").write_text(json.dumps(record))

    table = budget_table(tmp_path)
    assert len(table.turns) == 1
    row = table.turns[0]
    assert row.stage_sum_ms == 1005.0
    assert row.caller_v2v_ms == 40.0
    assert row.residual_ms == -965.0
    assert table.reconciles is False


def test_turn_with_a_missing_stage_is_not_reconciled(tmp_path: Path) -> None:
    """An interrupted turn without first_frame_out still appears, without a residual."""
    trace_dir = tmp_path / "sessions" / "s-1"
    trace_dir.mkdir(parents=True)
    trace = {
        "schema_version": "trace.v1",
        "session_id": "s-1",
        "engines": {"asr": "fake"},
        "turns": [
            {
                "turn_id": 0,
                "user_text": "hi",
                "agent_text_played": "hello —",
                "interrupted": True,
                "t": {"speech_end": 1000 * MS, "eot": 1250 * MS, "asr_final": 1300 * MS},
                "tool_calls": [],
            }
        ],
    }
    (trace_dir / "trace.v1.json").write_text(json.dumps(trace))
    (trace_dir / "call.json").write_text(
        json.dumps(
            {
                "scenario_id": "interrupted",
                "session_id": "s-1",
                "caller_voice": "af_bella",
                "utterances": [
                    {
                        "index": 0,
                        "text": "hi",
                        "kind": "turn",
                        "first_sample_ns": 0,
                        "last_sample_ns": 1000 * MS,
                    }
                ],
                "frames": [
                    {"t_ns": 1300 * MS, "rms_dbfs": -20.0, "n_samples": 480, "sample_rate": 24_000}
                ],
                "events": [],
                "agent_audio_path": None,
                "clinic_state": {},
                "ended_reason": "error",
                "errors": [],
            }
        )
    )
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "eval-summary.v1",
                "run_id": "interrupted",
                "git_sha": "0" * 40,
                "engines": {"asr": "fake", "llm": "recorded", "tts": "fake"},
                "suite": "budget-sample",
                "n_scenarios": 1,
            }
        )
    )

    table = budget_table(tmp_path)
    row = table.turns[0]
    assert row.interrupted is True
    assert row.stage_sum_ms is None
    assert row.caller_v2v_ms == 300.0
    assert row.residual_ms is None
    assert row.within_tolerance is None


def test_budget_reads_a_record_saved_by_the_records_module(tmp_path: Path) -> None:
    """The real `save_call` layout (compact columns) is what the budget sees."""
    from duplex_eval.records import CallRecord, InjectedUtterance, ReceivedFrame, save_call

    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "eval-summary.v1",
                "run_id": "saved-record",
                "git_sha": "0" * 40,
                "engines": {"asr": "fake", "llm": "recorded", "tts": "fake"},
                "suite": "budget-sample",
                "n_scenarios": 1,
            }
        )
    )
    session_dir = tmp_path / "traces"
    session_dir.mkdir()
    (session_dir / "trace.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "trace.v1",
                "session_id": "s-1",
                "engines": {"asr": "fake"},
                "turns": [
                    {
                        "turn_id": 0,
                        "user_text": "hello",
                        "agent_text_played": "hi",
                        "interrupted": False,
                        "t": {
                            "speech_end": 1_000 * MS,
                            "eot": 1_200 * MS,
                            "asr_final": 1_250 * MS,
                            "llm_first_token": 1_750 * MS,
                            "tts_first_audio": 1_950 * MS,
                            "first_frame_out": 1_955 * MS,
                        },
                        "tool_calls": [],
                    }
                ],
            }
        )
    )
    record = CallRecord(
        scenario_id="saved",
        session_id="s-1",
        caller_voice="af_bella",
        utterances=[
            InjectedUtterance(
                index=0,
                text="hello",
                kind="turn",
                first_sample_ns=100 * MS,
                last_sample_ns=1_000 * MS,
            )
        ],
        frames=[ReceivedFrame(t_ns=2_000 * MS, rms_dbfs=-20.0, n_samples=480, sample_rate=24_000)],
        ended_reason="caller_hangup",
    )
    save_call(record, tmp_path / "calls" / "saved__s-1.json")

    table = budget_table(tmp_path)
    assert len(table.turns) == 1
    row = table.turns[0]
    assert row.stage_sum_ms == 955.0
    assert row.caller_v2v_ms == 1_000.0
    assert row.residual_ms == 45.0
    assert row.within_tolerance is True
    assert table.reconciles is True


# --- time per stage for the README -------------------------------------------

#: Sums to 1000 ms (``eot_decision`` is inside ``endpoint``).
README_STAGES = {
    "endpoint": 250.0,
    "eot_decision": 35.0,
    "asr_final": 50.0,
    "llm_ttft": 600.0,
    "tts_first_audio": 95.0,
    "first_frame_out": 5.0,
}


def _events_run(
    tmp_path: Path,
    turns: list[tuple[str, float]],
    *,
    metrics_per_turn: int = 1,
) -> Path:
    """A run whose turns are ``(utterance kind, caller voice-to-voice ms)``.

    The server side is :data:`README_STAGES` for every turn, sent as the
    ``turn.metrics`` events a real run records.
    """
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "eval-summary.v1",
                "run_id": "readme-budget",
                "git_sha": "0" * 40,
                "engines": {"asr": "parakeet", "llm": "mlx", "tts": "kokoro"},
                "suite": "budget-sample",
                "n_scenarios": 1,
            }
        )
    )
    utterances: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    for index, (kind, v2v_ms) in enumerate(turns):
        end = (index + 1) * 10_000 * MS
        utterances.append(
            {
                "index": index,
                "text": "hello",
                "kind": kind,
                "first_sample_ns": end - 500 * MS,
                "last_sample_ns": end,
            }
        )
        frames.append(
            {
                "t_ns": end + int(v2v_ms * MS),
                "rms_dbfs": -20.0,
                "n_samples": 480,
                "sample_rate": 24_000,
            }
        )
        event = {
            "type": "turn.metrics",
            "turn_id": index + 1,
            "interrupted": False,
            "stages_ms": README_STAGES,
        }
        events.extend({"t_ns": end + 2_000 * MS, "event": event} for _ in range(metrics_per_turn))
    record = {
        "session_id": "s-1",
        "utterances": utterances,
        "frames": frames,
        "events": events,
    }
    (tmp_path / "calls").mkdir()
    (tmp_path / "calls" / "call.json").write_text(json.dumps(record))
    return tmp_path


def test_stages_within_15_percent_of_the_measured_total_pass(tmp_path: Path) -> None:
    # 1000 ms of stages in 1170 ms measured: 14.5 % apart.
    table = budget_table(_events_run(tmp_path, [("turn", 1170.0)] * 3))

    section, problem = readme_budget(table)

    assert problem is None
    for label in ("endpoint", "asr_final", "llm_ttft", "tts_first_audio", "first_frame_out"):
        assert f"| {label} | " in section
    assert "| residual(transport+jitter) | 170.0 | 170.0 |" in section
    assert "| all stages | 1000.0 | 1000.0 |" in section
    assert "| measured total | 1170.0 | 1170.0 |" in section
    assert "14.5% apart (limit 15%)" in section


@pytest.mark.parametrize("measured", [1200.0, 850.0], ids=["too little", "too much"])
def test_stages_further_than_15_percent_from_the_total_fail(
    tmp_path: Path, measured: float
) -> None:
    table = budget_table(_events_run(tmp_path, [("turn", measured)] * 3))

    section, problem = readme_budget(table)

    assert problem is not None
    assert "do not add up" in problem
    assert f"| measured total | {measured:.1f} |" in section


def test_one_slow_turn_is_counted_and_does_not_fail_the_table(tmp_path: Path) -> None:
    table = budget_table(_events_run(tmp_path, [("turn", 1040.0)] * 4 + [("turn", 3000.0)]))

    section, problem = readme_budget(table)

    assert problem is None
    assert "4 of 5 turns" in section


def test_answers_to_interruptions_are_left_out_of_the_table(tmp_path: Path) -> None:
    # The old reply may still be playing, so 20 ms is not a voice-to-voice time.
    turns = [("turn", 1040.0), ("interruption", 20.0), ("interruption", 20.0)]
    table = budget_table(_events_run(tmp_path, turns))

    section, problem = readme_budget(table)

    assert problem is None
    assert "Over 1 turns" in section
    assert "| measured total | 1040.0 |" in section


def test_a_turn_reported_twice_is_counted_once(tmp_path: Path) -> None:
    turns = [("turn", 1040.0), ("turn", 1040.0)]

    table = budget_table(_events_run(tmp_path, turns, metrics_per_turn=2))

    assert [row.turn_id for row in table.turns] == [1, 2]
    assert not table.issues


def test_a_run_without_per_turn_timings_cannot_pass(tmp_path: Path) -> None:
    table = budget_table(_events_run(tmp_path, []))

    section, problem = readme_budget(table)

    assert problem is not None
    assert "no turn has both" in problem
    assert section == ""
