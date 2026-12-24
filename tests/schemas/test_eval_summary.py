"""``EvalSummary`` validation: percentiles, rates, counts and per-scenario rows."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from duplex.schemas.eval_summary import (
    SCHEMA_VERSION,
    EvalMetrics,
    EvalSummary,
    Percentiles,
    ScenarioResult,
    validate_summary,
)

VALID_SUMMARY = {
    "schema_version": "eval-summary.v1",
    "run_id": "p1-20261018-101500",
    "git_sha": "0123456789abcdef0123456789abcdef01234567",
    "engines": {"asr": "parakeet", "llm": "mlx", "tts": "kokoro"},
    "suite": "full",
    "seed": 1234,
    "sessions": [1, 4, 8],
    "n_scenarios": 40,
    "n_runs": 2,
    "repeat": 1,
    "load_avg": [3.2, 2.8, 2.5],
    "started_at": "2026-10-18T10:15:00-04:00",
    "duration_s": 1830.5,
    "metrics": {
        "v2v_ms": {"n": 320, "p50": 742.0, "p95": 1180.0, "p99": 1450.0},
        "bargein_ms": {"n": 44, "p50": 120.0, "p95": 210.0},
        "server_pause_ms": {"n": 44, "p50": 12.0, "p95": 31.0},
        "false_interruption_rate": 0.04,
        "missed_interruption_rate": 0.0,
        "false_pause_rate": 0.02,
        "self_interruption_rate": 0.0,
        "caller_wer": 0.032,
        "task_success_rate": 0.925,
        "disclosure_rate": 1.0,
        "guardrail_violations": 0,
        "session_leaks": 0,
        "stages_ms": {
            "endpoint": {"n": 320, "p50": 410.0, "p95": 620.0},
            "asr_final": {"n": 320, "p50": 130.0, "p95": 240.0},
            "eot_decision": {"n": 320, "p50": 215.0, "p95": 380.0},
            "llm_ttft": {"n": 320, "p50": 290.0, "p95": 410.0},
            "tts_first_audio": {"n": 320, "p50": 108.0, "p95": 160.0},
            "first_frame_out": {"n": 320, "p50": 6.0, "p95": 14.0},
        },
    },
    "per_scenario": [
        {
            "scenario_id": "booking_basic_tuesday",
            "family": "booking",
            "repeat": 0,
            "success": True,
            "guardrail_violations": 0,
            "disclosure_seen": True,
            "caller_wer": 0.0,
            "v2v_ms": {"n": 8, "p50": 730.0, "p95": 900.0},
            "bargein_ms": {"n": 1, "p50": 130.0},
            "sessions": {
                "n": 1,
                "completed": 1,
                "late_frame_rate": 0.0,
                "dropped_frame_rate": 0.0,
                "peak_rss_mb": 5230.0,
                "host_wait_p95_ms": 3.4,
            },
        },
        {
            "scenario_id": "interrupt_long_answer",
            "family": "interruption",
            "repeat": 0,
            "success": False,
            "failure_reason": "bookings_created != 0",
            "bargein_ms": {"n": 1, "p50": 480.0},
        },
    ],
}


def test_valid_summary_round_trips() -> None:
    summary = validate_summary(VALID_SUMMARY)
    assert summary.schema_version == SCHEMA_VERSION
    assert summary.metrics.v2v_ms is not None
    assert summary.metrics.v2v_ms.p95 == 1180.0
    assert summary.metrics.stages_ms is not None
    assert summary.metrics.stages_ms.llm_ttft is not None
    assert summary.metrics.stages_ms.llm_ttft.p50 == 290.0
    assert len(summary.per_scenario) == 2
    assert summary.per_scenario[0].sessions.peak_rss_mb == 5230.0
    dumped = summary.model_dump(mode="json")
    assert json.loads(json.dumps(dumped)) == dumped
    assert validate_summary(dumped) == summary


def test_minimal_summary_is_valid() -> None:
    summary = EvalSummary.model_validate(
        {
            "run_id": "ci-1",
            "git_sha": "a" * 40,
            "engines": {"asr": "fake", "llm": "recorded", "tts": "fake"},
            "suite": "ci",
            "n_scenarios": 12,
        }
    )
    assert summary.sessions == [1]
    assert summary.metrics.v2v_ms is None
    assert summary.per_scenario == []
    assert summary.engines.transport == "livekit"
    assert summary.engines.vad is None


def test_self_interruption_rate_is_optional_for_phase_1() -> None:
    metrics = EvalMetrics.model_validate({"v2v_ms": {"n": 0}})
    assert metrics.self_interruption_rate is None


def test_rates_must_be_probabilities() -> None:
    with pytest.raises(ValidationError):
        EvalMetrics.model_validate({"task_success_rate": 1.5})
    with pytest.raises(ValidationError):
        EvalMetrics.model_validate({"false_interruption_rate": -0.1})


def test_percentile_ordering_is_enforced() -> None:
    with pytest.raises(ValidationError):
        Percentiles.model_validate({"n": 1, "p50": 100.0, "p95": 80.0})
    with pytest.raises(ValidationError):
        Percentiles.model_validate({"n": 1, "p50": 100.0, "p99": 90.0})


def test_sessions_must_be_strictly_increasing() -> None:
    with pytest.raises(ValidationError):
        EvalSummary.model_validate(
            {
                "run_id": "x",
                "git_sha": "a",
                "engines": {"asr": "f", "llm": "f", "tts": "f"},
                "suite": "s",
                "n_scenarios": 1,
                "sessions": [4, 1],
            }
        )
    with pytest.raises(ValidationError):
        EvalSummary.model_validate(
            {
                "run_id": "x",
                "git_sha": "a",
                "engines": {"asr": "f", "llm": "f", "tts": "f"},
                "suite": "s",
                "n_scenarios": 1,
                "sessions": [1, 1],
            }
        )


def test_n_runs_must_match_per_scenario_length() -> None:
    with pytest.raises(ValidationError):
        EvalSummary.model_validate(
            {
                "run_id": "x",
                "git_sha": "a",
                "engines": {"asr": "f", "llm": "f", "tts": "f"},
                "suite": "s",
                "n_scenarios": 2,
                "n_runs": 5,
                "per_scenario": [{"scenario_id": "a", "family": "booking", "success": True}],
            }
        )


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(
            {
                "run_id": "x",
                "git_sha": "a",
                "engines": {"asr": "f", "llm": "f", "tts": "f"},
                "suite": "s",
                "n_scenarios": 1,
                "unknown": 1,
            },
            id="unknown-top-level-field",
        ),
        pytest.param(
            {"run_id": "x", "git_sha": "a", "suite": "s", "n_scenarios": 1},
            id="missing-engines",
        ),
        pytest.param(
            {
                "run_id": "x",
                "git_sha": "a",
                "engines": {"asr": "f", "llm": "f"},
                "suite": "s",
                "n_scenarios": 1,
            },
            id="engines-missing-tts",
        ),
        pytest.param(
            {
                "run_id": "x",
                "git_sha": "a",
                "engines": {"asr": "f", "llm": "f", "tts": "f"},
                "suite": "s",
                "n_scenarios": -1,
            },
            id="negative-scenario-count",
        ),
        pytest.param(
            {
                "run_id": "x",
                "git_sha": "a",
                "engines": {"asr": "f", "llm": "f", "tts": "f"},
                "suite": "s",
                "n_scenarios": 1,
                "sessions": [],
            },
            id="empty-sessions",
        ),
        pytest.param(
            {"schema_version": "eval-summary.v2", "run_id": "x"},
            id="wrong-schema-version",
        ),
    ],
)
def test_invalid_summaries_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        validate_summary(bad)


def test_stage_extras_allowed_but_typed_fields_checked() -> None:
    metrics = EvalMetrics.model_validate(
        {"stages_ms": {"llm_ttft": {"n": 1, "p50": 1.0}, "playback": {"n": 1}}}
    )
    assert metrics.stages_ms is not None
    assert metrics.stages_ms.model_extra == {"playback": {"n": 1}}
    with pytest.raises(ValidationError):
        EvalMetrics.model_validate({"stages_ms": {"llm_ttft": 5}})


def test_scenario_result_minimal_and_defaults() -> None:
    result = ScenarioResult.model_validate(
        {"scenario_id": "faq_hours", "family": "faq", "success": True}
    )
    assert result.repeat == 0
    assert result.guardrail_violations == 0
    assert result.sessions.n == 1
    assert result.sessions.completed == 1
    assert result.failure_reason is None
    with pytest.raises(ValidationError):
        ScenarioResult.model_validate(
            {"scenario_id": "x", "family": "faq", "success": True, "extra": 1}
        )


def test_a_settings_fingerprint_round_trips() -> None:
    fingerprint = "0123456789abcdef" * 4
    summary = validate_summary({**VALID_SUMMARY, "agent_config_sha256": fingerprint})
    assert summary.agent_config_sha256 == fingerprint
    assert json.loads(summary.model_dump_json())["agent_config_sha256"] == fingerprint


def test_a_summary_without_a_fingerprint_loads_as_none() -> None:
    assert validate_summary(VALID_SUMMARY).agent_config_sha256 is None
    assert validate_summary({**VALID_SUMMARY, "agent_config_sha256": None})


@pytest.mark.parametrize(
    "bad",
    ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 64 + "\n", 12],
)
def test_a_malformed_fingerprint_is_rejected(bad: object) -> None:
    with pytest.raises(ValidationError):
        validate_summary({**VALID_SUMMARY, "agent_config_sha256": bad})
