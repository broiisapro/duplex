"""Summary computation and markdown report tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from duplex.schemas.eval_summary import EvalSummary
from duplex.schemas.scenario import Scenario
from duplex_eval.records import CallRecord, InjectedUtterance, ReceivedFrame, RunMeta
from duplex_eval.report import compute_summary, load_summary, render_markdown, write_run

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
    meta = _meta()
    meta.sessions = [4, 8]

    summary = compute_summary(
        records,
        meta,
        _scenarios(),
        levels={"sess-1": 4, "sess-2": 4, "sess-3": 8},
    )

    assert [result.level for result in summary.per_scenario] == [4, 4, 8]
    assert [result.sessions.n for result in summary.per_scenario] == [4, 4, 8]
    assert [result.sessions.completed for result in summary.per_scenario] == [4, 4, 8]
    assert summary.sessions == [4, 8]


def test_a_record_level_wins_over_the_transitional_mapping() -> None:
    records = _records()
    for record in records:
        record.level = 8
    meta = _meta()
    meta.sessions = [4, 8]

    summary = compute_summary(
        records,
        meta,
        _scenarios(),
        levels={"sess-1": 4, "sess-2": 4},
    )

    assert [result.level for result in summary.per_scenario] == [8, 8]
