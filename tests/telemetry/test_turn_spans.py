"""The span tree and stage waterfall of a scripted turn (PRD FR-1.25).

The exact numbers are asserted, not ranges: marks are injected on a
``FakeClock`` and the stage definitions in interfaces.md section 1 are pure
arithmetic.  The trace file is checked against the same data the
``turn.metrics`` event would carry, so the two measurement paths cannot drift.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan

from duplex.core.clock import FakeClock
from duplex.core.config import Settings
from duplex.core.events import StagesMs, TurnMetricsEvent
from duplex.schemas.trace import TraceFile, validate_trace
from duplex.telemetry.otel import TracingHandle, setup_tracing
from duplex.telemetry.turn_trace import STAGE_ORDER, TurnMetricsData, TurnTrace

MS = 1_000_000
SESSION_ID = "s-0001"

ENGINES = {
    "vad": "silero",
    "eot": "smart-turn-v3.2",
    "asr": "parakeet",
    "llm": "mlx:qwen3-4b",
    "tts": "kokoro",
}


def make_trace(
    tmp_path: Path,
    *,
    session_id: str = SESSION_ID,
    engines: dict[str, str] | None = ENGINES,
) -> tuple[TurnTrace, FakeClock, TracingHandle]:
    clock = FakeClock(start_ns=0)
    handle = setup_tracing(Settings(port_base=17_000), exporter="memory")
    trace = TurnTrace(
        session_id,
        clock,
        tracer_provider=handle,
        runs_dir=tmp_path / "runs",
        engines=engines,
    )
    return trace, clock, handle


def span_by_name(spans: Sequence[ReadableSpan], name: str) -> ReadableSpan:
    matches = [span for span in spans if span.name == name]
    assert len(matches) == 1, f"expected exactly one {name!r} span, got {len(matches)}"
    return matches[0]


def attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def start_ns(span: ReadableSpan) -> int:
    value = span.start_time
    assert value is not None
    return value


def end_ns(span: ReadableSpan) -> int:
    value = span.end_time
    assert value is not None
    return value


def test_completed_turn_has_exact_stage_waterfall(tmp_path: Path) -> None:
    trace, clock, handle = make_trace(tmp_path)
    trace.begin_turn(0, user_text="I'd like to book Tuesday at two.")

    marks = {
        "speech_start": 100,
        "speech_end": 1_000,
        "eot_detector_start": 1_200,
        "eot_detector_end": 1_250,
        "eot": 1_250,
        "asr_final": 1_300,
        "llm_first_token": 1_900,
        "tts_first_audio": 2_300,
        "first_frame_out": 2_305,
        "llm_done": 2_900,
        "playback_done": 3_500,
    }
    for name, value in marks.items():
        trace.mark(name, 0, value * MS)

    clock.advance(3_500)
    metrics = trace.end_turn(
        0, interrupted=False, agent_text_played="Tuesday at two works. Shall I book it?"
    )

    assert isinstance(metrics, TurnMetricsData)
    assert metrics.turn_id == 0
    assert metrics.interrupted is False
    assert metrics.stages_ms == {
        "endpoint": 250.0,
        "eot_decision": 50.0,
        "asr_final": 50.0,
        "llm_ttft": 600.0,
        "tts_first_audio": 400.0,
        "first_frame_out": 5.0,
    }
    assert metrics.v2v_server_ms == 1_305.0
    # The waterfall is self-consistent: the five summed stages equal v2v_server.
    summed = sum(metrics.stages_ms[name] for name in STAGE_ORDER if name != "eot_decision")
    assert summed == metrics.v2v_server_ms
    handle.shutdown()


def test_span_tree_shape_parentage_and_order(tmp_path: Path) -> None:
    trace, clock, handle = make_trace(tmp_path)
    trace.begin_turn(0, user_text="I'd like to book Tuesday at two.")
    marks = {
        "speech_start": 100,
        "speech_end": 1_000,
        "eot_detector_start": 1_200,
        "eot_detector_end": 1_250,
        "eot": 1_250,
        "asr_final": 1_300,
        "llm_first_token": 1_900,
        "tts_first_audio": 2_300,
        "first_frame_out": 2_305,
        "llm_done": 2_900,
        "playback_done": 3_500,
    }
    for name, value in marks.items():
        trace.mark(name, 0, value * MS)
    trace.tool_call(
        0,
        call_id="call-1",
        name="propose_booking",
        args_masked='{"caller_name": "Jane Doe", "phone": "604-555-0142"}',
        start_ns=1_950 * MS,
        end_ns=2_000 * MS,
        ok=True,
    )
    clock.advance(3_500)
    trace.end_turn(0, interrupted=False, agent_text_played="Booked.")
    trace.close(session_end_reason="caller_hangup")

    spans = handle.memory_exporter.get_finished_spans()
    names = [span.name for span in spans]
    assert sorted(names) == sorted(
        [
            "turn",
            "vad.endpoint",
            "turn.eot",
            "asr.final",
            "llm.ttft",
            "llm.generate",
            "tts.first_audio",
            "playback.first_frame",
            "tool.call",
        ]
    )

    root = span_by_name(spans, "turn")
    root_attrs = attrs(root)
    assert root.parent is None
    assert root_attrs["session_id"] == SESSION_ID
    assert root_attrs["turn_id"] == 0
    assert root_attrs["interrupted"] is False
    assert "asr=parakeet" in str(root_attrs["engines"])
    assert root_attrs["engine.llm"] == "mlx:qwen3-4b"

    children = [span for span in spans if span.name != "turn"]
    for child in children:
        assert child.parent is not None
        assert child.parent.span_id == root.context.span_id

    # Monotonic ordering: every span ends at or after it starts, children sit
    # inside the root, and the pipeline spans follow the mark order.
    for span in spans:
        assert start_ns(span) <= end_ns(span)
    epoch = start_ns(root)
    assert end_ns(root) == epoch + 3_500 * MS
    pipeline = [
        "vad.endpoint",
        "asr.final",
        "llm.ttft",
        "tts.first_audio",
        "playback.first_frame",
    ]
    starts = [start_ns(span_by_name(spans, name)) for name in pipeline]
    assert starts == sorted(starts)
    assert start_ns(span_by_name(spans, "vad.endpoint")) == epoch + 1_000 * MS
    assert end_ns(span_by_name(spans, "playback.first_frame")) == epoch + 2_305 * MS
    handle.shutdown()


def test_tool_span_carries_masked_arguments(tmp_path: Path) -> None:
    trace, clock, handle = make_trace(tmp_path)
    trace.begin_turn(0, user_text="Book it for Jane Doe.")
    trace.mark("speech_end", 0, 100 * MS)
    trace.mark("eot", 0, 200 * MS)
    trace.tool_call(
        0,
        call_id="call-9",
        name="propose_booking",
        args_masked='{"caller_name": "Jane Doe", "phone": "604-555-0142", "service": "initial"}',
        start_ns=250 * MS,
        end_ns=300 * MS,
        ok=False,
        error="caller_name=Jane Doe was rejected for 604-555-0142",
    )
    clock.advance(400)
    trace.end_turn(0, interrupted=False)
    trace.close()

    spans = handle.memory_exporter.get_finished_spans()
    tool = span_by_name(spans, "tool.call")
    tool_attrs = attrs(tool)
    assert tool_attrs["call_id"] == "call-9"
    assert tool_attrs["name"] == "propose_booking"
    assert tool_attrs["ok"] is False
    assert "***-***-0142" in str(tool_attrs["args_masked"])
    assert "[name]" in str(tool_attrs["args_masked"])
    rendered = json.dumps(tool_attrs)
    assert "604-555-0142" not in rendered
    assert "Jane Doe" not in rendered
    error_text = str(tool_attrs["error"])
    assert "604-555-0142" not in error_text
    assert "Jane Doe" not in error_text
    assert "[name]" in error_text
    epoch = start_ns(span_by_name(spans, "turn"))
    assert start_ns(tool) == epoch + 250 * MS
    assert end_ns(tool) == epoch + 300 * MS
    handle.shutdown()


def test_interrupted_turn_has_bargein_spans_and_flag(tmp_path: Path) -> None:
    trace, clock, handle = make_trace(tmp_path)
    trace.begin_turn(0, user_text="Wait, actually—")
    for name, value in {
        "speech_start": 100,
        "speech_end": 500,
        "eot": 700,
        "asr_final": 750,
        "llm_first_token": 1_200,
        "tts_first_audio": 1_500,
        "first_frame_out": 1_505,
        "bargein.speech_start": 1_800,
        "bargein.pause": 1_812,
        "bargein.cancel": 2_020,
    }.items():
        trace.mark(name, 0, value * MS)
    clock.advance(2_100)
    metrics = trace.end_turn(0, interrupted=True, agent_text_played="I can help with that —")
    trace.close(session_end_reason="caller_hangup")

    assert metrics is not None
    assert metrics.interrupted is True
    assert metrics.server_pause_ms == 12.0
    spans = handle.memory_exporter.get_finished_spans()
    names = {span.name for span in spans}
    assert {"bargein.pause", "bargein.cancel"} <= names
    root = span_by_name(spans, "turn")
    assert attrs(root)["interrupted"] is True
    pause = span_by_name(spans, "bargein.pause")
    cancel = span_by_name(spans, "bargein.cancel")
    epoch = start_ns(root)
    assert start_ns(pause) == end_ns(pause) == epoch + 1_812 * MS
    assert start_ns(cancel) == epoch + 2_020 * MS
    assert start_ns(pause) < start_ns(cancel)

    trace_file = validate_trace(json.loads(_trace_path(tmp_path).read_text()))
    turn = trace_file.turns[0]
    assert turn.interrupted is True
    assert turn.agent_text_played.endswith("—")
    handle.shutdown()


def test_partial_turn_omits_missing_stages(tmp_path: Path) -> None:
    trace, clock, handle = make_trace(tmp_path)
    trace.begin_turn(0, user_text="Hello?")
    trace.mark("speech_end", 0, 500 * MS)
    trace.mark("eot", 0, 900 * MS)
    trace.mark("asr_final", 0, 950 * MS)
    clock.advance(1_000)
    metrics = trace.end_turn(0, interrupted=False)
    trace.close()

    assert metrics is not None
    assert metrics.stages_ms == {"endpoint": 400.0, "eot_decision": 0.0, "asr_final": 50.0}
    assert metrics.v2v_server_ms is None
    assert metrics.server_pause_ms is None
    names = {span.name for span in handle.memory_exporter.get_finished_spans()}
    assert names == {"turn", "vad.endpoint", "turn.eot", "asr.final"}
    trace_file = validate_trace(json.loads(_trace_path(tmp_path).read_text()))
    assert trace_file.turns[0].t.llm_first_token is None
    handle.shutdown()


def test_partial_waterfall_serialises_as_a_partial_turn_metrics_event(tmp_path: Path) -> None:
    """The tracer's partial waterfall is exactly what the event can carry (K44)."""
    trace, clock, handle = make_trace(tmp_path)
    trace.begin_turn(0, user_text="Hello?")
    trace.mark("speech_end", 0, 500 * MS)
    trace.mark("eot", 0, 900 * MS)
    trace.mark("asr_final", 0, 950 * MS)
    clock.advance(1_000)
    data = trace.end_turn(0, interrupted=True)
    trace.close(session_end_reason="bargein")
    handle.shutdown()

    assert data is not None
    assert data.v2v_server_ms is None
    event = TurnMetricsEvent(
        session_id=SESSION_ID,
        seq=1,
        turn_id=data.turn_id,
        interrupted=data.interrupted,
        stages_ms=StagesMs(**data.stages_ms),
    )
    raw = json.loads(event.model_dump_json())
    assert raw["stages_ms"] == {"endpoint": 400.0, "eot_decision": 0.0, "asr_final": 50.0}
    assert "v2v_server_ms" not in raw
    assert "server_pause_ms" not in raw
    assert raw["interrupted"] is True


def test_out_of_order_marks_never_produce_negative_stages(tmp_path: Path) -> None:
    trace, clock, handle = make_trace(tmp_path)
    trace.begin_turn(0)
    for name, value in {
        "speech_end": 1_000,
        "eot": 1_200,
        "asr_final": 1_100,
        "llm_first_token": 1_300,
        "tts_first_audio": 1_200,
        "first_frame_out": 1_100,
    }.items():
        trace.mark(name, 0, value * MS)
    clock.advance(1_400)
    metrics = trace.end_turn(0, interrupted=False)
    trace.close()

    assert metrics is not None
    assert all(value >= 0 for value in metrics.stages_ms.values())
    assert metrics.stages_ms["asr_final"] == 0.0
    assert metrics.stages_ms["tts_first_audio"] == 0.0
    assert metrics.stages_ms["first_frame_out"] == 0.0
    assert metrics.v2v_server_ms == 100.0
    # The written trace still satisfies the frozen schema's ordering rule.
    trace_file = validate_trace(json.loads(_trace_path(tmp_path).read_text()))
    assert trace_file.turns[0].t.speech_end is not None
    handle.shutdown()


def test_trace_file_stage_numbers_equal_turn_metrics(tmp_path: Path) -> None:
    trace, clock, handle = make_trace(tmp_path)
    trace.begin_turn(0, user_text="Book Tuesday at two. Email jane@example.com.")
    for name, value in {
        "speech_end": 1_000,
        "eot": 1_260,
        "eot_detector_start": 1_210,
        "eot_detector_end": 1_255,
        "asr_final": 1_310,
        "llm_first_token": 1_950,
        "tts_first_audio": 2_400,
        "first_frame_out": 2_410,
        "playback_done": 4_000,
    }.items():
        trace.mark(name, 0, value * MS)
    clock.advance(4_000)
    metrics = trace.end_turn(
        0,
        interrupted=False,
        agent_text_played="Tuesday at two, booked for Jane Doe — jane@example.com.",
    )
    trace.close(session_end_reason="agent_end_call")

    trace_file = validate_trace(json.loads(_trace_path(tmp_path).read_text()))
    assert isinstance(trace_file, TraceFile)
    turn = trace_file.turns[0]
    assert turn.turn_id == 0
    assert turn.user_text == "Book Tuesday at two. Email [email]."
    assert "[email]" in turn.agent_text_played
    assert turn.interrupted is False
    assert trace_file.session_end_reason == "agent_end_call"
    assert trace_file.engines == ENGINES

    marks = turn.t
    assert marks.speech_end == 1_000 * MS
    assert marks.eot == 1_260 * MS
    assert marks.asr_final == 1_310 * MS
    assert marks.llm_first_token == 1_950 * MS
    assert marks.tts_first_audio == 2_400 * MS
    assert marks.first_frame_out == 2_410 * MS
    assert marks.model_extra == {
        "eot_detector_start": 1_210 * MS,
        "eot_detector_end": 1_255 * MS,
        "playback_done": 4_000 * MS,
    }

    assert metrics is not None
    extra = marks.model_extra or {}
    from_file = {
        "endpoint": (marks.eot - marks.speech_end) / MS,
        "eot_decision": (extra["eot_detector_end"] - extra["eot_detector_start"]) / MS,
        "asr_final": (marks.asr_final - marks.eot) / MS,
        "llm_ttft": (marks.llm_first_token - marks.asr_final) / MS,
        "tts_first_audio": (marks.tts_first_audio - marks.llm_first_token) / MS,
        "first_frame_out": (marks.first_frame_out - marks.tts_first_audio) / MS,
    }
    assert from_file == metrics.stages_ms
    assert metrics.v2v_server_ms == (marks.first_frame_out - marks.speech_end) / MS
    handle.shutdown()


def test_mark_without_a_timestamp_uses_the_session_clock(tmp_path: Path) -> None:
    trace, clock, handle = make_trace(tmp_path)
    trace.begin_turn(0)
    clock.advance(250)
    trace.mark("speech_end", 0)
    clock.advance(500)
    trace.mark("eot", 0)
    clock.advance(600)
    metrics = trace.end_turn(0, interrupted=False)
    trace.close()
    assert metrics is not None
    assert metrics.stages_ms["endpoint"] == pytest.approx(500.0)
    handle.shutdown()


def test_metrics_are_absent_after_close(tmp_path: Path) -> None:
    trace, clock, handle = make_trace(tmp_path)
    trace.begin_turn(0)
    trace.mark("speech_end", 0, 100)
    clock.advance(200)
    assert trace.end_turn(0, interrupted=False) is not None
    assert trace.end_turn(0, interrupted=False) is None
    trace.close()
    assert trace.end_turn(0, interrupted=False) is None
    trace.begin_turn(1)
    trace.mark("speech_end", 1, 100)
    assert trace.end_turn(1, interrupted=False) is None
    handle.shutdown()


def _trace_path(tmp_path: Path, session_id: str = SESSION_ID) -> Path:
    return tmp_path / "runs" / session_id / "trace.v1.json"


def test_a_session_id_that_looks_like_a_phone_number_is_exported_unchanged(tmp_path: Path) -> None:
    """Session ids are random hex; about 1 in 120 has ten digits in a row.

    Masking one makes its spans impossible to find by id. The caller's own
    text on the same turn still goes through the masking.
    """
    session_id = "2080228599a0"
    trace, _clock, handle = make_trace(tmp_path, session_id=session_id)
    trace.begin_turn(0)
    trace.tool_call(
        0,
        call_id="call-1",
        name="propose_booking",
        args_masked='{"phone": "604-555-0142"}',
        start_ns=1 * MS,
        end_ns=2 * MS,
        ok=True,
    )
    trace.end_turn(0, interrupted=False)
    trace.close()

    spans = handle.memory_exporter.get_finished_spans()
    assert attrs(span_by_name(spans, "turn"))["session_id"] == session_id
    assert attrs(span_by_name(spans, "tool.call"))["args_masked"] == '{"phone": "***-***-0142"}'
