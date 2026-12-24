"""TurnTrace bookkeeping: trace-file shape, teardown and robustness edges.

The span and stage arithmetic lives in ``test_turn_spans.py``; this module
pins the file contract (location, masking, ordering, idempotent teardown) and
the behaviour the session relies on when a turn is cut short.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan

from duplex.agent.ports import Tracer
from duplex.core.clock import FakeClock
from duplex.core.config import Settings
from duplex.schemas.trace import TraceFile, validate_trace
from duplex.telemetry.otel import TracingHandle, setup_tracing
from duplex.telemetry.turn_trace import TurnTrace

MS = 1_000_000


def make(
    tmp_path: Path,
    *,
    session_id: str = "s-0001",
    engines: dict[str, str] | None = None,
    export: bool = True,
) -> tuple[TurnTrace, FakeClock, TracingHandle | None]:
    clock = FakeClock(start_ns=0)
    handle = setup_tracing(Settings(port_base=17_000), exporter="memory") if export else None
    trace = TurnTrace(
        session_id,
        clock,
        tracer_provider=handle,
        runs_dir=tmp_path / "runs",
        engines=engines,
    )
    return trace, clock, handle


def read_trace(tmp_path: Path, name: str = "s-0001") -> TraceFile:
    return validate_trace(json.loads((tmp_path / "runs" / name / "trace.v1.json").read_text()))


def attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def turn_id_of_span(span: ReadableSpan) -> int:
    value = attrs(span).get("turn_id", -1)
    assert isinstance(value, int)
    return value


def test_trace_file_path_and_session_id_with_a_separator(tmp_path: Path) -> None:
    trace, clock, handle = make(tmp_path, session_id="room/session-7")
    trace.begin_turn(0)
    clock.advance(100)
    trace.end_turn(0, interrupted=False)
    trace.close()

    path = tmp_path / "runs" / "room_session-7" / "trace.v1.json"
    assert path.is_file()
    assert read_trace(tmp_path, "room_session-7").session_id == "room/session-7"
    if handle is not None:
        handle.shutdown()


def test_turns_are_written_in_turn_id_order(tmp_path: Path) -> None:
    trace, clock, handle = make(tmp_path)
    trace.begin_turn(2, user_text="third")
    trace.begin_turn(0, user_text="first")
    trace.begin_turn(1, user_text="second")
    for turn_id in (2, 0, 1):
        trace.mark("speech_end", turn_id, 100 * MS)
        trace.mark("eot", turn_id, 200 * MS)
    clock.advance(300)
    for turn_id in (2, 0, 1):
        trace.end_turn(turn_id, interrupted=False)
    trace.close()

    turns = read_trace(tmp_path).turns
    assert [turn.turn_id for turn in turns] == [0, 1, 2]
    assert [turn.user_text for turn in turns] == ["first", "second", "third"]
    if handle is not None:
        handle.shutdown()


def test_close_finalises_an_open_turn_as_interrupted(tmp_path: Path) -> None:
    trace, clock, handle = make(tmp_path)
    trace.begin_turn(0, user_text="Book Tuesday at two.")
    trace.mark("speech_end", 0, 100 * MS)
    trace.mark("eot", 0, 250 * MS)
    trace.mark("asr_final", 0, 300 * MS)
    trace.tool_call(
        0,
        call_id="call-1",
        name="find_slots",
        args_masked='{"phone": "604-555-0142"}',
        start_ns=310 * MS,
        end_ns=350 * MS,
        ok=True,
    )
    clock.advance(400)
    trace.close(session_end_reason="error")

    trace_file = read_trace(tmp_path)
    assert trace_file.session_end_reason == "error"
    turn = trace_file.turns[0]
    assert turn.interrupted is True
    assert turn.agent_text_played == ""
    assert turn.tool_calls[0].args_json is not None
    assert "***-***-0142" in turn.tool_calls[0].args_json
    assert turn.tool_calls[0].t_ms == 40
    if handle is not None:
        handle.shutdown()


def test_close_is_idempotent_and_keeps_the_file(tmp_path: Path) -> None:
    trace, clock, handle = make(tmp_path)
    trace.begin_turn(0)
    trace.mark("speech_end", 0, 100 * MS)
    trace.mark("eot", 0, 200 * MS)
    clock.advance(300)
    trace.end_turn(0, interrupted=False, agent_text_played="ok")
    trace.close(session_end_reason="caller_hangup")
    first = (tmp_path / "runs" / "s-0001" / "trace.v1.json").read_text()

    trace.close(session_end_reason="different")
    assert (tmp_path / "runs" / "s-0001" / "trace.v1.json").read_text() == first
    assert read_trace(tmp_path).session_end_reason == "caller_hangup"
    if handle is not None:
        handle.shutdown()


def test_tool_call_end_before_start_is_clamped(tmp_path: Path) -> None:
    trace, clock, handle = make(tmp_path)
    trace.begin_turn(0)
    trace.tool_call(
        0,
        call_id="call-1",
        name="find_slots",
        args_masked="{}",
        start_ns=500 * MS,
        end_ns=400 * MS,
        ok=True,
    )
    trace.mark("speech_end", 0, 100 * MS)
    trace.mark("eot", 0, 200 * MS)
    clock.advance(600)
    trace.end_turn(0, interrupted=False)
    trace.close()

    call = read_trace(tmp_path).turns[0].tool_calls[0]
    assert call.t_ms == 0
    if handle is not None:
        handle.shutdown()


def test_missing_provider_still_writes_the_trace_file(tmp_path: Path) -> None:
    trace, clock, _ = make(tmp_path, export=False)
    trace.begin_turn(0, user_text="Hello")
    trace.mark("speech_end", 0, 100 * MS)
    trace.mark("eot", 0, 200 * MS)
    clock.advance(300)
    metrics = trace.end_turn(0, interrupted=False)
    trace.close()

    assert metrics is not None
    assert metrics.stages_ms["endpoint"] == 100.0
    assert read_trace(tmp_path).turns[0].user_text == "Hello"


def test_turn_engines_override_only_affects_that_turn(tmp_path: Path) -> None:
    trace, clock, handle = make(tmp_path, engines={"asr": "parakeet", "llm": "mlx"})
    trace.begin_turn(0, engines={"asr": "whisper", "llm": "recorded"})
    trace.mark("speech_end", 0, 100 * MS)
    trace.mark("eot", 0, 200 * MS)
    clock.advance(250)
    trace.end_turn(0, interrupted=False)
    trace.begin_turn(1)
    trace.mark("speech_end", 1, 300 * MS)
    trace.mark("eot", 1, 400 * MS)
    clock.advance(500)
    trace.end_turn(1, interrupted=False)
    trace.close()

    trace_file = read_trace(tmp_path)
    assert trace_file.engines == {"asr": "parakeet", "llm": "mlx"}
    if handle is not None:
        spans = handle.memory_exporter.get_finished_spans()
        roots = [span for span in spans if span.name == "turn"]
        roots.sort(key=lambda span: turn_id_of_span(span))
        assert attrs(roots[0])["engine.asr"] == "whisper"
        assert attrs(roots[1])["engine.asr"] == "parakeet"


def test_mark_before_begin_turn_creates_the_turn(tmp_path: Path) -> None:
    trace, clock, handle = make(tmp_path)
    trace.mark("speech_end", 3, 100 * MS)
    trace.mark("eot", 3, 200 * MS)
    clock.advance(250)
    metrics = trace.end_turn(3, interrupted=False, agent_text_played="hi")
    trace.close()

    assert metrics is not None
    assert metrics.turn_id == 3
    assert read_trace(tmp_path).turns[0].turn_id == 3
    if handle is not None:
        handle.shutdown()


def test_turn_with_no_marks_has_no_stages(tmp_path: Path) -> None:
    trace, clock, handle = make(tmp_path)
    trace.begin_turn(0, user_text="silence")
    clock.advance(100)
    metrics = trace.end_turn(0, interrupted=True)
    trace.close()

    assert metrics is not None
    assert metrics.stages_ms == {}
    assert metrics.v2v_server_ms is None
    turn = read_trace(tmp_path).turns[0]
    assert turn.t.llm_first_token is None
    assert turn.interrupted is True
    if handle is not None:
        handle.shutdown()


def test_trace_file_is_written_deterministically(tmp_path: Path) -> None:
    def write(path: Path) -> str:
        trace, clock, _ = make(path, export=False)
        trace.begin_turn(0, user_text="a phone 604-555-0142")
        trace.mark("speech_end", 0, 100 * MS)
        trace.mark("eot", 0, 200 * MS)
        trace.mark("asr_final", 0, 250 * MS)
        clock.advance(300)
        trace.end_turn(0, interrupted=False, agent_text_played="[name]")
        trace.close(session_end_reason="max_turns")
        return (path / "runs" / "s-0001" / "trace.v1.json").read_text()

    first = write(tmp_path / "one")
    second = write(tmp_path / "two")
    assert first == second
    assert "604-555-0142" not in first
    assert "***-***-0142" in first


def _as_tracer(tracer: Tracer) -> Tracer:
    """The mypy conformance assignment for the extended session port."""
    return tracer


def test_turn_trace_conforms_to_the_extended_tracer_port(tmp_path: Path) -> None:
    trace, _, _ = make(tmp_path, export=False)
    assert _as_tracer(trace) is trace


def test_without_words_only_timings_and_tool_results_are_left(tmp_path: Path) -> None:
    clock = FakeClock(start_ns=0)
    handle = setup_tracing(Settings(port_base=17_000), exporter="memory")
    trace = TurnTrace(
        "s-0001", clock, tracer_provider=handle, runs_dir=tmp_path / "runs", keep_words=False
    )
    trace.begin_turn(1, user_text="My name is Dana Whitfield")
    trace.mark("speech_end", 1)
    clock.advance(300)
    trace.mark("eot", 1)
    trace.tool_call(
        1,
        call_id="c1",
        name="propose_booking",
        args_masked='{"reason": "Whitfield family"}',
        start_ns=0,
        end_ns=20 * MS,
        ok=False,
        error="no slot for Whitfield",
    )
    trace.end_turn(1, interrupted=False, agent_text_played="Hello Dana")
    trace.close(session_end_reason="user_hangup")

    text = (tmp_path / "runs" / "s-0001" / "trace.v1.json").read_text()
    spans = [
        {"span": span.name, **attrs(span)} for span in handle.memory_exporter.get_finished_spans()
    ]
    for words in ("Dana", "Whitfield"):
        assert words not in text
        assert words not in repr(spans)
    [turn] = read_trace(tmp_path).turns
    assert (turn.user_text, turn.agent_text_played) == ("", "")
    [call] = turn.tool_calls
    assert (call.name, call.ok, call.t_ms, call.args_json) == ("propose_booking", False, 20, None)
    assert turn.t.eot == 300 * MS
    assert "tool.call" in [span["span"] for span in spans]
