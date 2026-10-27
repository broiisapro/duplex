"""The session's tracer instrumentation (interfaces.md §1).

A recording fake tracer captures every call the session makes: one
``begin_turn`` per agent turn (disclosure included), the endpointing marks with
the endpointer's own times, the streaming marks, one ``tool_call`` per call
with masked arguments, ``end_turn`` with what was played, and ``close`` with
the session-end reason. The ``turn.metrics`` data-channel event is asserted
against the fake tracer's returned waterfall.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from duplex.agent.config import SessionConfig
from duplex.agent.ports import Tracer, TurnMetricsData
from duplex.agent.session import AgentSession
from duplex.core.types import Done, TextDelta, ToolCallEvent
from duplex.telemetry.turn_trace import TurnTrace
from duplex.testing.fakes import FakeToolBackend
from duplex.tools.policy import ToolPolicy

DEFAULT_STAGES = {
    "endpoint": 210.0,
    "asr_final": 40.0,
    "eot_decision": 12.0,
    "llm_ttft": 505.0,
    "tts_first_audio": 420.0,
    "first_frame_out": 25.0,
}
ENGINES = {
    "vad": "silero",
    "eot": "smart-turn-v3.2",
    "asr": "fake",
    "llm": "scripted",
    "tts": "fake",
}


@dataclass(frozen=True)
class ToolCallRecord:
    """One recorded ``tool_call`` call."""

    turn_id: int
    call_id: str
    name: str
    args_masked: str
    start_ns: int
    end_ns: int
    ok: bool
    error: str | None


class RecordingTracer:
    """A ``Tracer`` double that records every call for assertions."""

    def __init__(
        self,
        *,
        stages: Mapping[str, float] | None = None,
        v2v_server_ms: float | None = 1200.0,
        server_pause_ms: float | None = None,
        emit_metrics: bool = True,
    ) -> None:
        self.begins: list[tuple[int, str, dict[str, str]]] = []
        self.marks: list[tuple[str, int, int | None]] = []
        self.tool_calls: list[ToolCallRecord] = []
        self.ends: list[tuple[int, bool, str]] = []
        self.closed: list[str | None] = []
        self._stages = dict(DEFAULT_STAGES if stages is None else stages)
        self._v2v = v2v_server_ms
        self._server_pause_ms = server_pause_ms
        self._emit_metrics = emit_metrics

    def begin_turn(
        self,
        turn_id: int,
        *,
        user_text: str = "",
        engines: Mapping[str, str] | None = None,
    ) -> None:
        self.begins.append((turn_id, user_text, dict(engines or {})))

    def mark(self, name: str, turn_id: int, t_ns: int | None = None) -> None:
        self.marks.append((name, turn_id, t_ns))

    def tool_call(
        self,
        turn_id: int,
        *,
        call_id: str,
        name: str,
        args_masked: str,
        start_ns: int,
        end_ns: int,
        ok: bool,
        error: str | None = None,
    ) -> None:
        self.tool_calls.append(
            ToolCallRecord(turn_id, call_id, name, args_masked, start_ns, end_ns, ok, error)
        )

    def end_turn(
        self, turn_id: int, *, interrupted: bool, agent_text_played: str
    ) -> TurnMetricsData | None:
        self.ends.append((turn_id, interrupted, agent_text_played))
        if not self._emit_metrics:
            return None
        return TurnMetricsData(
            turn_id=turn_id,
            interrupted=interrupted,
            stages_ms=dict(self._stages),
            v2v_server_ms=self._v2v,
            server_pause_ms=self._server_pause_ms,
        )

    def close(self, *, session_end_reason: str | None = None) -> None:
        self.closed.append(session_end_reason)

    def names_for(self, turn_id: int) -> list[str]:
        return [name for name, tid, _ in self.marks if tid == turn_id]

    def times_for(self, turn_id: int) -> dict[str, int]:
        return {
            name: int(t_ns) for name, tid, t_ns in self.marks if tid == turn_id and t_ns is not None
        }


def install_tracer(harness: Any, tracer: Tracer) -> AgentSession:
    """Replace a harness's session with an identical one carrying ``tracer``.

    ``make_harness`` builds every collaborator and drives the clock; only the
    tracer differs, so the session is rebuilt around the same objects instead
    of duplicating the harness (``tests/agent/conftest.py`` is shared by every
    agent test).
    """
    session = AgentSession(
        harness.transport,
        harness.vad,
        harness.endpointer,
        harness.asr,
        harness.llm,
        harness.tts,
        harness.tools,
        harness.policy,
        harness.clock,
        SessionConfig(today_iso="2026-10-20", session_id="test-session"),
        tracer,
        on_recording_changed=harness.recording_changes.append,
        engines=ENGINES,
    )
    harness.session = session
    return session


async def finish_disclosure(harness: Any) -> None:
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")


async def run_one_turn(harness: Any) -> None:
    await harness.speak_then_silence(3, 20)
    await harness.run_until(
        lambda: harness.session.turns_committed == 1 and harness.session.state == "listening",
        max_steps=800,
    )


async def test_a_normal_turn_produces_every_mark_in_order(
    make_harness: Callable[..., Any],
) -> None:
    tracer = RecordingTracer()
    harness = make_harness(
        transcripts=["hello there"],
        scripts=[[TextDelta("Hi there. How can I help?"), Done({}, "stop")]],
    )
    install_tracer(harness, tracer)
    await finish_disclosure(harness)
    await run_one_turn(harness)

    assert tracer.begins[0] == (0, "", ENGINES)
    assert tracer.begins[1] == (1, "hello there", ENGINES)
    assert tracer.names_for(1)[:5] == [
        "speech_start",
        "speech_end",
        "eot",
        "eot_detector_start",
        "eot_detector_end",
    ]
    assert set(tracer.names_for(1)) == {
        "speech_start",
        "speech_end",
        "eot",
        "eot_detector_start",
        "eot_detector_end",
        "asr_final",
        "llm_first_token",
        "llm_done",
        "tts_first_audio",
        "first_frame_out",
        "playback_done",
    }
    times = tracer.times_for(1)
    assert times["speech_start"] <= times["speech_end"]
    assert times["speech_end"] + 200_000_000 <= times["eot"]
    assert times["eot_detector_start"] == times["eot"]
    assert times["eot_detector_end"] == times["eot"]
    assert times["asr_final"] >= times["eot"]
    assert times["llm_first_token"] >= times["asr_final"]
    assert times["llm_done"] >= times["llm_first_token"]
    assert times["tts_first_audio"] >= times["llm_first_token"]
    assert times["first_frame_out"] >= times["tts_first_audio"]
    assert times["playback_done"] >= times["first_frame_out"]

    assert tracer.ends[0][0] == 0
    assert tracer.ends[0][2] == harness.events_of("agent.text")[0].text
    turn_end = tracer.ends[-1]
    assert turn_end[0] == 1
    assert turn_end[1] is False
    assert turn_end[2] == "Hi there. How can I help?"

    await harness.close()
    assert tracer.closed == ["test"]


async def test_turn_metrics_event_carries_the_tracers_waterfall(
    make_harness: Callable[..., Any],
) -> None:
    tracer = RecordingTracer()
    harness = make_harness(
        transcripts=["hello there"],
        scripts=[[TextDelta("Hi there."), Done({}, "stop")]],
    )
    install_tracer(harness, tracer)
    await finish_disclosure(harness)
    await run_one_turn(harness)

    events = harness.events_of("turn.metrics")
    assert [event.turn_id for event in events] == [0, 1]
    response = events[-1]
    assert response.interrupted is False
    assert response.v2v_server_ms == 1200.0
    assert response.stages_ms.endpoint == DEFAULT_STAGES["endpoint"]
    assert response.stages_ms.eot_decision == DEFAULT_STAGES["eot_decision"]
    assert response.stages_ms.llm_ttft == DEFAULT_STAGES["llm_ttft"]
    await harness.close()


async def test_no_metrics_event_when_the_tracer_returns_none(
    make_harness: Callable[..., Any],
) -> None:
    tracer = RecordingTracer(emit_metrics=False)
    harness = make_harness(
        transcripts=["hello there"],
        scripts=[[TextDelta("Hi there."), Done({}, "stop")]],
    )
    install_tracer(harness, tracer)
    await finish_disclosure(harness)
    await run_one_turn(harness)

    assert harness.events_of("turn.metrics") == []
    assert [entry[0] for entry in tracer.ends] == [0, 1]
    await harness.close()


async def test_a_partial_waterfall_is_emitted_for_every_turn(
    make_harness: Callable[..., Any],
) -> None:
    """An interrupted or audio-less turn still reports (K44): no invented stages."""
    tracer = RecordingTracer(stages={}, v2v_server_ms=None)
    harness = make_harness(
        transcripts=["hello there"],
        scripts=[[TextDelta("Hi there."), Done({}, "stop")]],
    )
    install_tracer(harness, tracer)
    await finish_disclosure(harness)
    await run_one_turn(harness)

    events = harness.events_of("turn.metrics")
    assert [event.turn_id for event in events] == [0, 1]
    for event in events:
        raw = json.loads(event.model_dump_json())
        assert raw["stages_ms"] == {}
        assert "v2v_server_ms" not in raw
        assert "server_pause_ms" not in raw
    await harness.close()


async def test_an_interrupted_turn_marks_pause_and_cancel(
    make_harness: Callable[..., Any],
) -> None:
    long_response = " ".join(["word"] * 80)
    tracer = RecordingTracer(server_pause_ms=42.0)
    harness = make_harness(
        transcripts=["hello", "what about tuesday"],
        scripts=[
            [TextDelta(long_response), Done({}, "stop")],
            [TextDelta("Second answer."), Done({}, "stop")],
        ],
        tts_frame_delay_ms=5.0,
    )
    install_tracer(harness, tracer)
    await finish_disclosure(harness)
    await harness.speak_then_silence(3, 0)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    await harness.run_until(
        lambda: (
            bool(harness.playback.stats(1))
            and harness.playback.stats(1)[0].played_samples >= 480 * 8
        )
    )

    harness.inject_speech()
    await harness.pump()
    for _ in range(20):
        harness.inject_speech()
        await harness.pump()
    await harness.run_until(lambda: harness.session.bargeins_confirmed == 1, max_steps=40)
    await harness.run_until(
        lambda: harness.session.turn_task is None or harness.session.turn_task.done(),
        max_steps=20,
    )

    names = tracer.names_for(1)
    assert "bargein.pause" in names
    assert "bargein.speech_start" in names
    assert "bargein.cancel" in names
    times = tracer.times_for(1)
    assert times["bargein.speech_start"] <= times["bargein.pause"] <= times["bargein.cancel"]
    ends = [entry for entry in tracer.ends if entry[0] == 1]
    assert ends
    assert ends[0][1] is True
    assert ends[0][2]
    assert ends[0][2] != long_response  # the played prefix only
    metrics = [event for event in harness.events_of("turn.metrics") if event.turn_id == 1]
    assert metrics
    assert metrics[0].interrupted is True
    assert metrics[0].server_pause_ms == 42.0
    await harness.close()


async def test_the_real_tracer_turns_the_bargein_marks_into_server_pause_ms(
    make_harness: Callable[..., Any], tmp_path: Path
) -> None:
    """End to end: session marks -> TurnTrace -> the ``turn.metrics`` event (K44)."""
    long_response = " ".join(["word"] * 80)
    harness = make_harness(
        transcripts=["hello", "what about tuesday"],
        scripts=[
            [TextDelta(long_response), Done({}, "stop")],
            [TextDelta("Second answer."), Done({}, "stop")],
        ],
        tts_frame_delay_ms=5.0,
    )
    tracer = TurnTrace(
        "test-session",
        harness.clock,
        runs_dir=tmp_path / "runs",
        engines=ENGINES,
    )
    install_tracer(harness, tracer)
    await finish_disclosure(harness)
    await harness.speak_then_silence(3, 0)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    await harness.run_until(
        lambda: (
            bool(harness.playback.stats(1))
            and harness.playback.stats(1)[0].played_samples >= 480 * 8
        )
    )
    for _ in range(22):
        harness.inject_speech()
        await harness.pump()
    await harness.run_until(lambda: harness.session.bargeins_confirmed == 1, max_steps=60)
    await harness.run_until(
        lambda: harness.session.turn_task is None or harness.session.turn_task.done(),
        max_steps=20,
    )

    events = [event for event in harness.events_of("turn.metrics") if event.turn_id == 1]
    assert events
    assert events[0].interrupted is True
    pause = events[0].server_pause_ms
    assert pause is not None
    assert pause >= 0
    assert pause <= 50  # FR-1.11: pause within the 50 ms budget
    assert pause == pytest.approx(harness.session.last_pause_latency_ms)
    await harness.close()


async def test_tool_calls_are_recorded_with_masked_arguments(
    make_harness: Callable[..., Any],
) -> None:
    tracer = RecordingTracer()
    harness = make_harness(
        transcripts=["my number is 613 555 0142"],
        scripts=[
            [
                ToolCallEvent(
                    id="call-pii",
                    name="propose_booking",
                    args_json=json.dumps(
                        {
                            "service": "initial_assessment",
                            "slot_id": "slot_dana_20261020_1400",
                            "phone": "613-555-0142",
                        }
                    ),
                ),
                Done({}, "tool_calls"),
            ],
            [TextDelta("Thanks, I have that."), Done({}, "stop")],
        ],
        tools=FakeToolBackend(
            {"propose_booking": {"proposal_id": "prop_1", "summary": "a booking"}}
        ),
        policy=ToolPolicy(),
    )
    install_tracer(harness, tracer)
    await finish_disclosure(harness)
    await run_one_turn(harness)

    assert len(tracer.tool_calls) == 1
    call = tracer.tool_calls[0]
    assert call.turn_id == 1
    assert call.call_id == "call-pii"
    assert call.name == "propose_booking"
    assert call.ok is True
    assert call.error is None
    assert call.start_ns <= call.end_ns
    masked = json.loads(call.args_masked)
    assert masked["phone"] == "***-***-0142"
    assert masked["slot_id"] == "slot_dana_20261020_1400"
    assert "613-555-0142" not in call.args_masked
    await harness.close()


async def test_a_policy_blocked_call_is_recorded_as_failed(
    make_harness: Callable[..., Any],
) -> None:
    tracer = RecordingTracer()
    harness = make_harness(
        transcripts=["book me in"],
        scripts=[
            [
                ToolCallEvent(
                    id="call-x",
                    name="confirm_booking",
                    args_json=json.dumps({"proposal_id": "prop_missing"}),
                ),
                Done({}, "tool_calls"),
            ],
            [TextDelta("I could not confirm that."), Done({}, "stop")],
        ],
        policy=ToolPolicy(),
    )
    install_tracer(harness, tracer)
    await finish_disclosure(harness)
    await run_one_turn(harness)

    assert len(tracer.tool_calls) == 1
    call = tracer.tool_calls[0]
    assert call.name == "confirm_booking"
    assert call.ok is False
    assert call.error is not None
    assert "no_proposal" in call.error
    assert harness.tools.calls == []  # blocked before the backend
    await harness.close()


def test_null_tracer_implements_the_whole_port() -> None:
    """A typing-level check that the no-op default keeps up with the port."""
    from duplex.agent.ports import NullTracer

    tracer: Tracer = NullTracer()
    tracer.begin_turn(1, user_text="hi", engines={"vad": "silero"})
    tracer.mark("eot", 1, 5)
    tracer.tool_call(
        1,
        call_id="c1",
        name="get_services",
        args_masked="{}",
        start_ns=0,
        end_ns=1,
        ok=True,
    )
    assert tracer.end_turn(1, interrupted=False, agent_text_played="") is None
    tracer.close(session_end_reason="closed")


def test_recording_tracer_returns_the_configured_turn_data() -> None:
    tracer = RecordingTracer()
    data = tracer.end_turn(3, interrupted=True, agent_text_played="hello")
    assert data is not None
    assert data.turn_id == 3
    assert data.interrupted is True
    assert data.stages_ms == DEFAULT_STAGES
    assert data.v2v_server_ms == 1200.0
