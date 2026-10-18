"""``TraceFile`` validation: valid traces, forbidden extras, mark ordering."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from duplex.schemas.trace import (
    SCHEMA_VERSION,
    ToolCallTrace,
    TraceFile,
    TurnMarks,
    TurnTrace,
    validate_trace,
)

VALID_TRACE = {
    "schema_version": "trace.v1",
    "session_id": "s-0001",
    "engines": {"asr": "parakeet", "llm": "qwen3-4b", "tts": "kokoro"},
    "turns": [
        {
            "turn_id": 0,
            "user_text": "Hi, I'd like to book an initial assessment.",
            "agent_text_played": "Hi! You've reached the Harbourview Physio demo line. I'm an AI assistant.",
            "interrupted": False,
            "t": {
                "speech_end": 1_500_000_000,
                "eot": 1_700_000_000,
                "asr_final": 1_720_000_000,
                "llm_first_token": 2_050_000_000,
                "tts_first_audio": 2_150_000_000,
                "first_frame_out": 2_160_000_000,
            },
            "tool_calls": [
                {
                    "call_id": "call_1",
                    "name": "find_slots",
                    "args_json": '{"service": "initial_assessment"}',
                    "ok": True,
                    "t_ms": 42,
                }
            ],
        },
        {
            "turn_id": 1,
            "user_text": "The two o'clock works.",
            "agent_text_played": "Great — I have Tuesday at two with Dana. Should I book it? —",
            "interrupted": True,
            "t": {"speech_end": 4_000_000_000, "eot": 4_220_000_000},
            "tool_calls": [],
        },
    ],
    "session_end_reason": "caller_hangup",
}


def test_valid_trace_round_trips() -> None:
    trace = validate_trace(VALID_TRACE)
    assert trace.schema_version == SCHEMA_VERSION
    assert trace.session_id == "s-0001"
    assert len(trace.turns) == 2
    assert trace.turns[0].t.llm_first_token == 2_050_000_000
    assert trace.turns[0].tool_calls[0].name == "find_slots"
    assert trace.turns[1].interrupted
    dumped = trace.model_dump(mode="json")
    assert json.loads(json.dumps(dumped)) == dumped
    assert validate_trace(dumped) == trace


def test_trace_accepts_extra_marks_in_t() -> None:
    """Later phases add marks without a schema change; they must still be int ns."""
    marks = TurnMarks.model_validate(
        {"speech_end": 10, "vad_detect": 5, "smart_turn_p": 30, "tool_call_start": 40}
    )
    assert marks.model_extra == {"vad_detect": 5, "smart_turn_p": 30, "tool_call_start": 40}


def test_trace_defaults_are_applied() -> None:
    trace = TraceFile.model_validate({"session_id": "s-2", "turns": []})
    assert trace.schema_version == "trace.v1"
    assert trace.engines == {}
    assert trace.turns == []
    assert trace.session_end_reason is None


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param({"session_id": "s", "unknown_field": 1}, id="unknown-top-level-field"),
        pytest.param(
            {"session_id": "s", "turns": [{"turn_id": 0, "unknown": 1}]},
            id="unknown-turn-field",
        ),
        pytest.param(
            {"session_id": "s", "turns": [{"turn_id": -1}]},
            id="negative-turn-id",
        ),
        pytest.param(
            {"session_id": "s", "turns": [{"turn_id": "zero"}]},
            id="turn-id-wrong-type",
        ),
        pytest.param(
            {"session_id": "s", "turns": [{"turn_id": 1}, {"turn_id": 0}]},
            id="turns-out-of-order",
        ),
        pytest.param(
            {"session_id": "s", "turns": [{"turn_id": 0}, {"turn_id": 0}]},
            id="duplicate-turn-id",
        ),
        pytest.param(
            {"schema_version": "trace.v2", "session_id": "s", "turns": []},
            id="wrong-schema-version",
        ),
        pytest.param({"turns": []}, id="missing-session-id"),
        pytest.param(
            {"session_id": "s", "turns": [{"turn_id": 0, "t": {"speech_end": -1}}]},
            id="negative-mark",
        ),
        pytest.param(
            {"session_id": "s", "turns": [{"turn_id": 0, "t": {"speech_end": 100, "eot": 50}}]},
            id="eot-before-speech-end",
        ),
        pytest.param(
            {
                "session_id": "s",
                "turns": [
                    {
                        "turn_id": 0,
                        "t": {"speech_end": 100, "eot": 200, "llm_first_token": 150},
                    }
                ],
            },
            id="llm-before-eot",
        ),
        pytest.param(
            {
                "session_id": "s",
                "turns": [
                    {
                        "turn_id": 0,
                        "t": {"speech_end": 100, "llm_first_token": 200, "tts_first_audio": 150},
                    }
                ],
            },
            id="tts-before-llm",
        ),
        pytest.param(
            {
                "session_id": "s",
                "turns": [{"turn_id": 0, "t": {"speech_end": 100, "asr_final": 99}}],
            },
            id="asr-before-speech-end",
        ),
        pytest.param(
            {
                "session_id": "s",
                "turns": [
                    {
                        "turn_id": 0,
                        "t": {"speech_end": 100, "asr_final": 300, "llm_first_token": 200},
                    }
                ],
            },
            id="asr-after-llm",
        ),
        pytest.param(
            {"session_id": "s", "turns": [{"turn_id": 0, "t": {"extra": -1}}]},
            id="negative-extra-mark",
        ),
        pytest.param(
            {"session_id": "s", "turns": [{"turn_id": 0, "t": {"extra": 1.5}}]},
            id="float-extra-mark",
        ),
        pytest.param(
            {"session_id": "s", "turns": [{"turn_id": 0, "t": {"extra": "x"}}]},
            id="string-extra-mark",
        ),
    ],
)
def test_invalid_traces_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        validate_trace(bad)


def test_tool_call_extra_forbidden_and_defaults() -> None:
    call = ToolCallTrace.model_validate({"call_id": "c", "name": "clinic_faq"})
    assert call.args_json is None
    assert call.ok is None
    assert call.error is None
    assert call.t_ms is None
    with pytest.raises(ValidationError):
        ToolCallTrace.model_validate({"call_id": "c", "name": "clinic_faq", "result": {}})


def test_turn_marks_are_optional_and_partially_ordered() -> None:
    """Only the marks a turn reached are required; order holds among those present."""
    marks = TurnMarks.model_validate({"speech_end": 100, "eot": 200})
    assert marks.llm_first_token is None
    assert marks.first_frame_out is None
    # asr_final and eot are concurrent branches after commit: either order is fine.
    both = TurnMarks.model_validate({"speech_end": 10, "asr_final": 20, "eot": 30})
    assert both.asr_final == 20


def test_turn_trace_defaults() -> None:
    turn = TurnTrace.model_validate({"turn_id": 3})
    assert turn.user_text == ""
    assert turn.agent_text_played == ""
    assert turn.interrupted is False
    assert turn.t.speech_end is None
    assert turn.tool_calls == []
    with pytest.raises(ValidationError):
        TurnTrace.model_validate({"turn_id": 0, "t": 5})
