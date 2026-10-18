"""The non-speech fixtures: ``fixtures/traces/sample.trace.json`` and
``evals/fixtures/llm/sample.jsonl``, plus the recorded-LLM request-hash contract.

The sample trace drives the web timeline and the budget-reconcile test, so its
numbers must stay internally consistent (marks ordered, one interrupted turn,
plausible stage gaps).  The recorded LLM fixture and ``request_hash()`` are the
contract that wave-03's ``RecordedProvider`` implements against.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from duplex.core.types import Message, ToolCall, ToolSpec
from duplex.schemas.recorded_llm import (
    RecordedDone,
    RecordedToolCall,
    canonical_request,
    dump_recorded_jsonl,
    parse_recorded_jsonl,
    request_hash,
)
from duplex.schemas.trace import TraceFile, validate_trace

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE_FIXTURE = REPO_ROOT / "fixtures" / "traces" / "sample.trace.json"
LLM_FIXTURE = REPO_ROOT / "evals" / "fixtures" / "llm" / "sample.jsonl"

MS = 1_000_000


def load_trace() -> TraceFile:
    return validate_trace(json.loads(TRACE_FIXTURE.read_text(encoding="utf-8")))


def test_sample_trace_validates() -> None:
    trace = load_trace()
    assert trace.schema_version == "trace.v1"
    assert len(trace.turns) == 6
    assert [turn.turn_id for turn in trace.turns] == list(range(6))


def test_sample_trace_has_one_interrupted_turn_with_truncated_text() -> None:
    trace = load_trace()
    interrupted = [turn for turn in trace.turns if turn.interrupted]
    assert len(interrupted) == 1
    turn = interrupted[0]
    assert turn.agent_text_played.endswith("—")


def test_sample_trace_has_one_turn_with_two_tool_calls() -> None:
    trace = load_trace()
    with_two = [turn for turn in trace.turns if len(turn.tool_calls) == 2]
    assert len(with_two) == 1
    names = [call.name for call in with_two[0].tool_calls]
    assert names == ["find_slots", "propose_booking"]
    assert all(call.ok for turn in trace.turns for call in turn.tool_calls)


def test_sample_trace_stage_gaps_are_plausible() -> None:
    """VAD end -> EOT 200-500 ms, EOT -> first token 250-400 ms, TTS 80-150 ms."""
    for turn in load_trace().turns:
        marks = turn.t
        assert marks.speech_end is not None
        assert marks.eot is not None
        assert marks.asr_final is not None
        assert marks.llm_first_token is not None
        assert marks.tts_first_audio is not None
        assert marks.first_frame_out is not None
        assert 200 * MS <= marks.eot - marks.speech_end <= 500 * MS
        assert 250 * MS <= marks.llm_first_token - marks.eot <= 400 * MS
        assert 80 * MS <= marks.tts_first_audio - marks.llm_first_token <= 150 * MS
        assert marks.first_frame_out >= marks.tts_first_audio
        assert marks.asr_final >= marks.speech_end


def test_sample_trace_interrupted_turn_has_bargein_marks() -> None:
    turn = next(turn for turn in load_trace().turns if turn.interrupted)
    extras = turn.t.model_extra or {}
    assert extras.get("bargein_vad_start") is not None
    assert extras.get("bargein_confirmed") is not None
    assert all(isinstance(value, int) and value >= 0 for value in extras.values())


def test_sample_recorded_jsonl_validates() -> None:
    interactions = parse_recorded_jsonl(LLM_FIXTURE.read_text(encoding="utf-8"))
    assert len(interactions) == 4
    assert len({interaction.request_hash for interaction in interactions}) == 4
    for interaction in interactions:
        assert len(interaction.request_hash) == 64
        assert isinstance(interaction.events[-1], RecordedDone)
        for event in interaction.events:
            if isinstance(event, RecordedToolCall):
                json.loads(event.args_json)
        text = "".join(event.text for event in interaction.events if hasattr(event, "text"))
        has_tool_call = any(isinstance(event, RecordedToolCall) for event in interaction.events)
        assert text or has_tool_call


def test_sample_recorded_jsonl_has_no_invalid_lines() -> None:
    text = LLM_FIXTURE.read_text(encoding="utf-8")
    assert text.endswith("\n")
    for line in text.splitlines():
        data = json.loads(line)
        assert set(data) == {"request_hash", "events"}


def test_recorded_jsonl_round_trips() -> None:
    interactions = parse_recorded_jsonl(LLM_FIXTURE.read_text(encoding="utf-8"))
    again = parse_recorded_jsonl(dump_recorded_jsonl(interactions))
    assert again == interactions


def test_request_hash_is_stable_across_dict_ordering() -> None:
    def make(schema: dict[str, Any]) -> str:
        tool = ToolSpec(name="find_slots", description="Find slots.", parameters=schema)
        return request_hash([Message(role="user", content="hi")], [tool])

    first = make(
        {"type": "object", "properties": {"day": {"type": "string"}, "after": {"type": "string"}}}
    )
    second = make(
        {"properties": {"after": {"type": "string"}, "day": {"type": "string"}}, "type": "object"}
    )
    assert first == second


def test_request_hash_changes_with_message_order_and_sampling() -> None:
    first = Message(role="user", content="one")
    second = Message(role="user", content="two")
    assert request_hash([first, second], []) != request_hash([second, first], [])
    assert request_hash([first], [], temperature=0.7) != request_hash([first], [], temperature=0.2)
    assert request_hash([first], [], max_tokens=64) != request_hash([first], [])


def test_request_hash_golden_vector() -> None:
    """Anchors the canonical-hash contract for wave-03's RecordedProvider."""
    messages = [Message(role="user", content="Hello, world.")]
    canonical = canonical_request(messages, [])
    assert canonical == (
        '{"messages":[{"content":"Hello, world.","interrupted":false,"role":"user",'
        '"tool_call_id":null,"tool_calls":[]}],'
        '"sampling":{"max_tokens":null,"temperature":null,"top_p":null},"tools":[]}'
    )
    assert request_hash(messages, []) == (
        "3843811325ea75f43bcf8c0341dfc78b4c24832054912850136e99f91a33f778"
    )


def test_canonical_request_shape_and_exclusions() -> None:
    """The payload has exactly messages/tools/sampling; provider fields can never leak."""
    call = ToolCall(id="c1", name="clinic_faq", args_json='{"q": "hours"}')
    messages = [
        Message(role="assistant", content="", tool_calls=(call,)),
        Message(role="tool", content="{}", tool_call_id="c1"),
    ]
    payload = json.loads(canonical_request(messages, []))
    assert set(payload) == {"messages", "tools", "sampling"}
    assert set(payload["sampling"]) == {"temperature", "top_p", "max_tokens"}
    assert payload["messages"][0]["tool_calls"] == [
        {"id": "c1", "name": "clinic_faq", "args_json": '{"q": "hours"}'}
    ]
    assert payload["messages"][1]["tool_call_id"] == "c1"


def test_canonical_request_keeps_unicode_readable() -> None:
    """ensure_ascii=False keeps text as UTF-8, so hashes match across platforms."""
    messages = [Message(role="user", content="café — 号")]
    canonical = canonical_request(messages, [])
    assert "café — 号" in canonical
    assert "\\u" not in canonical


def test_recorded_interaction_rejects_malformed_events() -> None:
    """Malformed lines raise ValueError naming the offending line."""
    with pytest.raises(ValueError, match="line 1"):
        parse_recorded_jsonl(
            '{"request_hash": "' + "a" * 64 + '", "events": [{"type": "text_delta"}]}\n'
        )
    with pytest.raises(ValueError, match="line 2"):
        parse_recorded_jsonl(
            '{"request_hash": "'
            + "a" * 64
            + '", "events": [{"type": "done", "finish_reason": "stop"}]}\n'
            '{"request_hash": "short", "events": [{"type": "done", "finish_reason": "stop"}]}\n'
        )
    with pytest.raises(ValueError, match="line 1"):
        parse_recorded_jsonl(
            '{"request_hash": "' + "a" * 64 + '", "events": '
            '[{"type": "tool_call", "id": "x", "name": "y", "args_json": "{bad"}]}\n'
        )
    with pytest.raises(ValueError, match="line 1"):
        parse_recorded_jsonl(
            '{"request_hash": "'
            + "a" * 64
            + '", "events": [{"type": "text_delta", "text": "hi"}]}\n'
        )


def test_recorded_event_extra_fields_are_forbidden() -> None:
    with pytest.raises(ValidationError):
        RecordedDone.model_validate(
            {"type": "done", "finish_reason": "stop", "usage": {}, "model": "x"}
        )
    with pytest.raises(ValidationError):
        RecordedToolCall.model_validate(
            {"type": "tool_call", "id": "x", "name": "y", "args_json": "{}", "extra": 1}
        )
