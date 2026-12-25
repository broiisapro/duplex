"""``RecordedProvider`` replay, ``RecordingProvider`` record mode, fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from duplex.core.cancel import CancelToken
from duplex.core.protocols import LLMProvider
from duplex.core.types import (
    Done,
    LLMEvent,
    Message,
    TextDelta,
    ToolCallEvent,
    ToolCallStarted,
    ToolSpec,
)
from duplex.llm.recorded import (
    RecordedProvider,
    RecordedRequestNotFound,
    RecordingProvider,
)
from duplex.schemas.recorded_llm import RecordedInteraction, parse_recorded_jsonl, request_hash
from duplex.testing.fakes import ScriptedProvider
from duplex.testing.fixtures import drain

SAMPLE_FIXTURE = Path(__file__).resolve().parents[2] / "evals" / "fixtures" / "llm" / "sample.jsonl"

TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="find_slots",
        description="Find free slots",
        parameters={"type": "object", "properties": {"day": {"type": "string"}}},
    )
]

USER_TUESDAY = [Message(role="user", content="find me a slot on tuesday")]
USER_FRIDAY = [Message(role="user", content="find me a slot on friday")]
USER_OTHER = [Message(role="user", content="something else entirely")]

SCRIPT_TEXT: list[LLMEvent] = [
    TextDelta("I can offer "),
    TextDelta("Tuesday at two."),
    Done(usage={"prompt_tokens": 10, "completion_tokens": 4}, finish_reason="stop"),
]
SCRIPT_TOOL: list[LLMEvent] = [
    ToolCallEvent(id="call_9", name="find_slots", args_json='{"day": "tuesday"}'),
    Done(usage={"prompt_tokens": 20, "completion_tokens": 8}, finish_reason="tool_calls"),
]


async def collect(
    provider: LLMProvider, messages: list[Message], tools: list[ToolSpec]
) -> list[LLMEvent]:
    events: list[LLMEvent] = []
    await drain(provider.stream(messages, tools, CancelToken()), events)
    return events


def write_interaction(path: Path, *, key: str, events: list[dict[str, object]]) -> None:
    interaction = RecordedInteraction.model_validate({"request_hash": key, "events": events})
    line = json.dumps(interaction.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
    path.write_text(f"{line}\n", encoding="utf-8")


async def test_recording_then_replaying_round_trips_the_events(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "recorded.jsonl"
    recorder = RecordingProvider(ScriptedProvider([SCRIPT_TEXT]), out)
    assert recorder.name == "scripted"
    assert recorder.inner.name == "scripted"
    assert await collect(recorder, USER_TUESDAY, TOOLS) == SCRIPT_TEXT

    replayed = RecordedProvider(out)
    assert replayed.name == "recorded"
    assert replayed.source == out
    assert await collect(replayed, USER_TUESDAY, TOOLS) == SCRIPT_TEXT


async def test_the_start_of_a_call_is_passed_on_but_not_recorded(tmp_path: Path) -> None:
    out = tmp_path / "recorded.jsonl"
    script: list[LLMEvent] = [ToolCallStarted("find_slots"), *SCRIPT_TOOL]
    recorder = RecordingProvider(ScriptedProvider([script]), out)
    assert await collect(recorder, USER_TUESDAY, TOOLS) == script
    assert await collect(RecordedProvider(out), USER_TUESDAY, TOOLS) == SCRIPT_TOOL


async def test_recorded_file_line_is_the_contract_shape(tmp_path: Path) -> None:
    out = tmp_path / "recorded.jsonl"
    recorder = RecordingProvider(ScriptedProvider([SCRIPT_TOOL]), out)
    await collect(recorder, USER_TUESDAY, TOOLS)

    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    interaction = parse_recorded_jsonl(lines[0])[0]
    assert interaction.request_hash == request_hash(USER_TUESDAY, TOOLS)
    assert [event.type for event in interaction.events] == ["tool_call", "done"]
    final = interaction.events[-1]
    assert final.type == "done"
    assert final.finish_reason == "tool_calls"


async def test_appending_keeps_existing_lines_and_adds_new_ones(tmp_path: Path) -> None:
    out = tmp_path / "recorded.jsonl"
    await collect(RecordingProvider(ScriptedProvider([SCRIPT_TEXT]), out), USER_TUESDAY, TOOLS)
    await collect(RecordingProvider(ScriptedProvider([SCRIPT_TEXT]), out), USER_FRIDAY, TOOLS)

    interactions = parse_recorded_jsonl(out.read_text(encoding="utf-8"))
    assert {interaction.request_hash for interaction in interactions} == {
        request_hash(USER_TUESDAY, TOOLS),
        request_hash(USER_FRIDAY, TOOLS),
    }


async def test_replay_is_keyed_by_the_exact_request(tmp_path: Path) -> None:
    out = tmp_path / "recorded.jsonl"
    recorder = RecordingProvider(ScriptedProvider([SCRIPT_TEXT, SCRIPT_TOOL]), out)
    await collect(recorder, USER_TUESDAY, TOOLS)
    await collect(recorder, USER_FRIDAY, TOOLS)

    replayed = RecordedProvider(out)
    assert await collect(replayed, USER_TUESDAY, TOOLS) == SCRIPT_TEXT
    assert await collect(replayed, USER_FRIDAY, TOOLS) == SCRIPT_TOOL
    with pytest.raises(RecordedRequestNotFound):
        await collect(replayed, USER_OTHER, TOOLS)


async def test_unknown_hash_error_names_the_hash_the_fixture_and_how_to_record(
    tmp_path: Path,
) -> None:
    out = tmp_path / "recorded.jsonl"
    await collect(RecordingProvider(ScriptedProvider([SCRIPT_TEXT]), out), USER_TUESDAY, TOOLS)

    with pytest.raises(RecordedRequestNotFound) as excinfo:
        await collect(RecordedProvider(out), USER_FRIDAY, TOOLS)
    message = str(excinfo.value)
    assert request_hash(USER_FRIDAY, TOOLS) in message
    assert str(out) in message
    assert "DUPLEX_LLM_RECORD=1" in message
    assert "1 interaction(s) loaded" in message


async def test_sampling_values_participate_in_the_hash(tmp_path: Path) -> None:
    out = tmp_path / "recorded.jsonl"
    await collect(
        RecordingProvider(ScriptedProvider([SCRIPT_TEXT]), out, temperature=0.0),
        USER_TUESDAY,
        TOOLS,
    )

    with pytest.raises(RecordedRequestNotFound):
        await collect(RecordedProvider(out), USER_TUESDAY, TOOLS)
    matching = RecordedProvider(out, temperature=0.0)
    assert await collect(matching, USER_TUESDAY, TOOLS) == SCRIPT_TEXT


async def test_tools_participate_in_the_hash(tmp_path: Path) -> None:
    out = tmp_path / "recorded.jsonl"
    await collect(RecordingProvider(ScriptedProvider([SCRIPT_TEXT]), out), USER_TUESDAY, TOOLS)
    with pytest.raises(RecordedRequestNotFound):
        await collect(RecordedProvider(out), USER_TUESDAY, [])


async def test_cancel_before_start_yields_nothing(tmp_path: Path) -> None:
    out = tmp_path / "recorded.jsonl"
    await collect(RecordingProvider(ScriptedProvider([SCRIPT_TEXT]), out), USER_TUESDAY, TOOLS)
    cancel = CancelToken()
    cancel.set()
    replay = RecordedProvider(out).stream(USER_TUESDAY, TOOLS, cancel)
    assert [event async for event in replay] == []


async def test_cancel_between_events_stops_the_replay(tmp_path: Path) -> None:
    out = tmp_path / "recorded.jsonl"
    await collect(RecordingProvider(ScriptedProvider([SCRIPT_TEXT]), out), USER_TUESDAY, TOOLS)
    cancel = CancelToken()
    received: list[LLMEvent] = []
    async for event in RecordedProvider(out).stream(USER_TUESDAY, TOOLS, cancel):
        received.append(event)
        cancel.set()
    assert received == [TextDelta("I can offer ")]


async def test_cancelled_streams_are_not_recorded(tmp_path: Path) -> None:
    out = tmp_path / "recorded.jsonl"
    recorder = RecordingProvider(ScriptedProvider([SCRIPT_TEXT]), out)
    cancel = CancelToken()
    received: list[LLMEvent] = []
    async for event in recorder.stream(USER_TUESDAY, TOOLS, cancel):
        received.append(event)
        cancel.set()
    assert received == [TextDelta("I can offer ")]
    assert not out.exists()


async def test_a_fixture_directory_is_loaded_in_sorted_order(tmp_path: Path) -> None:
    directory = tmp_path / "fixtures"
    directory.mkdir()
    write_interaction(
        directory / "a.jsonl",
        key=request_hash(USER_TUESDAY, TOOLS),
        events=[
            {"type": "text_delta", "text": "tuesday"},
            {"type": "done", "usage": {}, "finish_reason": "stop"},
        ],
    )
    write_interaction(
        directory / "b.jsonl",
        key=request_hash(USER_FRIDAY, TOOLS),
        events=[
            {"type": "text_delta", "text": "friday"},
            {"type": "done", "usage": {}, "finish_reason": "stop"},
        ],
    )
    replayed = RecordedProvider(directory)
    assert set(replayed.hashes) == {
        request_hash(USER_TUESDAY, TOOLS),
        request_hash(USER_FRIDAY, TOOLS),
    }
    assert list(replayed.hashes) == sorted(replayed.hashes)
    assert await collect(replayed, USER_TUESDAY, TOOLS) == [
        TextDelta("tuesday"),
        Done(usage={}, finish_reason="stop"),
    ]
    assert await collect(replayed, USER_FRIDAY, TOOLS) == [
        TextDelta("friday"),
        Done(usage={}, finish_reason="stop"),
    ]


def test_identical_duplicate_hashes_are_deduplicated(tmp_path: Path) -> None:
    directory = tmp_path / "fixtures"
    directory.mkdir()
    for name in ("a.jsonl", "b.jsonl"):
        write_interaction(
            directory / name,
            key=request_hash(USER_TUESDAY, TOOLS),
            events=[{"type": "done", "usage": {}, "finish_reason": "stop"}],
        )
    assert RecordedProvider(directory).hashes == (request_hash(USER_TUESDAY, TOOLS),)


def test_conflicting_duplicate_hashes_raise(tmp_path: Path) -> None:
    directory = tmp_path / "fixtures"
    directory.mkdir()
    for name, text in (("a.jsonl", "first"), ("b.jsonl", "second")):
        write_interaction(
            directory / name,
            key=request_hash(USER_TUESDAY, TOOLS),
            events=[
                {"type": "text_delta", "text": text},
                {"type": "done", "usage": {}, "finish_reason": "stop"},
            ],
        )
    with pytest.raises(ValueError, match="conflicting recordings"):
        RecordedProvider(directory)


def test_missing_fixture_raises_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        RecordedProvider(tmp_path / "absent.jsonl")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match=r"no \*\.jsonl files"):
        RecordedProvider(empty)


def test_committed_sample_fixture_loads_and_validates() -> None:
    provider = RecordedProvider(SAMPLE_FIXTURE)
    rows = [
        json.loads(row)
        for row in SAMPLE_FIXTURE.read_text(encoding="utf-8").splitlines()
        if row.strip()
    ]
    assert set(provider.hashes) == {row["request_hash"] for row in rows}
    assert len(provider.hashes) == 4


async def test_finish_reasons_outside_the_schema_are_mapped(tmp_path: Path) -> None:
    out = tmp_path / "recorded.jsonl"
    odd: list[LLMEvent] = [
        TextDelta("cut off"),
        Done(usage={"completion_tokens": 3}, finish_reason="length"),
    ]
    await collect(RecordingProvider(ScriptedProvider([odd]), out), USER_TUESDAY, TOOLS)
    interaction = parse_recorded_jsonl(out.read_text(encoding="utf-8"))[0]
    final = interaction.events[-1]
    assert final.type == "done"
    assert final.finish_reason == "stop"

    tool_first: list[LLMEvent] = [
        ToolCallEvent(id="c1", name="find_slots", args_json="{}"),
        Done(usage={}, finish_reason="length"),
    ]
    out2 = tmp_path / "recorded2.jsonl"
    await collect(RecordingProvider(ScriptedProvider([tool_first]), out2), USER_TUESDAY, TOOLS)
    interaction2 = parse_recorded_jsonl(out2.read_text(encoding="utf-8"))[0]
    final2 = interaction2.events[-1]
    assert final2.type == "done"
    assert final2.finish_reason == "tool_calls"
