"""Data-channel events: envelope, discriminators and JSON round-trips."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from duplex.core.events import (
    AgentStateEvent,
    AgentTextEvent,
    ClientEvent,
    ClientEventAdapter,
    ClientHelloEvent,
    ConsentUpdateEvent,
    GuardrailEvent,
    ServerEvent,
    ServerEventAdapter,
    SessionEndEvent,
    SessionReadyEvent,
    StagesMs,
    ToolCallMadeEvent,
    ToolResultEvent,
    TranscriptFinalEvent,
    TranscriptPartialEvent,
    TurnMetricsEvent,
    client_event_from_json,
    server_event_from_json,
)

STAGES = StagesMs(
    endpoint=1.0,
    asr_final=2.0,
    eot_decision=3.0,
    llm_ttft=4.0,
    tts_first_audio=5.0,
    first_frame_out=6.0,
)

SERVER_SAMPLES: list[ServerEvent] = [
    SessionReadyEvent(
        session_id="s1", seq=0, disclosure_text="Hi, I'm an AI assistant.", recording=False
    ),
    AgentStateEvent(session_id="s1", seq=1, state="listening"),
    TranscriptPartialEvent(session_id="s1", seq=2, turn_id=1, text="hel"),
    TranscriptFinalEvent(session_id="s1", seq=3, turn_id=1, text="hello"),
    AgentTextEvent(session_id="s1", seq=4, turn_id=2, chunk_index=0, text="Hi", played=True),
    ToolCallMadeEvent(
        session_id="s1", seq=5, turn_id=2, name="find_slots", args_masked={"service": "massage"}
    ),
    ToolResultEvent(
        session_id="s1", seq=6, turn_id=2, name="find_slots", ok=True, summary="3 slots"
    ),
    TurnMetricsEvent(
        session_id="s1",
        seq=7,
        turn_id=2,
        interrupted=False,
        stages_ms=STAGES,
        server_pause_ms=18.5,
        v2v_server_ms=21.0,
    ),
    GuardrailEvent(session_id="s1", seq=8, kind="blocked"),
    SessionEndEvent(session_id="s1", seq=9, reason="ended_by_agent"),
]

CLIENT_SAMPLES: list[ClientEvent] = [
    ConsentUpdateEvent(session_id="s1", seq=0, recording=True),
    ClientHelloEvent(session_id="s1", seq=1, ua="Mozilla/5.0", aec=True, headphones=None),
    ClientHelloEvent(session_id="s1", seq=2, ua="Mozilla/5.0", aec=False, headphones=True),
]


@pytest.mark.parametrize("event", SERVER_SAMPLES, ids=lambda event: event.type)
def test_server_events_round_trip_through_json(event: ServerEvent) -> None:
    parsed = server_event_from_json(event.model_dump_json())
    assert type(parsed) is type(event)
    assert parsed == event


@pytest.mark.parametrize("event", CLIENT_SAMPLES, ids=lambda event: event.type)
def test_client_events_round_trip_through_json(event: ClientEvent) -> None:
    parsed = client_event_from_json(event.model_dump_json())
    assert type(parsed) is type(event)
    assert parsed == event


def test_server_union_covers_every_event_type() -> None:
    assert len({event.type for event in SERVER_SAMPLES}) == 10
    for event in SERVER_SAMPLES:
        parsed = ServerEventAdapter.validate_json(event.model_dump_json())
        assert parsed.type == event.type


def test_adapter_picks_the_discriminated_model() -> None:
    parsed = ServerEventAdapter.validate_python(
        {"v": 1, "type": "agent.state", "session_id": "s", "seq": 3, "state": "speaking"}
    )
    assert isinstance(parsed, AgentStateEvent)
    assert parsed.state == "speaking"


def test_client_union_parses_from_json() -> None:
    payload = json.dumps(
        {"v": 1, "type": "consent.update", "session_id": "s", "seq": 4, "recording": False}
    )
    parsed = ClientEventAdapter.validate_json(payload)
    assert isinstance(parsed, ConsentUpdateEvent)
    assert parsed.recording is False


def test_unknown_event_type_is_rejected() -> None:
    payload = json.dumps({"v": 1, "type": "session.explode", "session_id": "s", "seq": 0})
    with pytest.raises(ValidationError):
        server_event_from_json(payload)


def test_directions_do_not_mix() -> None:
    hello = json.dumps(
        {"v": 1, "type": "client.hello", "session_id": "s", "seq": 0, "ua": "x", "aec": True}
    )
    with pytest.raises(ValidationError):
        server_event_from_json(hello)
    ready = json.dumps(
        {
            "v": 1,
            "type": "session.ready",
            "session_id": "s",
            "seq": 0,
            "disclosure_text": "x",
            "recording": False,
        }
    )
    with pytest.raises(ValidationError):
        client_event_from_json(ready)


def test_envelope_version_is_fixed_at_1() -> None:
    with pytest.raises(ValidationError):
        AgentStateEvent(session_id="s", seq=0, state="listening", v=2)  # type: ignore[arg-type]


def test_envelope_fields_are_required() -> None:
    with pytest.raises(ValidationError):
        AgentStateEvent(state="listening")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        AgentStateEvent(session_id="s", state="listening")  # type: ignore[call-arg]


def test_extra_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        AgentStateEvent(session_id="s", seq=0, state="listening", oops=1)  # type: ignore[call-arg]


def test_negative_seq_and_turn_id_are_rejected() -> None:
    with pytest.raises(ValidationError):
        AgentStateEvent(session_id="s", seq=-1, state="listening")
    with pytest.raises(ValidationError):
        TranscriptFinalEvent(session_id="s", seq=0, turn_id=-1, text="x")
    with pytest.raises(ValidationError):
        AgentTextEvent(session_id="s", seq=0, turn_id=0, chunk_index=-1, text="x", played=True)


def test_agent_state_values_are_limited() -> None:
    for state in ("listening", "thinking", "speaking", "paused", "interrupted"):
        assert AgentStateEvent(session_id="s", seq=0, state=state).state == state
    with pytest.raises(ValidationError):
        AgentStateEvent(session_id="s", seq=0, state="sleeping")  # type: ignore[arg-type]


def test_stages_ms_accepts_any_subset_and_omits_unknown_stages() -> None:
    partial = StagesMs(endpoint=120.0, eot_decision=0.0)
    raw = json.loads(partial.model_dump_json())
    assert raw == {"endpoint": 120.0, "eot_decision": 0.0}
    empty = json.loads(StagesMs().model_dump_json())
    assert empty == {}


def test_stages_ms_still_rejects_unknown_keys_and_types() -> None:
    with pytest.raises(ValidationError):
        StagesMs(endpoint="slow")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        StagesMs(stages={})  # type: ignore[call-arg]


def test_turn_metrics_requires_a_stages_object_but_not_every_stage() -> None:
    event = TurnMetricsEvent(
        session_id="s",
        seq=0,
        turn_id=0,
        interrupted=True,
        stages_ms=StagesMs(tts_first_audio=5.0),
    )
    raw = json.loads(event.model_dump_json())
    assert raw["stages_ms"] == {"tts_first_audio": 5.0}
    assert "v2v_server_ms" not in raw
    assert "server_pause_ms" not in raw
    with pytest.raises(ValidationError):
        TurnMetricsEvent(
            session_id="s",
            seq=0,
            turn_id=0,
            interrupted=False,
        )  # type: ignore[call-arg]


def test_turn_metrics_parses_a_partial_waterfall_from_the_wire() -> None:
    payload = json.dumps(
        {
            "v": 1,
            "type": "turn.metrics",
            "session_id": "s",
            "seq": 2,
            "turn_id": 3,
            "interrupted": True,
            "stages_ms": {"endpoint": 410.0, "asr_final": 20.0},
            "server_pause_ms": 42.0,
        }
    )
    parsed = server_event_from_json(payload)
    assert isinstance(parsed, TurnMetricsEvent)
    assert parsed.stages_ms.endpoint == 410.0
    assert parsed.stages_ms.llm_ttft is None
    assert parsed.server_pause_ms == 42.0
    assert parsed.v2v_server_ms is None
    # Re-serializing drops the stages this turn never measured.
    assert json.loads(parsed.model_dump_json())["stages_ms"] == {
        "endpoint": 410.0,
        "asr_final": 20.0,
    }


def test_turn_metrics_normalises_explicit_nulls_away() -> None:
    payload = json.dumps(
        {
            "type": "turn.metrics",
            "session_id": "s",
            "seq": 0,
            "turn_id": 0,
            "interrupted": False,
            "stages_ms": {"endpoint": None, "asr_final": 12.0},
            "server_pause_ms": None,
            "v2v_server_ms": None,
        }
    )
    parsed = server_event_from_json(payload)
    assert isinstance(parsed, TurnMetricsEvent)
    raw = json.loads(parsed.model_dump_json())
    assert raw["stages_ms"] == {"asr_final": 12.0}
    assert "server_pause_ms" not in raw
    assert "v2v_server_ms" not in raw


def test_turn_metrics_serialises_the_waterfall() -> None:
    raw = json.loads(SERVER_SAMPLES[7].model_dump_json())
    assert raw["stages_ms"] == {
        "endpoint": 1.0,
        "asr_final": 2.0,
        "eot_decision": 3.0,
        "llm_ttft": 4.0,
        "tts_first_audio": 5.0,
        "first_frame_out": 6.0,
    }
    assert raw["server_pause_ms"] == 18.5
    assert raw["v2v_server_ms"] == 21.0


def test_envelope_keys_are_present_in_json() -> None:
    raw = json.loads(SERVER_SAMPLES[0].model_dump_json())
    assert raw["v"] == 1
    assert raw["type"] == "session.ready"
    assert raw["session_id"] == "s1"
    assert raw["seq"] == 0
    assert raw["disclosure_text"] == "Hi, I'm an AI assistant."
    assert raw["recording"] is False


def test_union_aliases_validate_every_sample() -> None:
    for server_event in SERVER_SAMPLES:
        assert ServerEventAdapter.validate_json(server_event.model_dump_json()) == server_event
    for client_event in CLIENT_SAMPLES:
        assert ClientEventAdapter.validate_json(client_event.model_dump_json()) == client_event


# --- early-reply fields -------------------------------------------------------

_EARLY_REPLY_VALUES = {
    "speculative_started": True,
    "speculative_used": False,
    "wasted_tokens": 7,
}


def _turn_metrics(**extra: object) -> TurnMetricsEvent:
    return TurnMetricsEvent.model_validate(
        {
            "session_id": "s",
            "seq": 0,
            "turn_id": 0,
            "interrupted": False,
            "stages_ms": {},
            **extra,
        }
    )


def test_turn_metrics_leaves_unset_early_reply_fields_off_the_wire() -> None:
    raw = json.loads(_turn_metrics().model_dump_json())
    assert not set(_EARLY_REPLY_VALUES) & set(raw)


@pytest.mark.parametrize(("name", "value"), sorted(_EARLY_REPLY_VALUES.items()))
def test_turn_metrics_carries_each_early_reply_field_on_its_own(name: str, value: object) -> None:
    raw = json.loads(_turn_metrics(**{name: value}).model_dump_json())
    assert raw[name] == value
    assert set(_EARLY_REPLY_VALUES) & set(raw) == {name}
    parsed = server_event_from_json(json.dumps(raw))
    assert isinstance(parsed, TurnMetricsEvent)
    assert getattr(parsed, name) == value


def test_turn_metrics_keeps_false_and_zero_early_reply_values() -> None:
    raw = json.loads(
        _turn_metrics(
            speculative_started=False, speculative_used=False, wasted_tokens=0
        ).model_dump_json()
    )
    assert raw["speculative_started"] is False
    assert raw["speculative_used"] is False
    assert raw["wasted_tokens"] == 0


def test_turn_metrics_rejects_a_negative_token_count() -> None:
    with pytest.raises(ValidationError):
        _turn_metrics(wasted_tokens=-1)
