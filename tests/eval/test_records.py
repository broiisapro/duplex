"""Call-record serialization: deterministic JSON, compact frames, round trip."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from duplex_eval.records import (
    CALL_FORMAT,
    CallRecord,
    InjectedUtterance,
    ReceivedFrame,
    RunMeta,
    load_call,
    load_calls,
    save_call,
    save_calls,
)


def _utterance(index: int = 0, *, kind: str = "turn") -> InjectedUtterance:
    return InjectedUtterance(
        index=index,
        text="Hi, I'd like to book an initial assessment on Tuesday.",
        kind=kind,  # type: ignore[arg-type]
        first_sample_ns=1_000_000_000,
        last_sample_ns=2_250_000_000,
    )


def _frame(index: int, *, level: float = -18.0) -> ReceivedFrame:
    return ReceivedFrame(
        t_ns=3_000_000_000 + index * 20_000_000,
        rms_dbfs=level,
        n_samples=480,
        sample_rate=24000,
    )


def _record(session_id: str = "sess-1") -> CallRecord:
    return CallRecord(
        scenario_id="booking_basic_tuesday",
        session_id=session_id,
        caller_voice="am_adam",
        level=4,
        network="loss_2",
        utterances=[_utterance(), _utterance(1, kind="backchannel")],
        frames=[_frame(index) for index in range(25)],
        events=[
            {
                "t_ns": 2_400_000_000,
                "event": {
                    "v": 1,
                    "type": "agent.state",
                    "session_id": session_id,
                    "seq": 0,
                    "state": "speaking",
                },
            },
            {
                "t_ns": 2_500_000_000,
                "event": {
                    "v": 1,
                    "type": "turn.metrics",
                    "session_id": session_id,
                    "seq": 1,
                    "turn_id": 1,
                    "interrupted": False,
                    "stages_ms": {
                        "endpoint": 120.0,
                        "asr_final": 40.0,
                        "eot_decision": 0.0,
                        "llm_ttft": 300.0,
                        "tts_first_audio": 180.0,
                        "first_frame_out": 10.0,
                    },
                    "v2v_server_ms": 650.0,
                },
            },
        ],
        agent_audio_path="calls/sess-1.wav",
        clinic_state={"seed": 1234, "bookings": [], "counts": {"bookings": 7}},
        ended_reason="agent_end_call",
        errors=[],
    )


def test_round_trip_preserves_every_field(tmp_path: Path) -> None:
    record = _record()
    path = tmp_path / "call.json"
    save_call(record, path)

    loaded = load_call(path)

    assert loaded == record
    assert loaded.level == 4
    assert loaded.network == "loss_2"
    assert loaded.utterances[0].last_sample_ns == 2_250_000_000
    assert loaded.frames[3].rms_dbfs == -18.0
    assert loaded.events[1]["event"]["turn_id"] == 1
    assert loaded.clinic_state["counts"]["bookings"] == 7


def test_serialization_is_byte_identical_between_writes(tmp_path: Path) -> None:
    record = _record()
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    save_call(record, first)
    save_call(record, second)

    assert first.read_bytes() == second.read_bytes()
    assert first.read_text(encoding="utf-8").endswith("\n")


def test_level_is_serialized_and_optional(tmp_path: Path) -> None:
    record = _record()
    record.level = None
    path = tmp_path / "no-level.json"
    save_call(record, path)
    assert json.loads(path.read_text(encoding="utf-8"))["level"] is None
    assert load_call(path).level is None

    record.level = 8
    save_call(record, path)
    assert json.loads(path.read_text(encoding="utf-8"))["level"] == 8
    assert load_call(path).level == 8


def test_a_record_without_a_level_field_still_loads(tmp_path: Path) -> None:
    """Records written before calls had a level load as unknown, not as level 1."""
    record = _record()
    path = tmp_path / "call.json"
    save_call(record, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["level"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert load_call(path).level is None


def test_a_level_below_one_is_rejected() -> None:
    with pytest.raises(ValueError, match="level must be >= 1"):
        CallRecord(
            scenario_id="booking_basic_tuesday",
            session_id="sess-1",
            caller_voice="am_adam",
            level=0,
        )


def test_frames_are_stored_columnar_and_compact(tmp_path: Path) -> None:
    """A three-minute call (9,000 frames) stays comfortably under 1 MB."""
    record = _record()
    record.frames = [_frame(index) for index in range(9000)]
    path = tmp_path / "long.json"
    save_call(record, path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload["frames"]) == {"t_ns", "rms_dbfs", "n_samples", "sample_rate"}
    assert len(payload["frames"]["t_ns"]) == 9000
    assert path.stat().st_size < 1_000_000
    assert len(load_call(path).frames) == 9000


def test_unicode_text_survives_the_round_trip(tmp_path: Path) -> None:
    record = _record()
    record.utterances = [
        InjectedUtterance(
            index=0,
            text="Bonjour, je voudrais un rendez-vous — merci.",
            kind="turn",
            first_sample_ns=10,
            last_sample_ns=20,
        )
    ]
    path = tmp_path / "call.json"
    save_call(record, path)

    assert load_call(path).utterances[0].text == "Bonjour, je voudrais un rendez-vous — merci."


def test_load_call_accepts_list_frames_for_hand_written_fixtures(tmp_path: Path) -> None:
    payload: dict[str, object] = {
        "format": CALL_FORMAT,
        "scenario_id": "faq_hours",
        "session_id": "sess-legacy",
        "caller_voice": "bf_emma",
        "utterances": [],
        "frames": [
            {"t_ns": 5, "rms_dbfs": -50.0, "n_samples": 480, "sample_rate": 24000},
            {"t_ns": 25, "rms_dbfs": -20.0, "n_samples": 480, "sample_rate": 24000},
        ],
        "events": [],
        "agent_audio_path": None,
        "clinic_state": {},
        "ended_reason": "caller_hangup",
        "errors": [],
    }
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_call(path)
    assert [frame.t_ns for frame in loaded.frames] == [5, 25]


def test_load_call_rejects_an_unknown_format(tmp_path: Path) -> None:
    path = tmp_path / "other.json"
    path.write_text(json.dumps({"format": "trace.v1"}), encoding="utf-8")

    with pytest.raises(ValueError, match="expected format"):
        load_call(path)


def test_load_call_rejects_mismatched_columns(tmp_path: Path) -> None:
    payload = {
        "format": CALL_FORMAT,
        "scenario_id": "x",
        "session_id": "y",
        "caller_voice": "am_adam",
        "frames": {"t_ns": [1, 2], "rms_dbfs": [-1.0], "n_samples": [480], "sample_rate": [24000]},
    }
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="different lengths"):
        load_call(path)


def test_save_call_creates_parents_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "run" / "calls" / "call.json"
    save_call(_record(), path)

    assert path.exists()
    assert list(path.parent.glob("*.tmp")) == []


def test_save_calls_and_load_calls_round_trip_in_a_stable_order(tmp_path: Path) -> None:
    records = [_record("sess-b"), _record("sess-a")]
    paths = save_calls(records, tmp_path / "calls")

    assert [path.name for path in paths] == [
        "booking_basic_tuesday__sess-a.json",
        "booking_basic_tuesday__sess-b.json",
    ]

    loaded = load_calls(tmp_path / "calls")
    assert [record.session_id for record in loaded] == ["sess-a", "sess-b"]
    assert loaded[1].scenario_id == "booking_basic_tuesday"


def test_event_helpers_filter_by_type_and_keep_receipt_times() -> None:
    record = _record()
    assert [event["turn_id"] for event in record.event_payloads("turn.metrics")] == [1]
    assert record.event_times("turn.metrics") == [2_500_000_000]
    assert record.event_payloads("guardrail") == []


def test_frame_duration_is_the_sample_count_over_the_rate() -> None:
    assert (
        ReceivedFrame(t_ns=0, rms_dbfs=-20.0, n_samples=480, sample_rate=24000).duration_ns
        == 20_000_000
    )
    assert (
        ReceivedFrame(t_ns=0, rms_dbfs=-20.0, n_samples=320, sample_rate=16000).duration_ns
        == 20_000_000
    )


def test_invalid_utterance_boundaries_are_rejected() -> None:
    with pytest.raises(ValueError, match="before first_sample_ns"):
        InjectedUtterance(
            index=0,
            text="x",
            kind="turn",
            first_sample_ns=10,
            last_sample_ns=9,
        )


def test_invalid_utterance_kind_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown utterance kind"):
        InjectedUtterance(
            index=0,
            text="x",
            kind="shout",  # type: ignore[arg-type]
            first_sample_ns=10,
            last_sample_ns=20,
        )


def test_invalid_frame_fields_are_rejected() -> None:
    with pytest.raises(ValueError, match="n_samples"):
        ReceivedFrame(t_ns=0, rms_dbfs=-20.0, n_samples=-1, sample_rate=24000)
    with pytest.raises(ValueError, match="sample_rate"):
        ReceivedFrame(t_ns=0, rms_dbfs=-20.0, n_samples=480, sample_rate=0)
    with pytest.raises(ValueError, match="finite"):
        ReceivedFrame(t_ns=0, rms_dbfs=float("nan"), n_samples=480, sample_rate=24000)


def test_run_meta_defaults_match_the_prd() -> None:
    meta = RunMeta(run_id="p1-20261018-101500", git_sha="a" * 40)
    assert meta.seed == 1234
    assert meta.sessions == [1]
    assert meta.transport == "livekit"
    assert meta.suite == "full"
    assert meta.load_avg == []
