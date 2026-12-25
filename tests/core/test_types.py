"""Core value types: AudioFrame validation/duration plus the small dataclasses."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from duplex.core import types as core_types
from duplex.core.types import (
    ALLOWED_SAMPLE_RATES,
    ASREvent,
    AudioFrame,
    Done,
    Message,
    PlaybackStats,
    Priority,
    SpeechEnd,
    SpeechStart,
    TextDelta,
    ToolCall,
    ToolCallEvent,
    ToolCallStarted,
    ToolError,
    ToolSpec,
)


def make_frame(
    samples: int = 320,
    sample_rate: int = 16000,
    t_mono_ns: int = 1_000,
    turn_id: int | None = None,
) -> AudioFrame:
    return AudioFrame(
        pcm=np.zeros(samples, dtype=np.int16),
        sample_rate=sample_rate,
        t_mono_ns=t_mono_ns,
        turn_id=turn_id,
    )


def test_twenty_ms_frame_durations() -> None:
    assert make_frame(320, 16000).duration_ms == pytest.approx(20.0, abs=1e-12)
    assert make_frame(480, 24000).duration_ms == pytest.approx(20.0, abs=1e-12)
    assert make_frame(160, 8000).duration_ms == pytest.approx(20.0, abs=1e-12)
    assert make_frame(960, 48000).duration_ms == pytest.approx(20.0, abs=1e-12)


def test_duration_is_exact_for_arbitrary_lengths() -> None:
    frame = AudioFrame(pcm=np.zeros(1234, dtype=np.int16), sample_rate=16000, t_mono_ns=0)
    assert frame.duration_ms == pytest.approx(1000 * 1234 / 16000, abs=1e-12)


def test_all_allowed_sample_rates_construct() -> None:
    for rate in ALLOWED_SAMPLE_RATES:
        frame = make_frame(samples=rate // 50, sample_rate=rate)
        assert frame.duration_ms == pytest.approx(20.0, abs=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int8])
def test_non_int16_pcm_rejected(dtype: type) -> None:
    with pytest.raises(ValueError, match="int16"):
        AudioFrame(pcm=np.zeros(320, dtype=dtype), sample_rate=16000, t_mono_ns=0)


@pytest.mark.parametrize("shape", [(2, 160), (1, 320), (2, 2, 80)])
def test_non_1d_pcm_rejected(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="1-D"):
        AudioFrame(pcm=np.zeros(shape, dtype=np.int16), sample_rate=16000, t_mono_ns=0)


@pytest.mark.parametrize("rate", [22050, 44100, 0, -16000, 16001])
def test_bad_sample_rate_rejected(rate: int) -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        AudioFrame(pcm=np.zeros(320, dtype=np.int16), sample_rate=rate, t_mono_ns=0)


def test_frame_is_frozen() -> None:
    frame = make_frame()
    with pytest.raises(FrozenInstanceError):
        frame.turn_id = 3  # type: ignore[misc]


def test_turn_id_defaults_to_none_and_is_carried() -> None:
    assert make_frame().turn_id is None
    assert make_frame(turn_id=7).turn_id == 7


def test_frames_compare_by_value_including_pcm() -> None:
    left = AudioFrame(pcm=np.arange(4, dtype=np.int16), sample_rate=16000, t_mono_ns=9, turn_id=1)
    right = AudioFrame(pcm=np.arange(4, dtype=np.int16), sample_rate=16000, t_mono_ns=9, turn_id=1)
    assert left == right
    assert not (left != right)  # noqa: SIM202 - equality must not raise on ndarray fields
    other_pcm = AudioFrame(
        pcm=np.arange(4, dtype=np.int16) + 1, sample_rate=16000, t_mono_ns=9, turn_id=1
    )
    assert left != other_pcm
    assert left != "not a frame"


def test_frame_repr_hides_the_sample_buffer() -> None:
    text = repr(make_frame(320, 16000, turn_id=2))
    assert text == "AudioFrame(samples=320, sample_rate=16000, t_mono_ns=1000, turn_id=2)"


def test_empty_frame_is_allowed() -> None:
    assert make_frame(samples=0).duration_ms == 0.0


def test_tool_call_and_message_shape() -> None:
    call = ToolCall(id="c1", name="find_slots", args_json='{"service": "massage"}')
    message = Message(role="assistant", content="", tool_calls=(call,))
    assert message.tool_calls == (call,)
    assert message.tool_call_id is None
    assert message.interrupted is False
    tool_message = Message(role="tool", content="{}", tool_call_id="c1")
    assert tool_message.tool_call_id == "c1"
    interrupted = Message(role="assistant", content="That works —", interrupted=True)
    assert interrupted.interrupted is True


def test_tool_spec_parameters_is_a_json_schema_mapping() -> None:
    spec = ToolSpec(
        name="get_services",
        description="List services",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    )
    assert spec.parameters["type"] == "object"


def test_vad_events_carry_frame_times() -> None:
    assert SpeechStart(t_mono_ns=10).t_mono_ns == 10
    assert SpeechEnd(t_mono_ns=20).t_mono_ns == 20


def test_asr_event_kinds() -> None:
    partial = ASREvent(kind="partial", text="hel", t_mono_ns=5, turn_id=1)
    final = ASREvent(kind="final", text="hello", t_mono_ns=9, turn_id=1)
    assert partial.kind == "partial"
    assert final.kind == "final"
    assert final.turn_id == 1


def test_asr_event_language_is_optional() -> None:
    plain = ASREvent(kind="final", text="hello", t_mono_ns=9, turn_id=1)
    french = ASREvent(kind="final", text="bonjour", t_mono_ns=9, turn_id=1, language="fr")
    assert plain.language is None
    assert french.language == "fr"


def test_llm_events() -> None:
    assert TextDelta(text="Hi").text == "Hi"
    call = ToolCallEvent(id="c1", name="clinic_faq", args_json='{"q": "hours"}')
    assert call.args_json.startswith("{")
    done = Done(usage={"prompt_tokens": 10, "completion_tokens": 2}, finish_reason="stop")
    assert done.finish_reason == "stop"
    assert done.usage["completion_tokens"] == 2


def test_a_tool_call_can_be_announced_before_it_is_complete() -> None:
    started = ToolCallStarted(name="find_slots")
    assert started.name == "find_slots"
    with pytest.raises(FrozenInstanceError):
        started.name = "other"  # type: ignore[misc]
    assert "ToolCallStarted" in core_types.__all__


def test_tool_error_carries_code_and_message() -> None:
    error = ToolError("booking_not_found", "No booking with that id")
    assert error.code == "booking_not_found"
    assert error.message == "No booking with that id"
    assert "booking_not_found" in str(error)
    assert isinstance(error, Exception)


def test_priority_ordering_is_asr_over_llm_over_tts() -> None:
    assert Priority.ASR > Priority.LLM > Priority.TTS
    assert sorted([Priority.TTS, Priority.ASR, Priority.LLM], reverse=True) == [
        Priority.ASR,
        Priority.LLM,
        Priority.TTS,
    ]


def test_playback_stats_defaults() -> None:
    stats = PlaybackStats()
    assert (stats.played_samples, stats.dropped_samples, stats.queued_samples) == (0, 0, 0)
