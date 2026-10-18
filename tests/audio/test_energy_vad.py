"""EnergyVAD: dBFS hysteresis with the frozen frame-time semantics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from duplex.audio.energy_vad import EnergyVAD, EnergyVADConfig
from duplex.core.types import AudioFrame, SpeechEnd, SpeechStart, VADEvent
from duplex.testing.fixtures import noise_frames, silence_frames, tone_frames

#: Fast hysteresis for tests: one 20 ms frame starts a run, one ends it.
FAST = EnergyVADConfig(speech_dbfs=-45.0, exit_dbfs=-50.0, min_speech_ms=20, min_silence_ms=20)


def _amplitude_for_dbfs(dbfs: float) -> int:
    amplitude: float = 32768.0 * 10.0 ** (dbfs / 20.0) * 2.0**0.5
    return round(amplitude)


def _feed(engine: EnergyVAD, frames: Sequence[AudioFrame]) -> list[VADEvent]:
    events: list[VADEvent] = []
    for frame in frames:
        events.extend(engine.process(frame))
    return events


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="exit_dbfs"):
        EnergyVADConfig(speech_dbfs=-60.0, exit_dbfs=-50.0)
    with pytest.raises(ValueError, match="non-negative"):
        EnergyVADConfig(min_silence_ms=-1)


def test_silence_produces_no_events() -> None:
    assert _feed(EnergyVAD(FAST), silence_frames(25, start_ns=0)) == []


def test_noise_below_the_threshold_produces_no_events() -> None:
    engine = EnergyVAD(FAST)
    assert _feed(engine, noise_frames(25, dbfs=-60.0)) == []


def test_tone_burst_events_carry_first_and_last_frame_times() -> None:
    engine = EnergyVAD(FAST)
    frames = [
        *silence_frames(3, start_ns=0),
        *tone_frames(2, amplitude=8000, start_ns=60_000_000),
        *silence_frames(3, start_ns=100_000_000),
    ]
    events = _feed(engine, frames)
    assert events == [SpeechStart(t_mono_ns=60_000_000), SpeechEnd(t_mono_ns=80_000_000)]


def test_run_shorter_than_min_speech_produces_no_events() -> None:
    engine = EnergyVAD(
        EnergyVADConfig(speech_dbfs=-45.0, exit_dbfs=-50.0, min_speech_ms=60, min_silence_ms=20)
    )
    frames = [*silence_frames(3, start_ns=0), *tone_frames(2, amplitude=8000, start_ns=60_000_000)]
    assert _feed(engine, frames) == []


def test_between_exit_and_speech_keeps_the_segment_open() -> None:
    engine = EnergyVAD(FAST)
    faint = _amplitude_for_dbfs(-47.0)  # > exit (-50), < speech (-45)
    frames = [
        *silence_frames(3, start_ns=0),
        *tone_frames(2, amplitude=8000, start_ns=60_000_000),
        *tone_frames(2, amplitude=faint, start_ns=100_000_000),
        *silence_frames(1, start_ns=140_000_000),
    ]
    events = _feed(engine, frames)
    # The faint frames never start a new segment, but they keep the open one
    # alive, so the end time is the last faint frame, not the first one.
    assert events == [SpeechStart(t_mono_ns=60_000_000), SpeechEnd(t_mono_ns=120_000_000)]


def test_exactly_at_the_speech_threshold_counts_as_speech() -> None:
    engine = EnergyVAD(FAST)
    at_threshold = _amplitude_for_dbfs(-45.0)
    frames = [
        *silence_frames(2, start_ns=0),
        *tone_frames(1, amplitude=at_threshold, start_ns=40_000_000),
        *silence_frames(2, start_ns=60_000_000),
    ]
    events = _feed(engine, frames)
    assert events == [SpeechStart(t_mono_ns=40_000_000), SpeechEnd(t_mono_ns=40_000_000)]


def test_reset_replays_the_same_events_and_is_idempotent() -> None:
    engine = EnergyVAD(FAST)
    frames = [
        *silence_frames(3, start_ns=0),
        *tone_frames(2, amplitude=8000, start_ns=60_000_000),
        *silence_frames(3, start_ns=100_000_000),
    ]
    first = _feed(engine, frames)
    engine.reset()
    engine.reset()
    assert _feed(engine, frames) == first


def test_rejects_non_16khz_frames() -> None:
    engine = EnergyVAD(FAST)
    frame = AudioFrame(pcm=np.zeros(480, dtype=np.int16), sample_rate=24000, t_mono_ns=0)
    with pytest.raises(ValueError, match="16000"):
        engine.process(frame)
