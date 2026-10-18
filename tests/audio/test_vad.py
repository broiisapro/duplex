"""SileroVAD: hysteresis, timestamp arithmetic and ONNX plumbing.

Deterministic tests inject a scripted ONNX session so every event timestamp is
pinned to the input frame that contains the window boundary. The tests that
load the real pinned model are skipped with an explicit reason when the model
file is absent (CI pulls the ``ci`` profile, so they run there).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from duplex.audio.vad import (
    CONTEXT_SAMPLES,
    STATE_SHAPE,
    WINDOW_SAMPLES,
    ScriptedOnnxSession,
    SileroVAD,
    VADConfig,
    default_silero_model_path,
)
from duplex.core.types import AudioFrame, SpeechEnd, SpeechStart, VADEvent
from duplex.testing.fixtures import noise_frames, silence_frames, tone_frames

requires_model = pytest.mark.skipif(
    not default_silero_model_path().is_file(), reason="model missing: silero-vad"
)


def _engine(
    probabilities: Sequence[float], config: VADConfig
) -> tuple[SileroVAD, ScriptedOnnxSession]:
    session = ScriptedOnnxSession(probabilities)
    return SileroVAD(config=config, session=session), session


def _scenario_frames() -> list[AudioFrame]:
    """4 silence frames, 6 tone frames, 4 silence frames (280 ms total)."""
    return [
        *silence_frames(4, start_ns=0),
        *tone_frames(6, start_ns=80_000_000, amplitude=8000),
        *silence_frames(4, start_ns=200_000_000),
    ]


def _feed(engine: SileroVAD, frames: Sequence[AudioFrame]) -> list[VADEvent]:
    events: list[VADEvent] = []
    for frame in frames:
        events.extend(engine.process(frame))
    return events


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="thresholds"):
        VADConfig(speech_threshold=0.3, exit_threshold=0.5)
    with pytest.raises(ValueError, match="thresholds"):
        VADConfig(speech_threshold=1.5)
    with pytest.raises(ValueError, match="non-negative"):
        VADConfig(min_speech_ms=-1)
    with pytest.raises(ValueError, match="non-negative"):
        VADConfig(min_silence_ms=-1)


def test_hysteresis_start_and_end_are_timestamped_at_window_frames() -> None:
    # Windows complete at frames 2, 3, 4, 6, 7, 9, 11, 12; the first speech
    # window [1024, 1536) starts in frame 3 (60 ms) and the last speech window
    # [2560, 3072) ends in frame 9 (180 ms).
    probabilities = [0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1]
    engine, session = _engine(
        probabilities,
        VADConfig(speech_threshold=0.5, exit_threshold=0.35, min_speech_ms=64, min_silence_ms=64),
    )
    events = _feed(engine, _scenario_frames())

    assert events == [SpeechStart(t_mono_ns=60_000_000), SpeechEnd(t_mono_ns=180_000_000)]
    assert session.calls == 8  # 14 frames x 320 samples -> 8 whole windows


def test_run_shorter_than_min_speech_produces_no_events() -> None:
    probabilities = [0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1]
    engine, _ = _engine(probabilities, VADConfig(min_speech_ms=64, min_silence_ms=64))
    assert _feed(engine, _scenario_frames()) == []


def test_probability_between_exit_and_speech_keeps_the_segment_open() -> None:
    # One speech window starts the segment (min_speech 32 ms); the 0.4 window
    # is above the 0.35 exit threshold, so the segment continues; the two
    # 0.1 windows (64 ms) end it at the last >= exit window's boundary.
    probabilities = [0.1, 0.1, 0.9, 0.4, 0.1, 0.1, 0.1, 0.1]
    engine, _ = _engine(
        probabilities,
        VADConfig(speech_threshold=0.5, exit_threshold=0.35, min_speech_ms=32, min_silence_ms=64),
    )
    events = _feed(engine, _scenario_frames())

    # Window [1536, 2048) (the 0.4 window) ends in frame 6 (120 ms).
    assert events == [SpeechStart(t_mono_ns=60_000_000), SpeechEnd(t_mono_ns=120_000_000)]


def test_silence_produces_nothing_and_reset_replays_identically() -> None:
    probabilities = [0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1]
    engine, session = _engine(probabilities, VADConfig(min_speech_ms=64, min_silence_ms=64))
    frames = _scenario_frames()
    first = _feed(engine, frames)
    assert first == [SpeechStart(t_mono_ns=60_000_000), SpeechEnd(t_mono_ns=180_000_000)]

    engine.reset()
    second = _feed(engine, frames)
    assert second == first
    # The first window after reset sees a zeroed context and state again.
    assert np.array_equal(session.inputs[session.calls // 2][0, :CONTEXT_SAMPLES], np.zeros(64))
    assert np.array_equal(session.feeds[session.calls // 2]["state"], np.zeros(STATE_SHAPE))


def test_engine_carries_state_and_context_between_windows() -> None:
    probabilities = [0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1]
    engine, session = _engine(probabilities, VADConfig(min_speech_ms=64, min_silence_ms=64))
    _feed(engine, _scenario_frames())

    assert session.calls >= 2
    second = session.feeds[1]
    assert np.array_equal(second["state"], np.full(STATE_SHAPE, 1.0, dtype=np.float32))
    assert np.array_equal(second["sr"], np.array(16000, dtype=np.int64))
    assert second["sr"].dtype == np.int64
    first_input = session.inputs[0]
    assert first_input.shape == (1, WINDOW_SAMPLES + CONTEXT_SAMPLES)
    assert np.array_equal(first_input[0, :CONTEXT_SAMPLES], np.zeros(CONTEXT_SAMPLES))
    assert np.allclose(session.inputs[1][0, :CONTEXT_SAMPLES], first_input[0, -CONTEXT_SAMPLES:])


def test_rejects_non_16khz_frames() -> None:
    engine, _ = _engine([0.1], VADConfig())
    frame = AudioFrame(pcm=np.zeros(480, dtype=np.int16), sample_rate=24000, t_mono_ns=0)
    with pytest.raises(ValueError, match="16000"):
        engine.process(frame)


def test_missing_model_names_the_pull_command(tmp_path: Path) -> None:
    missing = tmp_path / "silero_vad.onnx"
    with pytest.raises(FileNotFoundError, match="duplex models pull --profile ci"):
        SileroVAD(model_path=missing)


@requires_model
def test_real_model_is_silent_on_silence() -> None:
    engine = SileroVAD()
    assert _feed(engine, silence_frames(100, start_ns=0)) == []


@requires_model
def test_real_model_has_no_speech_start_on_white_noise() -> None:
    engine = SileroVAD()
    events = _feed(engine, noise_frames(200, dbfs=-30.0, seed=7))
    assert not any(isinstance(event, SpeechStart) for event in events)


@requires_model
@pytest.mark.slow
def test_cpu_cost_is_below_one_millisecond_per_window() -> None:
    """CPU cost per 512-sample window, measured in process CPU time.

    Wall time on a shared, heavily loaded machine says more about the
    scheduler than about the model, so the budget is asserted against
    ``time.process_time()``: 10 s of audio is 312 windows.
    """
    frames = noise_frames(500, dbfs=-30.0)
    windows = len(frames) * 320 // WINDOW_SAMPLES
    assert windows >= 300
    engine = SileroVAD()
    start = time.process_time()
    _feed(engine, frames)
    cpu_per_window = (time.process_time() - start) / windows
    assert cpu_per_window < 0.001
