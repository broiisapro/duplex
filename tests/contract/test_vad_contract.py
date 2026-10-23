"""VAD contract (frozen semantics: event times are first/last speech frame times).

Both fake modes are cases: a scripted schedule and an energy threshold. The
real engines (Silero ONNX and the energy fallback) join through
:data:`IMPLEMENTATIONS`; the Silero entry injects a scripted ONNX session so
the engine's windowing, hysteresis and timestamp arithmetic are exercised
deterministically (the contract's 40 ms synthetic tone is far from real
speech, so the configs below tighten the run thresholds to the scenario).

Every case is configured so the shared fixture produces the same start/end
times; those exact times are the case's ``expects`` row, never a constant in
an invariant test.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from duplex.audio.energy_vad import EnergyVAD, EnergyVADConfig
from duplex.audio.vad import ScriptedOnnxSession, SileroVAD, VADConfig
from duplex.core.protocols import VADEngine
from duplex.core.types import AudioFrame, SpeechEnd, SpeechStart, VADEvent
from duplex.testing.fakes import FakeVAD
from duplex.testing.fixtures import silence_frames, tone_frames

#: The scripted mode emits SpeechStart on call 3 and SpeechEnd on call 5.
VAD_SCRIPT: list[tuple[int, VADEvent]] = [
    (3, SpeechStart(t_mono_ns=60_000_000)),
    (5, SpeechEnd(t_mono_ns=80_000_000)),
]


@dataclass(frozen=True)
class VADCase:
    """One VAD implementation and the times its configuration must produce."""

    name: str
    make: Callable[[], VADEngine]
    expects: Mapping[str, Any] = field(default_factory=dict)


IMPLEMENTATIONS: list[VADCase] = [
    VADCase(
        "fake-scripted",
        lambda: FakeVAD(script=VAD_SCRIPT),
        {"start_ns": 60_000_000, "end_ns": 80_000_000},
    ),
    VADCase(
        "fake-energy",
        lambda: FakeVAD(energy_threshold=3000),
        {"start_ns": 60_000_000, "end_ns": 80_000_000},
    ),
    VADCase(
        "energy-vad",
        lambda: EnergyVAD(
            config=EnergyVADConfig(
                speech_dbfs=-45.0, exit_dbfs=-50.0, min_speech_ms=20, min_silence_ms=20
            )
        ),
        {"start_ns": 60_000_000, "end_ns": 80_000_000},
    ),
    VADCase(
        "silero-vad",
        lambda: SileroVAD(
            config=VADConfig(exit_threshold=0.25, min_speech_ms=32, min_silence_ms=32),
            session=ScriptedOnnxSession([0.1, 0.1, 0.9, 0.2, 0.1]),
        ),
        {"start_ns": 60_000_000, "end_ns": 80_000_000},
    ),
]


@pytest.fixture(params=IMPLEMENTATIONS, ids=[case.name for case in IMPLEMENTATIONS])
def case(request: pytest.FixtureRequest) -> VADCase:
    entry: VADCase = request.param
    return entry


@pytest.fixture
def vad(case: VADCase) -> VADEngine:
    return case.make()


def speech_like_frames() -> list[AudioFrame]:
    """Three silence frames, two loud frames, then three silence frames.

    Frame times run 0, 20, …, 140 ms; the loud frames are at 60 ms and 80 ms,
    so the frozen semantics expect ``SpeechStart(60 ms)`` and ``SpeechEnd(80 ms)``.
    """
    frames = silence_frames(3, start_ns=0)
    frames += tone_frames(2, amplitude=8000, start_ns=60_000_000)
    frames += silence_frames(3, start_ns=100_000_000)
    return frames


def test_speech_start_and_end_carry_the_frame_times(case: VADCase, vad: VADEngine) -> None:
    events: list[VADEvent] = []
    for frame in speech_like_frames():
        events.extend(vad.process(frame))
    expected = [
        SpeechStart(t_mono_ns=case.expects["start_ns"]),
        SpeechEnd(t_mono_ns=case.expects["end_ns"]),
    ]
    assert events == expected


def test_leading_silence_produces_no_events(vad: VADEngine) -> None:
    # Every case is silent for the first three frames (the scripted mode's
    # first event fires on call 3, the energy modes need a loud frame).
    for frame in silence_frames(3, start_ns=0):
        assert vad.process(frame) == []


def test_process_returns_a_list_of_events(vad: VADEngine) -> None:
    for frame in speech_like_frames():
        result = vad.process(frame)
        assert isinstance(result, list)
        for event in result:
            assert isinstance(event, (SpeechStart, SpeechEnd))


def test_reset_replays_the_same_events(vad: VADEngine) -> None:
    frames = speech_like_frames()
    first: list[VADEvent] = []
    for frame in frames:
        first.extend(vad.process(frame))
    vad.reset()
    second: list[VADEvent] = []
    for frame in frames:
        second.extend(vad.process(frame))
    assert first == second


def test_reset_is_idempotent(vad: VADEngine) -> None:
    vad.reset()
    vad.reset()
    assert vad.process(silence_frames(1, start_ns=0)[0]) == []


# -- per-implementation expectations (direct fake tests) ---------------------


def test_fake_satisfies_the_vad_protocol() -> None:
    engine: VADEngine = FakeVAD()
    assert engine is not None


def test_fake_energy_mode_requires_a_peak_at_or_above_the_threshold() -> None:
    engine = FakeVAD(energy_threshold=3000)
    quiet = AudioFrame(pcm=np.full(320, 2999, dtype=np.int16), sample_rate=16000, t_mono_ns=0)
    loud = AudioFrame(
        pcm=np.full(320, 3000, dtype=np.int16), sample_rate=16000, t_mono_ns=20_000_000
    )
    assert engine.process(quiet) == []
    assert engine.process(loud) == [SpeechStart(t_mono_ns=20_000_000)]
