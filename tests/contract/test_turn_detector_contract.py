"""TurnDetector contract (frozen semantics: probability in [0, 1], async).

Parameterized over :data:`IMPLEMENTATIONS`. The fake's scripted order is its
``expects`` row (the real engine has no script to follow); the range and
call-shape assertions run against every case. The real Smart Turn ONNX engine
skips with an explicit reason when its pinned model file is absent.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import pytest

from duplex.core.protocols import TurnDetector
from duplex.testing.fakes import FakeTurnDetector
from duplex.turn.smart_turn import SmartTurn, default_smart_turn_model_path


@dataclass(frozen=True)
class TurnDetectorCase:
    """One detector plus the scripted values it promises, if any."""

    name: str
    make: Callable[[], TurnDetector]
    expects: Mapping[str, Any] = field(default_factory=dict)


IMPLEMENTATIONS: list[TurnDetectorCase] = [
    TurnDetectorCase(
        "fake",
        lambda: FakeTurnDetector([0.25, 0.75]),
        {"probabilities": (0.25, 0.75, 0.75), "records_calls": True},
    ),
    TurnDetectorCase(
        "smart-turn",
        lambda: (
            SmartTurn()
            if default_smart_turn_model_path().is_file()
            else pytest.skip("model missing: smart-turn")
        ),
        {"probabilities": None, "records_calls": False},
    ),
]


@pytest.fixture(params=IMPLEMENTATIONS, ids=[case.name for case in IMPLEMENTATIONS])
def case(request: pytest.FixtureRequest) -> TurnDetectorCase:
    entry: TurnDetectorCase = request.param
    return entry


@pytest.fixture
def detector(case: TurnDetectorCase) -> TurnDetector:
    return case.make()


async def test_probabilities_are_returned_in_order_and_repeat_the_last(
    case: TurnDetectorCase, detector: TurnDetector
) -> None:
    audio = np.zeros(16000, dtype=np.int16)
    values = [await detector.p_complete(audio) for _ in range(3)]
    assert all(0.0 <= value <= 1.0 for value in values)
    expected = case.expects.get("probabilities")
    if expected is not None:
        assert values == pytest.approx(list(expected))


async def test_accepts_int16_and_float32_audio(
    case: TurnDetectorCase, detector: TurnDetector
) -> None:
    int16 = np.zeros(8000, dtype=np.int16)
    float32 = np.zeros(8000, dtype=np.float32)
    first = await detector.p_complete(int16)
    second = await detector.p_complete(float32)
    assert 0.0 <= first <= 1.0
    assert 0.0 <= second <= 1.0
    if case.expects.get("records_calls"):
        calls = cast("Any", detector).calls
        assert calls[0].dtype == np.int16
        assert calls[1].dtype == np.float32


async def test_result_is_a_probability(detector: TurnDetector) -> None:
    audio = np.zeros(8000, dtype=np.int16)
    for _ in range(3):
        value = await detector.p_complete(audio)
        assert 0.0 <= value <= 1.0


# -- per-implementation expectations (direct fake tests) ---------------------


def test_fake_satisfies_the_turn_detector_protocol() -> None:
    implementation: TurnDetector = FakeTurnDetector()
    assert implementation is not None


def test_fake_scripted_values_must_be_probabilities() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        FakeTurnDetector([1.5])
    with pytest.raises(ValueError, match="at least one"):
        FakeTurnDetector([])
