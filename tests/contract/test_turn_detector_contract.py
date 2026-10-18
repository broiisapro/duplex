"""TurnDetector contract (frozen semantics: probability in [0, 1], async).

Parameterized over :data:`IMPLEMENTATIONS`; Smart Turn ONNX joins later behind
its marker.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from duplex.core.protocols import TurnDetector
from duplex.testing.fakes import FakeTurnDetector

IMPLEMENTATIONS: list[tuple[str, Callable[[], TurnDetector]]] = [
    ("fake", lambda: FakeTurnDetector([0.25, 0.75])),
]


@pytest.fixture(
    params=[factory for _, factory in IMPLEMENTATIONS], ids=[name for name, _ in IMPLEMENTATIONS]
)
def detector(request: pytest.FixtureRequest) -> TurnDetector:
    factory: Callable[[], TurnDetector] = request.param
    return factory()


def test_fake_satisfies_the_turn_detector_protocol() -> None:
    implementation: TurnDetector = FakeTurnDetector()
    assert implementation is not None


async def test_probabilities_are_returned_in_order_and_repeat_the_last(
    detector: TurnDetector,
) -> None:
    audio = np.zeros(16000, dtype=np.int16)
    assert await detector.p_complete(audio) == pytest.approx(0.25)
    assert await detector.p_complete(audio) == pytest.approx(0.75)
    assert await detector.p_complete(audio) == pytest.approx(0.75)


async def test_accepts_int16_and_float32_audio(detector: TurnDetector) -> None:
    int16 = np.zeros(8000, dtype=np.int16)
    float32 = np.zeros(8000, dtype=np.float32)
    await detector.p_complete(int16)
    await detector.p_complete(float32)
    assert isinstance(detector, FakeTurnDetector)
    assert detector.calls[0].dtype == np.int16
    assert detector.calls[1].dtype == np.float32


async def test_result_is_a_probability(detector: TurnDetector) -> None:
    audio = np.zeros(8000, dtype=np.int16)
    for _ in range(3):
        value = await detector.p_complete(audio)
        assert 0.0 <= value <= 1.0


def test_scripted_values_must_be_probabilities() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        FakeTurnDetector([1.5])
    with pytest.raises(ValueError, match="at least one"):
        FakeTurnDetector([])
