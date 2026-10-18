"""SmartTurn: probability range, determinism, feature wiring and event-loop safety.

All tests are ONNX-only (no ``mlx``): CI's ``test-unit`` job has the ``ci``
model profile. Tests that need the pinned model skip with an explicit reason
when it is absent.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray

from duplex.turn.features import whisper_log_mel
from duplex.turn.smart_turn import SmartTurn, default_smart_turn_model_path

requires_model = pytest.mark.skipif(
    not default_smart_turn_model_path().is_file(), reason="model missing: smart-turn"
)


class RecordingSession:
    """Session stub that records the feature matrices handed to ``run``."""

    def __init__(self, probability: float = 0.5) -> None:
        self.probability = probability
        self.features: list[NDArray[np.float32]] = []
        self._lock = threading.Lock()

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, Any]
    ) -> list[NDArray[np.float32]]:
        with self._lock:
            self.features.append(np.array(input_feed["input_features"], copy=True))
        return [np.array([[self.probability]], dtype=np.float32)]


class BlockingSession:
    """Session stub whose ``run`` blocks until the test releases it."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, Any]
    ) -> list[NDArray[np.float32]]:
        self.entered.set()
        assert self.release.wait(timeout=10.0)
        return [np.array([[0.5]], dtype=np.float32)]


def _noise(seconds: float, seed: int = 3) -> NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    return rng.uniform(-0.5, 0.5, round(seconds * 16000)).astype(np.float32)


@requires_model
def test_probabilities_are_deterministic_and_in_range() -> None:
    detector = SmartTurn()
    try:
        for audio in (
            np.zeros(16000, dtype=np.int16),
            np.zeros(0, dtype=np.int16),
            (32767 * _noise(2.0)).astype(np.int16),
        ):
            first = asyncio.run(detector.p_complete(audio))
            second = asyncio.run(detector.p_complete(audio))
            assert 0.0 <= first <= 1.0
            assert first == second
    finally:
        detector.close()


@requires_model
def test_accepts_int16_and_float32() -> None:
    detector = SmartTurn()
    try:
        audio = _noise(2.0)
        as_int16 = np.clip(np.rint(audio * 32768.0), -32768, 32767).astype(np.int16)
        from_int16 = asyncio.run(detector.p_complete(as_int16))
        from_float32 = asyncio.run(detector.p_complete(audio))
        assert 0.0 <= from_int16 <= 1.0
        assert 0.0 <= from_float32 <= 1.0
        assert from_int16 == pytest.approx(from_float32, abs=0.01)
    finally:
        detector.close()


@requires_model
def test_inference_time_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    detector = SmartTurn()
    try:
        with caplog.at_level(logging.INFO, logger="duplex.turn.smart_turn"):
            asyncio.run(detector.p_complete(np.zeros(16000, dtype=np.int16)))
    finally:
        detector.close()
    messages = [record.getMessage() for record in caplog.records]
    assert any("inference" in message and "ms" in message for message in messages), messages


def test_truncation_and_padding_reach_the_session() -> None:
    session = RecordingSession()
    detector = SmartTurn(session=session)
    try:
        long_audio = np.concatenate(
            [np.zeros(16000, dtype=np.int16), np.zeros(16000, dtype=np.int16)]
        )
        long_audio = np.concatenate([long_audio, np.full(16000 * 10, 1000, dtype=np.int16)])
        asyncio.run(detector.p_complete(long_audio))
        short_audio = np.full(8000, 500, dtype=np.int16)
        asyncio.run(detector.p_complete(short_audio))
    finally:
        detector.close()

    assert len(session.features) == 2
    assert session.features[0].shape == (1, 80, 800)
    assert np.array_equal(session.features[0][0], whisper_log_mel(long_audio[-128000:]))
    assert np.array_equal(session.features[1][0], whisper_log_mel(short_audio))


def test_inference_does_not_block_the_event_loop() -> None:
    session = BlockingSession()
    detector = SmartTurn(session=session)
    try:

        async def drive() -> tuple[float, int]:
            task = asyncio.create_task(detector.p_complete(np.zeros(1600, dtype=np.int16)))
            entered = await asyncio.to_thread(session.entered.wait, 2.0)
            assert entered, "inference never reached the session"
            ticks = 0
            for _ in range(20):
                ticks += 1
                await asyncio.sleep(0)
            assert not task.done(), "the loop kept running while inference was blocked"
            session.release.set()
            return await asyncio.wait_for(task, timeout=10.0), ticks

        probability, ticks = asyncio.run(drive())
        assert probability == pytest.approx(0.5)
        assert ticks == 20
    finally:
        detector.close()


def test_missing_model_names_the_pull_command(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="duplex models pull --profile ci"):
        SmartTurn(model_path=tmp_path / "smart-turn.onnx")


def test_close_is_idempotent_and_stops_new_calls() -> None:
    executor = ThreadPoolExecutor(max_workers=1)
    detector = SmartTurn(session=RecordingSession(), executor=executor)
    try:
        assert asyncio.run(detector.p_complete(np.zeros(1600, dtype=np.int16))) == pytest.approx(
            0.5
        )
        detector.close()
        detector.close()
        with pytest.raises(RuntimeError, match="closed"):
            asyncio.run(detector.p_complete(np.zeros(1600, dtype=np.int16)))
    finally:
        executor.shutdown(wait=True)


# -- committed speech fixtures (fixtures/audio) ---------------------------------

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "audio"
requires_fixtures = pytest.mark.skipif(
    not (FIXTURES_DIR / "labels.json").is_file(), reason="speech fixtures missing"
)


def _fixture_clip(name: str) -> NDArray[np.int16]:
    audio, rate = sf.read(FIXTURES_DIR / name, dtype="int16")
    assert rate == 16000
    return np.asarray(audio)


@requires_model
@requires_fixtures
def test_complete_fixture_is_probably_complete() -> None:
    detector = SmartTurn()
    try:
        probability = asyncio.run(detector.p_complete(_fixture_clip("complete.wav")))
    finally:
        detector.close()
    assert probability >= 0.5, probability


@requires_model
@requires_fixtures
def test_incomplete_fixture_is_not_probably_complete() -> None:
    detector = SmartTurn()
    try:
        probability = asyncio.run(detector.p_complete(_fixture_clip("incomplete.wav")))
    finally:
        detector.close()
    assert probability < 0.5, probability
