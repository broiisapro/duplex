"""End-to-end endpointing on the committed speech fixtures.

Frames of a real clip go through the real Silero VAD into the real endpointer
with the real Smart Turn detector, driven by a ``FakeClock`` that advances with
the frame stream. ``complete.wav`` must commit semantically on the detector's
probability; ``incomplete.wav`` must fall through to the silence cap. ONNX
only, no ``mlx`` marker: CI's ``test-unit`` job has the ``ci`` model profile.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from duplex.audio.frames import frames_from_pcm
from duplex.audio.vad import SileroVAD, default_silero_model_path
from duplex.core.clock import FakeClock
from duplex.turn.endpointer import EndOfTurn, Endpointer
from duplex.turn.smart_turn import SmartTurn, default_smart_turn_model_path

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "audio"
FRAME_MS = 20

requires_fixtures = pytest.mark.skipif(
    not (FIXTURES_DIR / "labels.json").is_file(), reason="speech fixtures missing"
)
requires_models = pytest.mark.skipif(
    not default_silero_model_path().is_file() or not default_smart_turn_model_path().is_file(),
    reason="model missing: silero-vad / smart-turn",
)


async def _settle(clock: FakeClock, rounds: int = 8) -> None:
    for _ in range(rounds):
        await clock.settle()
        await asyncio.sleep(0)


async def _run_clip(name: str) -> EndOfTurn:
    audio, rate = sf.read(FIXTURES_DIR / name, dtype="int16")
    assert rate == 16000
    pcm = np.asarray(audio)

    clock = FakeClock()
    vad = SileroVAD()
    detector = SmartTurn()
    endpoint = Endpointer(detector, clock)
    consumer = asyncio.create_task(endpoint.next_end_of_turn())
    try:
        for frame in frames_from_pcm(pcm, 16000, 0):
            clock.advance(FRAME_MS)
            endpoint.on_frame(frame)
            for event in vad.process(frame):
                endpoint.on_vad(event)
            await _settle(clock)
            if consumer.done():
                break
            # The detector runs on a real thread. Give it real time between
            # clock steps, otherwise the FakeClock reaches the cap before the
            # inference finishes and the semantic path is never observed.
            await asyncio.sleep(0.001)
        for _ in range(200):  # keep the clock moving until the decision lands
            if consumer.done():
                break
            clock.advance(FRAME_MS)
            await _settle(clock)
            await asyncio.sleep(0.002)
        return await asyncio.wait_for(consumer, timeout=5.0)
    finally:
        detector.close()
        if not consumer.done():
            consumer.cancel()
            with pytest.raises(asyncio.CancelledError):
                await consumer


def _label(name: str, field: str) -> float:
    data = json.loads((FIXTURES_DIR / "labels.json").read_text(encoding="utf-8"))
    value = data["files"][name][field]
    assert value is not None
    return float(value)


@requires_fixtures
@requires_models
def test_complete_clip_decides_semantically() -> None:
    decision = asyncio.run(_run_clip("complete.wav"))
    assert decision.reason == "semantic"
    assert decision.p_complete is not None
    assert decision.p_complete >= 0.5
    assert decision.decided_ns >= decision.speech_end_ns + 200_000_000
    assert decision.turn_audio.size > 0
    start_delta_ms = decision.speech_start_ns / 1_000_000 - _label(
        "complete.wav", "speech_start_ms"
    )
    assert abs(start_delta_ms) <= 40.0, start_delta_ms


@requires_fixtures
@requires_models
def test_incomplete_clip_falls_through_to_the_cap() -> None:
    decision = asyncio.run(_run_clip("incomplete.wav"))
    assert decision.reason == "cap"
    assert decision.p_complete is not None
    assert decision.p_complete < 0.5
    assert decision.decided_ns >= decision.speech_end_ns + 1_500_000_000
