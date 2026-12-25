"""Turns cut close to the speech still get a transcript (real model).

A live turn starts when voice detection notices the caller, so its audio begins
in the middle of a sound. Decoded as it is, such a turn can come back empty even
though every word but the first is clearly there. Which cuts fail looks random:
120 ms into ``hours.wav`` fails and 80 ms doesn't. So this covers several cuts
that used to fail, with and without quiet after the last word.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from duplex.asr.normalize import normalize_en
from duplex.asr.parakeet import ParakeetASR
from duplex.audio import phone_quality
from duplex.core.types import ASREvent
from duplex.testing.fixtures import drain, frames_from_pcm

pytestmark = [pytest.mark.mlx]

AUDIO = Path(__file__).parents[2] / "fixtures" / "audio"
SAMPLES_PER_MS = 16


def cut(name: str, *, start_ms: int, after_ms: int) -> np.ndarray:
    """``name`` from ``start_ms`` after its first sound to ``after_ms`` after its last."""
    pcm, rate = sf.read(AUDIO / f"{name}.wav", dtype="int16")
    assert rate == 16000
    sound = np.flatnonzero(np.abs(pcm) > 330)
    first, last = int(sound[0]), int(sound[-1]) + 1
    return np.asarray(pcm[first + start_ms * SAMPLES_PER_MS : last + after_ms * SAMPLES_PER_MS])


@pytest.fixture
async def engine() -> AsyncIterator[ParakeetASR]:
    asr = ParakeetASR()
    yield asr
    await asr.aclose()


async def transcribe(engine: ParakeetASR, pcm: np.ndarray) -> ASREvent:
    """Stream ``pcm`` as 20 ms frames and return the final, as a session does."""
    stream = engine.open("short-turn")
    received: list[ASREvent] = []
    task = asyncio.create_task(drain(stream.events(), received))
    frames = frames_from_pcm(pcm, 16000, start_ns=1_000)
    for frame in frames:
        await stream.push(frame)
    final = await stream.finalize()
    await stream.aclose()
    await asyncio.wait_for(task, timeout=5.0)
    assert final.t_mono_ns == frames[-1].t_mono_ns
    return final


async def test_speech_cut_at_both_ends_is_transcribed(engine: ParakeetASR) -> None:
    cases = [
        ("hours", 0, 0, "hours"),
        ("hours", 120, 0, "hours"),
        ("hours", 120, 300, "hours"),
        ("hours", 200, 400, "hours"),
        ("complete", 160, 0, "appointment"),
        ("complete", 200, 300, "appointment"),
    ]
    missed = {}
    for name, start_ms, after_ms, word in cases:
        final = await transcribe(engine, cut(name, start_ms=start_ms, after_ms=after_ms))
        if word not in normalize_en(final.text).split():
            missed[name, start_ms, after_ms] = final.text
    assert missed == {}


async def test_phone_quality_speech_gives_the_same_words(engine: ParakeetASR) -> None:
    """A phone line carries nothing above 4 kHz, and rounds what it does carry."""
    for name in ("book_tuesday", "hours", "complete"):
        clip = cut(name, start_ms=0, after_ms=300)
        normal = await transcribe(engine, clip)
        phone = await transcribe(engine, phone_quality(clip, 16000))
        assert normalize_en(phone.text) == normalize_en(normal.text) != ""


@pytest.mark.parametrize(
    ("name", "ms", "said"),
    # These became "... on the first time." and "I don't know."
    [("complete", 2296, "i'd like to book an appointment on"), ("incomplete", 911, "i")],
)
async def test_a_sentence_that_breaks_off_gets_no_made_up_ending(
    engine: ParakeetASR, name: str, ms: int, said: str
) -> None:
    pcm, _ = sf.read(AUDIO / f"{name}.wav", dtype="int16")
    text = await engine._decode([pcm[: ms * SAMPLES_PER_MS]], partial=False)
    assert normalize_en(text) == said
