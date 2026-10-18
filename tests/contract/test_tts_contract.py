"""TTSEngine contract (frozen semantics: 480-sample 24 kHz frames, cancel between).

Parameterized over :data:`IMPLEMENTATIONS`; Kokoro joins later behind the
``mlx`` marker. The PRD section 12 named test lives in
``tests/tts/test_tts_contract.py``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any

import numpy as np
import pytest

from duplex.core.cancel import CancelToken
from duplex.core.clock import FakeClock
from duplex.core.protocols import TTSEngine
from duplex.core.types import AudioFrame
from duplex.testing.fakes import FAKE_TTS_VOICES, FakeTTS
from duplex.testing.fixtures import drain
from duplex.tts.kokoro_mlx import KokoroTTS

IMPLEMENTATIONS: list[tuple[str, Any]] = [
    ("fake", FakeTTS),
    (
        "kokoro",
        pytest.param(lambda: KokoroTTS(), marks=pytest.mark.mlx),
    ),
]


@pytest.fixture(
    params=[factory for _, factory in IMPLEMENTATIONS], ids=[name for name, _ in IMPLEMENTATIONS]
)
def tts(request: pytest.FixtureRequest) -> TTSEngine:
    factory: Callable[[], TTSEngine] = request.param
    return factory()


async def collect(iterator: AsyncIterator[AudioFrame]) -> list[AudioFrame]:
    return [frame async for frame in iterator]


def test_fake_satisfies_the_tts_protocol() -> None:
    implementation: TTSEngine = FakeTTS()
    assert implementation.sample_rate == 24000


async def test_frames_are_exactly_480_samples_at_24khz(tts: TTSEngine) -> None:
    frames = await collect(tts.synthesize("one two three", "af_heart", CancelToken()))
    assert frames
    for frame in frames:
        assert frame.sample_rate == 24000
        assert frame.pcm.dtype == np.int16
        assert len(frame.pcm) == 480
        assert frame.duration_ms == pytest.approx(20.0, abs=1e-9)


async def test_total_audio_is_60ms_per_word(tts: TTSEngine) -> None:
    if not isinstance(tts, FakeTTS):
        pytest.skip("a fixed 60 ms per word is a FakeTTS behaviour; real engines vary")
    frames = await collect(tts.synthesize("one two three four", "af_heart", CancelToken()))
    total_samples = sum(len(frame.pcm) for frame in frames)
    assert total_samples == 4 * 1440  # 60 ms at 24 kHz per word
    assert len(frames) == 12  # 1440 samples is exactly three 480-sample frames


async def test_text_without_words_yields_no_audio(tts: TTSEngine) -> None:
    assert await collect(tts.synthesize("", "af_heart", CancelToken())) == []
    assert await collect(tts.synthesize("   ", "af_heart", CancelToken())) == []


async def test_cancel_is_checked_between_frames(tts: TTSEngine) -> None:
    cancel = CancelToken()
    frames: list[AudioFrame] = []
    async for frame in tts.synthesize("one two three", "af_heart", cancel):
        frames.append(frame)
        cancel.set()
    assert len(frames) == 1
    assert len(frames[0].pcm) == 480


async def test_audio_is_deterministic(tts: TTSEngine) -> None:
    first = await collect(tts.synthesize("hello there", "af_heart", CancelToken()))
    second = await collect(tts.synthesize("hello there", "af_heart", CancelToken()))
    assert len(first) == len(second)
    for left, right in zip(first, second, strict=True):
        if not np.array_equal(left.pcm, right.pcm):
            # Real engines may differ by one LSB on a handful of samples from
            # Metal's non-deterministic float reduction order.
            delta = np.abs(left.pcm.astype(np.int32) - right.pcm.astype(np.int32))
            assert int(delta.max()) <= 1, f"max sample delta {int(delta.max())}"


def test_voices_are_preset_ids(tts: TTSEngine) -> None:
    voices = tts.voices()
    assert voices
    assert all(isinstance(voice, str) and voice for voice in voices)
    assert len(set(voices)) == len(voices)
    assert tts.voices() == voices  # stable


def test_sample_rate_class_attribute_is_24k(tts: TTSEngine) -> None:
    assert tts.sample_rate == 24000


def test_fake_rejects_an_unknown_voice() -> None:
    with pytest.raises(ValueError, match="unknown voice"):
        FakeTTS().synthesize("hello", "not_a_voice", CancelToken())


async def test_fake_zero_pads_the_last_frame() -> None:
    tts = FakeTTS(ms_per_word=45.0)  # 2 words -> 90 ms -> 2160 samples -> 4.5 frames
    frames = await collect(tts.synthesize("one two", "af_heart", CancelToken()))
    assert len(frames) == 5
    assert np.any(frames[-1].pcm[:240] != 0)
    assert np.all(frames[-1].pcm[240:] == 0)  # zero-padded tail
    assert all(len(frame.pcm) == 480 for frame in frames)


async def test_fake_frame_delay_runs_on_the_injected_clock() -> None:
    clock = FakeClock()
    tts = FakeTTS(frame_delay_ms=5.0, clock=clock)
    frames: list[AudioFrame] = []

    async def consume() -> None:
        await drain(tts.synthesize("one", "af_heart", CancelToken()), frames)

    task = asyncio.create_task(consume())
    await clock.settle()
    assert frames == []
    clock.advance(5)
    await clock.settle()
    assert len(frames) == 1
    clock.advance(5)
    await clock.settle()
    assert len(frames) == 2
    clock.advance(5)
    await clock.settle()
    await asyncio.wait_for(task, timeout=1.0)
    assert len(frames) == 3  # "one" is 60 ms: three frames


def test_fake_voices_match_the_documented_allowlist_subset() -> None:
    assert FakeTTS().voices() == list(FAKE_TTS_VOICES)
