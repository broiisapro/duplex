"""TTSEngine contract (frozen semantics: 480-sample 24 kHz frames, cancel between).

Parameterized over :data:`IMPLEMENTATIONS`; Kokoro carries the ``mlx`` marker.
The exact per-word audio is a FakeTTS promise and lives in its ``expects`` row;
the real engine only promises the frame shape, determinism within one LSB and
the preset-voice rule. The PRD section 12 named test lives in
``tests/tts/test_tts_contract.py``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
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


async def _close_engine(engine: TTSEngine) -> None:
    """Close an engine that owns a model host (the fake owns nothing)."""
    closer = getattr(engine, "aclose", None)
    if closer is not None:
        await closer()


@dataclass(frozen=True)
class TTSCase:
    """One TTS engine plus its scripted/audible expectations."""

    name: str
    make: Callable[[], TTSEngine]
    expects: Mapping[str, Any] = field(default_factory=dict)
    close: Callable[[TTSEngine], Awaitable[None]] | None = None
    marks: tuple[Any, ...] = ()


IMPLEMENTATIONS: list[TTSCase] = [
    TTSCase(
        "fake",
        FakeTTS,
        {
            "samples_per_word": 1440,  # 60 ms at 24 kHz
            "frames_per_word": 3,
            "max_sample_delta": 0,
            "voices": list(FAKE_TTS_VOICES),
        },
    ),
    TTSCase(
        "kokoro",
        KokoroTTS,
        {"samples_per_word": None, "max_sample_delta": 1, "voices": None},
        close=_close_engine,
        marks=(pytest.mark.mlx,),
    ),
]


@pytest.fixture(
    params=[pytest.param(case, id=case.name, marks=case.marks) for case in IMPLEMENTATIONS]
)
def case(request: pytest.FixtureRequest) -> TTSCase:
    entry: TTSCase = request.param
    return entry


@pytest.fixture
async def tts(case: TTSCase) -> AsyncIterator[TTSEngine]:
    engine = case.make()
    try:
        yield engine
    finally:
        if case.close is not None:
            await case.close(engine)


async def collect(iterator: AsyncIterator[AudioFrame]) -> list[AudioFrame]:
    return [frame async for frame in iterator]


async def test_frames_are_exactly_480_samples_at_24khz(tts: TTSEngine) -> None:
    frames = await collect(tts.synthesize("one two three", "af_heart", CancelToken()))
    assert frames
    for frame in frames:
        assert frame.sample_rate == 24000
        assert frame.pcm.dtype == np.int16
        assert len(frame.pcm) == 480
        assert frame.duration_ms == pytest.approx(20.0, abs=1e-9)


async def test_total_audio_matches_the_engine_promise(case: TTSCase, tts: TTSEngine) -> None:
    samples_per_word = case.expects.get("samples_per_word")
    if samples_per_word is None:
        pytest.skip("this engine has no fixed samples-per-word promise")
    frames = await collect(tts.synthesize("one two three four", "af_heart", CancelToken()))
    total_samples = sum(len(frame.pcm) for frame in frames)
    assert total_samples == 4 * samples_per_word
    frames_per_word = case.expects["frames_per_word"]
    assert len(frames) == 4 * frames_per_word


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


async def test_audio_is_deterministic(case: TTSCase, tts: TTSEngine) -> None:
    first = await collect(tts.synthesize("hello there", "af_heart", CancelToken()))
    second = await collect(tts.synthesize("hello there", "af_heart", CancelToken()))
    assert len(first) == len(second)
    max_delta = case.expects["max_sample_delta"]
    for left, right in zip(first, second, strict=True):
        if np.array_equal(left.pcm, right.pcm):
            continue
        delta = np.abs(left.pcm.astype(np.int32) - right.pcm.astype(np.int32))
        assert int(delta.max()) <= max_delta, f"max sample delta {int(delta.max())}"


def test_voices_are_preset_ids(case: TTSCase, tts: TTSEngine) -> None:
    voices = tts.voices()
    assert voices
    assert all(isinstance(voice, str) and voice for voice in voices)
    assert len(set(voices)) == len(voices)
    assert tts.voices() == voices  # stable
    expected = case.expects.get("voices")
    if expected is not None:
        assert voices == expected


def test_sample_rate_class_attribute_is_24k(tts: TTSEngine) -> None:
    assert tts.sample_rate == 24000


# -- per-implementation expectations (direct fake tests) ---------------------


def test_fake_satisfies_the_tts_protocol() -> None:
    implementation: TTSEngine = FakeTTS()
    assert implementation.sample_rate == 24000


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
