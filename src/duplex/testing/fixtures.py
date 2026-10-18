"""Pytest fixtures and audio generators for deterministic Duplex tests.

Everything here is pure and seeded: frames are exactly 20 ms, generators are
``numpy``-only and the ``fake_clock`` fixture returns a fresh
:class:`~duplex.core.clock.FakeClock`. Import the fixtures directly
(``from duplex.testing.fixtures import fake_clock``) or the helpers as plain
functions.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Final

import numpy as np
import pytest
from numpy.typing import NDArray

from duplex.core.clock import FakeClock
from duplex.core.types import AudioFrame

#: Frame length used everywhere: 20 ms.
FRAME_MS: Final = 20.0
#: Seed for the deterministic noise generator.
DEFAULT_SEED: Final = 1234
#: Amplitude that corresponds to 0 dBFS for int16 audio.
FULL_SCALE: Final = 32767.0


def samples_for_ms(ms: float, sample_rate: int) -> int:
    """Sample count for ``ms`` milliseconds at ``sample_rate``."""
    return round(ms * sample_rate / 1000.0)


def dbfs_to_amplitude(dbfs: float) -> float:
    """Convert dBFS to a linear amplitude in [0, 1] (0 dBFS is full scale)."""
    return float(10.0 ** (dbfs / 20.0))


def silence_pcm(n_samples: int) -> NDArray[np.int16]:
    """``n_samples`` samples of digital silence."""
    return np.zeros(n_samples, dtype=np.int16)


def tone_pcm(
    n_samples: int,
    *,
    freq_hz: float = 440.0,
    sample_rate: int = 16000,
    amplitude: int = 8000,
    start_sample: int = 0,
) -> NDArray[np.int16]:
    """A deterministic sine tone, continuous from ``start_sample``."""
    indices = np.arange(start_sample, start_sample + n_samples, dtype=np.float64)
    return np.round(amplitude * np.sin(2.0 * np.pi * freq_hz * indices / sample_rate)).astype(
        np.int16
    )


def white_noise_pcm(
    n_samples: int,
    *,
    dbfs: float = -30.0,
    seed: int = DEFAULT_SEED,
) -> NDArray[np.int16]:
    """Seeded white noise whose RMS sits at ``dbfs``."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n_samples)
    target_rms = dbfs_to_amplitude(dbfs) * FULL_SCALE
    rms = float(np.sqrt(np.mean(noise**2))) if n_samples else 0.0
    if rms > 0:
        noise *= target_rms / rms
    return np.clip(np.round(noise), -32768, 32767).astype(np.int16)


def frames_from_pcm(
    pcm: NDArray[np.int16],
    sample_rate: int,
    *,
    start_ns: int = 0,
    turn_id: int | None = None,
) -> list[AudioFrame]:
    """Split ``pcm`` into 20 ms frames; the last frame is zero-padded.

    Frame ``i`` carries ``t_mono_ns = start_ns + i * 20 ms``.
    """
    frame_samples = samples_for_ms(FRAME_MS, sample_rate)
    frames: list[AudioFrame] = []
    for index, offset in enumerate(range(0, len(pcm), frame_samples)):
        chunk = pcm[offset : offset + frame_samples]
        if len(chunk) < frame_samples:
            chunk = np.concatenate([chunk, np.zeros(frame_samples - len(chunk), dtype=np.int16)])
        frames.append(
            AudioFrame(
                pcm=chunk,
                sample_rate=sample_rate,
                t_mono_ns=start_ns + index * round(FRAME_MS * 1_000_000),
                turn_id=turn_id,
            )
        )
    return frames


def silence_frames(
    count: int,
    *,
    sample_rate: int = 16000,
    start_ns: int = 0,
    turn_id: int | None = None,
) -> list[AudioFrame]:
    """``count`` 20 ms frames of silence."""
    return frames_from_pcm(
        silence_pcm(samples_for_ms(FRAME_MS, sample_rate) * count),
        sample_rate,
        start_ns=start_ns,
        turn_id=turn_id,
    )


def tone_frames(
    count: int,
    *,
    freq_hz: float = 440.0,
    sample_rate: int = 16000,
    amplitude: int = 8000,
    start_ns: int = 0,
    turn_id: int | None = None,
) -> list[AudioFrame]:
    """``count`` 20 ms frames of a continuous sine tone."""
    frame_samples = samples_for_ms(FRAME_MS, sample_rate)
    pcm = tone_pcm(
        frame_samples * count,
        freq_hz=freq_hz,
        sample_rate=sample_rate,
        amplitude=amplitude,
    )
    return frames_from_pcm(pcm, sample_rate, start_ns=start_ns, turn_id=turn_id)


def noise_frames(
    count: int,
    *,
    dbfs: float = -30.0,
    sample_rate: int = 16000,
    seed: int = DEFAULT_SEED,
    start_ns: int = 0,
    turn_id: int | None = None,
) -> list[AudioFrame]:
    """``count`` 20 ms frames of seeded white noise at ``dbfs``."""
    frame_samples = samples_for_ms(FRAME_MS, sample_rate)
    pcm = white_noise_pcm(frame_samples * count, dbfs=dbfs, seed=seed)
    return frames_from_pcm(pcm, sample_rate, start_ns=start_ns, turn_id=turn_id)


async def advance(clock: FakeClock, ms: float) -> int:
    """Advance a :class:`FakeClock` and let every woken task run.

    Returns the number of sleepers woken (``FakeClock.advance``'s count).
    """
    woken = clock.advance(ms)
    await clock.settle()
    return woken


async def drain[T](iterator: AsyncIterator[T], sink: list[T]) -> None:
    """Append every item to ``sink`` as it arrives, one at a time.

    Unlike ``sink.extend([item async for item in iterator])``, ``sink`` is
    updated *while* the iterator is still running, which is what tests that
    assert mid-stream need.
    """
    while True:
        try:
            item = await anext(iterator)
        except StopAsyncIteration:
            return
        sink.append(item)


@pytest.fixture
def fake_clock() -> FakeClock:
    """A fresh :class:`FakeClock` starting at 0 ns."""
    return FakeClock()
