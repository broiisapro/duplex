"""Framer tests: exact frame sizes and lossless concatenation."""

from __future__ import annotations

import numpy as np
import pytest

from duplex.audio.framing import Framer


def test_frame_sizes_at_standard_rates() -> None:
    assert Framer(8000).frame_samples == 160
    assert Framer(16000).frame_samples == 320
    assert Framer(24000).frame_samples == 480
    assert Framer(48000).frame_samples == 960


def test_push_returns_exact_frames() -> None:
    framer = Framer(16000)
    frames = framer.push(np.arange(800, dtype=np.int16))
    assert [frame.shape for frame in frames] == [(320,), (320,)]
    assert framer.buffered_samples == 160


def test_concatenating_frames_equals_input() -> None:
    rng = np.random.default_rng(20261017)
    pcm = np.arange(16000, dtype=np.int16)
    framer = Framer(16000)
    frames: list[np.ndarray] = []
    position = 0
    while position < pcm.size:
        size = int(rng.integers(1, 501))
        frames.extend(framer.push(pcm[position : position + size]))
        position += size
    frames.extend(framer.flush(pad=False))
    assert np.array_equal(np.concatenate(frames) if frames else np.empty(0, np.int16), pcm)


def test_flush_pads_the_last_frame() -> None:
    framer = Framer(16000)
    pcm = np.arange(500, dtype=np.int16)
    frames = framer.push(pcm)
    assert len(frames) == 1
    assert framer.buffered_samples == 180
    tail = framer.flush()
    assert len(tail) == 1
    assert tail[0].shape == (320,)
    assert np.array_equal(tail[0][:180], pcm[320:])
    assert np.all(tail[0][180:] == 0)


def test_flush_without_pad_drops_the_remainder() -> None:
    framer = Framer(24000)
    framer.push(np.arange(500, dtype=np.int16))
    assert framer.flush(pad=False) == []
    assert framer.buffered_samples == 0


def test_flush_empty_stream() -> None:
    framer = Framer(16000)
    assert framer.flush() == []
    assert framer.flush(pad=False) == []


def test_framer_is_reusable_after_flush() -> None:
    framer = Framer(8000)
    framer.push(np.arange(100, dtype=np.int16))
    framer.flush()
    frames = framer.push(np.arange(160, dtype=np.int16))
    assert len(frames) == 1
    assert frames[0].tolist() == list(range(160))


def test_fuzz_concatenation_with_padding() -> None:
    rng = np.random.default_rng(7)
    rate = 24000
    frame_samples = 480
    for _ in range(20):
        total = int(rng.integers(1, 4 * rate))
        pcm = rng.integers(-32768, 32767, size=total, dtype=np.int16)
        framer = Framer(rate)
        frames: list[np.ndarray] = []
        position = 0
        while position < total:
            size = int(rng.integers(1, 1001))
            frames.extend(framer.push(pcm[position : position + size]))
            position += size
        frames.extend(framer.flush(pad=True))
        joined = np.concatenate(frames)
        assert all(frame.shape == (frame_samples,) for frame in frames)
        expected_size = -(-total // frame_samples) * frame_samples
        assert joined.size == expected_size
        assert np.array_equal(joined[:total], pcm)
        assert np.all(joined[total:] == 0)


def test_framer_rejects_bad_input() -> None:
    framer = Framer(16000)
    with pytest.raises(TypeError, match="int16"):
        framer.push(np.zeros(10, dtype=np.float32))
    with pytest.raises(ValueError, match="one-dimensional"):
        framer.push(np.zeros((2, 10), dtype=np.int16))
    with pytest.raises(ValueError, match="sample_rate"):
        Framer(0)
    with pytest.raises(ValueError, match="frame_ms"):
        Framer(16000, frame_ms=0)
