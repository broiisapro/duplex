"""Resampling tests, including the named duration-preservation test."""

from __future__ import annotations

import numpy as np
import pytest

from duplex.audio.resample import StreamResampler, clip_to_int16, resample

RATES = (8000, 16000, 24000, 48000)
PAIRS = [(a, b) for a in RATES for b in RATES]


def _tone(
    rate: int, seconds: float, frequency: float = 440.0, amplitude: int = 12000
) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return np.rint(amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.int16)


def _stream_resample(pcm: np.ndarray, sr_in: int, sr_out: int, frame_samples: int) -> int:
    resampler = StreamResampler(sr_in, sr_out)
    total = 0
    for start in range(0, len(pcm), frame_samples):
        total += resampler.push(pcm[start : start + frame_samples]).size
    total += resampler.flush().size
    return total


def _dominant_frequency(pcm: np.ndarray, rate: int) -> float:
    window = np.hanning(len(pcm))
    spectrum = np.abs(np.fft.rfft(pcm.astype(np.float64) * window))
    frequencies = np.fft.rfftfreq(len(pcm), 1.0 / rate)
    return float(frequencies[int(np.argmax(spectrum))])


def test_length_stays_the_same_16k_24k_48k() -> None:
    """Every pair of {8k, 16k, 24k, 48k} preserves duration and pitch."""
    seconds = 1.0
    for sr_in, sr_out in PAIRS:
        tone = _tone(sr_in, seconds)
        expected = round(len(tone) * sr_out / sr_in)

        one_shot = resample(tone, sr_in, sr_out)
        one_shot_seconds = one_shot.size / sr_out
        assert abs(one_shot_seconds - seconds) / seconds <= 0.01, (sr_in, sr_out)
        assert abs(one_shot.size - expected) <= 1, (sr_in, sr_out)

        frame_samples = sr_in // 50  # 20 ms
        streamed = _stream_resample(tone, sr_in, sr_out, frame_samples)
        assert abs(streamed - expected) <= 1, (sr_in, sr_out, streamed, expected)

        peak = _dominant_frequency(one_shot, sr_out)
        assert abs(peak - 440.0) / 440.0 <= 0.01, (sr_in, sr_out, peak)


def test_streaming_no_drift_over_10s_in_20ms_frames() -> None:
    for sr_in, sr_out in PAIRS:
        tone = _tone(sr_in, 10.0)
        expected = round(len(tone) * sr_out / sr_in)
        streamed = _stream_resample(tone, sr_in, sr_out, sr_in // 50)
        assert abs(streamed - expected) <= 1, (sr_in, sr_out, streamed, expected)


def test_streaming_no_drift_over_60s() -> None:
    for sr_in, sr_out in [(8000, 48000), (48000, 8000), (16000, 24000), (24000, 16000)]:
        rng = np.random.default_rng(sr_in * 100 + sr_out)
        pcm = rng.integers(-8000, 8000, size=sr_in * 60, dtype=np.int16)
        expected = round(len(pcm) * sr_out / sr_in)
        streamed = _stream_resample(pcm, sr_in, sr_out, sr_in // 50)
        assert abs(streamed - expected) <= 1, (sr_in, sr_out, streamed, expected)


def test_same_rate_is_a_passthrough() -> None:
    pcm = _tone(16000, 0.1)
    one_shot = resample(pcm, 16000, 16000)
    assert np.array_equal(one_shot, pcm)
    assert one_shot is not pcm

    resampler = StreamResampler(24000, 24000)
    assert np.array_equal(resampler.push(pcm), pcm)
    assert np.array_equal(resampler.flush(), np.empty(0, dtype=np.int16))


def test_stream_push_before_flush_can_be_empty() -> None:
    resampler = StreamResampler(16000, 24000)
    first = resampler.push(np.zeros(320, dtype=np.int16))
    assert first.dtype == np.int16
    ready = 0
    ready += first.size
    for _ in range(9):
        ready += resampler.push(np.zeros(320, dtype=np.int16)).size
    ready += resampler.flush().size
    assert ready == round(3200 * 24000 / 16000)


def test_empty_inputs() -> None:
    empty = np.empty(0, dtype=np.int16)
    assert resample(empty, 16000, 24000).size == 0
    resampler = StreamResampler(16000, 24000)
    assert resampler.push(empty).size == 0
    assert resampler.flush().size == 0


def test_resample_rejects_bad_input() -> None:
    with pytest.raises(TypeError, match="int16"):
        resample(np.zeros(10, dtype=np.float32), 16000, 24000)
    with pytest.raises(ValueError, match="one-dimensional"):
        resample(np.zeros((2, 10), dtype=np.int16), 16000, 24000)
    with pytest.raises(ValueError, match="sr_in"):
        resample(np.zeros(10, dtype=np.int16), 0, 24000)
    with pytest.raises(ValueError, match="sr_out"):
        resample(np.zeros(10, dtype=np.int16), 16000, -24000)
    with pytest.raises(TypeError, match="int16"):
        StreamResampler(16000, 24000).push(np.zeros(10, dtype=np.int32))


def test_clip_to_int16_saturates_and_rounds() -> None:
    values = np.array([40000.0, -40000.0, 32767.4, -32768.4, 1.5, -1.5, 0.0])
    clipped = clip_to_int16(values)
    assert clipped.dtype == np.int16
    assert clipped.tolist() == [32767, -32768, 32767, -32768, 2, -2, 0]


def test_resample_output_is_int16() -> None:
    assert resample(_tone(16000, 0.05), 16000, 48000).dtype == np.int16
    assert resample(_tone(48000, 0.05), 48000, 8000).dtype == np.int16
    assert resample(_tone(16000, 0.05), 16000, 16000).dtype == np.int16
    resampler = StreamResampler(8000, 48000)
    assert resampler.push(_tone(8000, 0.02)).dtype == np.int16
