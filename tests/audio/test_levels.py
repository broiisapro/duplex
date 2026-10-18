"""Level measurement tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from duplex.audio.levels import first_window_below, rms_dbfs, windowed_dbfs


def _sine(rate: int, seconds: float, amplitude: float, frequency: float = 440.0) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return np.rint(amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.int16)


def test_full_scale_sine_reads_minus_3_dbfs() -> None:
    level = rms_dbfs(_sine(16000, 1.0, 32767.0))
    assert level == pytest.approx(-3.01, abs=0.05)


def test_half_scale_sine_reads_minus_9_dbfs() -> None:
    level = rms_dbfs(_sine(24000, 1.0, 16384.0))
    assert level == pytest.approx(-9.03, abs=0.05)


def test_full_scale_dc_reads_about_zero_dbfs() -> None:
    level = rms_dbfs(np.full(1000, 32767, dtype=np.int16))
    assert level == pytest.approx(0.0, abs=0.01)


def test_silence_never_reports_infinity_or_nan() -> None:
    for pcm in (np.zeros(1000, dtype=np.int16), np.zeros(0, dtype=np.int16)):
        level = rms_dbfs(pcm)
        assert math.isfinite(level)
        assert level == -120.0


def test_quiet_signal_hits_the_floor_not_infinity() -> None:
    level = rms_dbfs(np.ones(1000, dtype=np.int16))
    assert level == pytest.approx(20 * math.log10(1 / 32768), abs=0.01)
    assert level > -120.0


def test_windowed_dbfs_reports_complete_windows_only() -> None:
    pcm = np.zeros(int(16000 * 1.15), dtype=np.int16)
    levels = windowed_dbfs(pcm, 16000, window_ms=100)
    assert levels.shape == (11,)
    assert np.all(levels == -120.0)


def test_windowed_dbfs_tracks_level_changes() -> None:
    loud = np.full(int(16000 * 0.3), 32767, dtype=np.int16)
    quiet = np.zeros(int(16000 * 0.3), dtype=np.int16)
    levels = windowed_dbfs(np.concatenate([loud, quiet]), 16000, window_ms=100)
    assert levels.shape == (6,)
    assert np.allclose(levels[:3], 0.0, atol=0.01)
    assert np.all(levels[3:] == -120.0)


def test_windowed_dbfs_empty_for_short_input() -> None:
    assert windowed_dbfs(np.zeros(100, dtype=np.int16), 16000, window_ms=100).shape == (0,)


def test_first_window_below_finds_silence_start() -> None:
    loud = np.full(16000 // 5, 32767, dtype=np.int16)  # 200 ms
    quiet = np.zeros(16000 * 3 // 10, dtype=np.int16)  # 300 ms
    pcm = np.concatenate([loud, quiet])
    assert first_window_below(pcm, 16000, threshold_dbfs=-45.0, window_ms=100) == 3200


def test_first_window_below_none_when_all_loud() -> None:
    pcm = np.full(16000, 32767, dtype=np.int16)
    assert first_window_below(pcm, 16000) is None


def test_first_window_below_none_when_shorter_than_window() -> None:
    pcm = np.zeros(1000, dtype=np.int16)
    assert first_window_below(pcm, 16000, window_ms=100) is None


def test_first_window_below_uses_strict_comparison() -> None:
    silent_level = rms_dbfs(np.zeros(1600, dtype=np.int16))
    pcm = np.zeros(3200, dtype=np.int16)
    assert first_window_below(pcm, 16000, threshold_dbfs=-119.0, window_ms=100) == 0
    assert first_window_below(pcm, 16000, threshold_dbfs=silent_level, window_ms=100) is None


def test_window_length_validation() -> None:
    with pytest.raises(ValueError, match="window_ms"):
        windowed_dbfs(np.zeros(100, dtype=np.int16), 8000, window_ms=0.01)
