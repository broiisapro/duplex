"""Level measurement on int16 mono PCM.

All levels are dBFS relative to the int16 full scale (32768).  A full-scale
sine reads about -3.01 dBFS; digital silence is reported as -120.0 dBFS (the
floor), never -inf or NaN, so the barge-in metric can always compare numbers.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np

__all__ = ["first_window_below", "rms_dbfs", "windowed_dbfs"]

_FULL_SCALE: Final = 32768.0
_FLOOR_DBFS: Final = -120.0


def _window_samples(sample_rate: int, window_ms: float) -> int:
    samples = round(sample_rate * window_ms / 1000.0)
    if samples < 1:
        raise ValueError("window_ms is too short for the sample rate")
    return samples


def _mean_square_to_dbfs(mean_square: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        dbfs = 10.0 * np.log10(mean_square / (_FULL_SCALE * _FULL_SCALE))
    return np.maximum(np.nan_to_num(dbfs, nan=_FLOOR_DBFS, neginf=_FLOOR_DBFS), _FLOOR_DBFS)


def rms_dbfs(pcm: np.ndarray) -> float:
    """RMS level of an int16 buffer in dBFS; silence or an empty buffer is -120.0."""
    samples = np.asarray(pcm)
    if samples.size == 0:
        return _FLOOR_DBFS
    values = samples.astype(np.float64)
    mean_square = float(np.mean(values * values))
    if mean_square <= 0.0:
        return _FLOOR_DBFS
    dbfs = 10.0 * math.log10(mean_square / (_FULL_SCALE * _FULL_SCALE))
    return max(dbfs, _FLOOR_DBFS)


def windowed_dbfs(pcm: np.ndarray, sample_rate: int, window_ms: float = 100.0) -> np.ndarray:
    """RMS level per non-overlapping window, in dBFS.

    Only complete windows are reported; a trailing partial window is dropped
    because it would not represent the requested time span.
    """
    window = _window_samples(sample_rate, window_ms)
    samples = np.asarray(pcm)
    count = samples.size // window
    if count == 0:
        return np.empty(0, dtype=np.float64)
    values = samples[: count * window].reshape(count, window).astype(np.float64)
    return _mean_square_to_dbfs(np.mean(values * values, axis=1))


def first_window_below(
    pcm: np.ndarray,
    sample_rate: int,
    threshold_dbfs: float = -45.0,
    window_ms: float = 100.0,
) -> int | None:
    """Sample index where the first complete window drops below the threshold.

    Returns ``None`` when the buffer is shorter than one window or no window is
    below the threshold.  Used by the barge-in metric to find the start of the
    first >= 100 ms of silence after an interruption.
    """
    window = _window_samples(sample_rate, window_ms)
    levels = windowed_dbfs(pcm, sample_rate, window_ms)
    below = np.flatnonzero(levels < threshold_dbfs)
    if below.size == 0:
        return None
    return int(below[0]) * window
