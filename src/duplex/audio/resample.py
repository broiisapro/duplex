"""Sample-rate conversion on int16 mono PCM.

``resample`` converts a complete buffer in one call; ``StreamResampler``
converts frame by frame (20 ms frames in the pipeline) without cumulative
drift: after any number of pushes followed by a final ``flush()``, the output
length equals ``round(total_in * sr_out / sr_in)``.  Both use soxr's HQ
quality.  Identical input and output rates are a pass-through, so no filter
latency is added when none is needed.
"""

from __future__ import annotations

import numpy as np
import soxr

__all__ = ["StreamResampler", "clip_to_int16", "resample"]

_INT16_MIN = -32768.0
_INT16_MAX = 32767.0


def _as_pcm(pcm: np.ndarray) -> np.ndarray:
    array = np.asarray(pcm)
    if array.ndim != 1:
        raise ValueError(f"audio must be one-dimensional, got shape {array.shape}")
    if array.dtype != np.int16:
        raise TypeError(f"audio must be int16, got {array.dtype}")
    return array


def _validate_rates(sr_in: float, sr_out: float) -> None:
    for name, rate in (("sr_in", sr_in), ("sr_out", sr_out)):
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError(f"{name} must be a positive finite rate, got {rate!r}")


def clip_to_int16(samples: np.ndarray) -> np.ndarray:
    """Convert samples in int16 units to int16 with clipping and rounding.

    Values outside [-32768, 32767] saturate instead of wrapping, and floats
    round to the nearest integer.  Used wherever a filter or adapter hands back
    a floating-point buffer.
    """
    values = np.asarray(samples, dtype=np.float64)
    return np.rint(np.clip(values, _INT16_MIN, _INT16_MAX)).astype(np.int16)


def resample(pcm: np.ndarray, sr_in: float, sr_out: float) -> np.ndarray:
    """Resample one int16 mono buffer from ``sr_in`` to ``sr_out`` (soxr HQ)."""
    samples = _as_pcm(pcm)
    _validate_rates(sr_in, sr_out)
    if sr_in == sr_out:
        return samples.copy()
    converted = np.asarray(soxr.resample(samples, sr_in, sr_out, quality="HQ"))
    if converted.dtype == np.int16:
        return converted
    return clip_to_int16(converted)


class StreamResampler:
    """Frame-by-frame resampler with bounded state and no cumulative drift.

    ``push(pcm)`` returns the output samples that are ready for this input
    (possibly none: the HQ filter has a small lookahead), and ``flush()``
    returns the remaining tail so the total output length matches
    ``round(total_in * sr_out / sr_in)``.  Call ``flush()`` exactly once, at
    the end of the stream; afterwards the instance is spent.
    """

    def __init__(self, sr_in: float, sr_out: float) -> None:
        _validate_rates(sr_in, sr_out)
        self.sr_in = sr_in
        self.sr_out = sr_out
        self._stream: soxr.ResampleStream | None = None
        if sr_in != sr_out:
            self._stream = soxr.ResampleStream(
                sr_in, sr_out, num_channels=1, dtype="int16", quality="HQ"
            )

    def push(self, pcm: np.ndarray) -> np.ndarray:
        """Feed the next block of input samples and return ready output."""
        samples = _as_pcm(pcm)
        if self._stream is None:
            return samples.copy()
        if samples.size == 0:
            return np.empty(0, dtype=np.int16)
        converted = np.asarray(self._stream.resample_chunk(samples, last=False))
        if converted.dtype == np.int16:
            return converted
        return clip_to_int16(converted)

    def flush(self) -> np.ndarray:
        """Return the tail of the stream; the resampler is spent afterwards."""
        if self._stream is None:
            return np.empty(0, dtype=np.int16)
        converted = np.asarray(self._stream.resample_chunk(np.empty(0, dtype=np.int16), last=True))
        if converted.dtype == np.int16:
            return converted
        return clip_to_int16(converted)
