"""Exact frame construction from arbitrary-length int16 chunks.

The pipeline works in exact 20 ms frames: 320 samples at 16 kHz, 480 at
24 kHz, 960 at 48 kHz.  ``Framer`` accepts whatever arrival sizes the transport
produces and hands back whole frames; ``flush`` ends the stream, optionally
zero-padding the final partial frame (the TTS contract requires full frames at
the end of synthesis).
"""

from __future__ import annotations

import numpy as np

__all__ = ["Framer"]


class Framer:
    """Split incoming int16 samples into fixed-length frames.

    ``push(pcm)`` returns the whole frames completed by this chunk (possibly
    none).  ``flush(pad=True)`` zero-pads the trailing partial frame and
    returns it; ``flush(pad=False)`` drops the trailing partial samples.
    After ``flush`` the framer is reusable.
    """

    def __init__(self, sample_rate: int, frame_ms: int = 20) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if frame_ms <= 0:
            raise ValueError("frame_ms must be positive")
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = sample_rate * frame_ms // 1000
        if self.frame_samples < 1:
            raise ValueError("frame_ms is too short for the sample rate")
        self._buf = np.empty(0, dtype=np.int16)

    @property
    def buffered_samples(self) -> int:
        """Number of samples held back waiting for the next full frame."""
        return int(self._buf.size)

    def push(self, pcm: np.ndarray) -> list[np.ndarray]:
        """Add samples and return the frames that became complete."""
        samples = np.asarray(pcm)
        if samples.ndim != 1:
            raise ValueError(f"audio must be one-dimensional, got shape {samples.shape}")
        if samples.dtype != np.int16:
            raise TypeError(f"audio must be int16, got {samples.dtype}")
        if samples.size == 0:
            return []
        if self._buf.size:
            self._buf = np.concatenate((self._buf, samples))
        else:
            self._buf = samples.copy()
        frames: list[np.ndarray] = []
        while self._buf.size >= self.frame_samples:
            frames.append(self._buf[: self.frame_samples].copy())
            self._buf = self._buf[self.frame_samples :].copy()
        return frames

    def flush(self, *, pad: bool = True) -> list[np.ndarray]:
        """End the stream, returning the trailing samples as a padded frame."""
        if self._buf.size == 0:
            return []
        if not pad:
            self._buf = np.empty(0, dtype=np.int16)
            return []
        frame = np.zeros(self.frame_samples, dtype=np.int16)
        frame[: self._buf.size] = self._buf
        self._buf = np.empty(0, dtype=np.int16)
        return [frame]
