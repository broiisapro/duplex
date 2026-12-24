"""``AudioFrame`` adapters over the numpy-level audio utilities.

The utilities (:class:`~duplex.audio.framing.Framer`,
:class:`~duplex.audio.resample.StreamResampler`,
:func:`~duplex.audio.levels.rms_dbfs`) work on plain arrays; this module plugs
them into the frozen :class:`~duplex.core.types.AudioFrame` contract:

* :func:`frames_from_pcm` cuts or pads a buffer into exact frames and stamps
  each one with a timestamp computed from its sample offset (never by adding
  rounded durations, so a 60 s stream has no drift);
* :func:`pcm_from_frames` is the inverse;
* :class:`FrameResampler` converts a stream of exact 20 ms frames to another
  sample rate and re-frames the result, carrying ``t_mono_ns`` and ``turn_id``
  through;
* :func:`frame_dbfs` reports a frame's level.

Timestamps are media time: frame ``k`` of an output stream carries the time at
which its samples would have been captured in the source stream, computed from
``t0_ns`` (the first input frame's timestamp) and the sample counter. A
resampling filter has a small internal lookahead, so the first output frame can
arrive only after more input has been pushed; ``flush()`` returns the tail at
the end of the stream.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from duplex.audio.framing import Framer
from duplex.audio.levels import rms_dbfs
from duplex.audio.resample import StreamResampler
from duplex.core.types import AudioFrame

__all__ = ["FrameResampler", "frame_dbfs", "frames_from_pcm", "pcm_from_frames"]

_NS_PER_S: int = 1_000_000_000


def _validate_pcm(pcm: NDArray[np.int16]) -> NDArray[np.int16]:
    samples = np.asarray(pcm)
    if samples.ndim != 1:
        msg = f"pcm must be one-dimensional, got shape {samples.shape}"
        raise ValueError(msg)
    if samples.dtype != np.int16:
        msg = f"pcm must be int16, got {samples.dtype}"
        raise TypeError(msg)
    return samples


def _offset_ns(sample_offset: int, sample_rate: int) -> int:
    """Nanoseconds for a sample offset, exact for every supported rate/frame."""
    return sample_offset * _NS_PER_S // sample_rate


def frames_from_pcm(
    pcm: NDArray[np.int16],
    sample_rate: int,
    t0_ns: int,
    frame_ms: int = 20,
    turn_id: int | None = None,
    *,
    pad_tail: bool = True,
) -> list[AudioFrame]:
    """Split ``pcm`` into exact ``frame_ms`` frames at ``sample_rate``.

    Frame ``k`` carries ``t_mono_ns = t0_ns + frame_samples * k`` converted to
    nanoseconds from the sample counter, so the timestamp step is the exact
    frame duration with no accumulated rounding. With ``pad_tail=True`` (the
    default) a trailing partial frame is zero-padded to full length; with
    ``pad_tail=False`` those samples are dropped. An empty buffer yields no
    frames either way.
    """
    samples = _validate_pcm(pcm)
    framer = Framer(sample_rate, frame_ms)
    frame_samples = framer.frame_samples
    frames: list[AudioFrame] = []
    for index, chunk in enumerate(framer.push(samples)):
        frames.append(
            AudioFrame(
                pcm=chunk,
                sample_rate=sample_rate,
                t_mono_ns=t0_ns + _offset_ns(index * frame_samples, sample_rate),
                turn_id=turn_id,
            )
        )
    for chunk in framer.flush(pad=pad_tail):
        frames.append(
            AudioFrame(
                pcm=chunk,
                sample_rate=sample_rate,
                t_mono_ns=t0_ns + _offset_ns(len(frames) * frame_samples, sample_rate),
                turn_id=turn_id,
            )
        )
    return frames


def pcm_from_frames(frames: Sequence[AudioFrame]) -> NDArray[np.int16]:
    """Concatenate frames into one int16 buffer; reject mixed sample rates.

    An empty sequence yields an empty buffer.
    """
    if not frames:
        return np.empty(0, dtype=np.int16)
    rates = {frame.sample_rate for frame in frames}
    if len(rates) > 1:
        listed = ", ".join(str(rate) for rate in sorted(rates))
        msg = f"all frames must share one sample rate (got {listed})"
        raise ValueError(msg)
    return np.concatenate([np.asarray(frame.pcm) for frame in frames])


def frame_dbfs(frame: AudioFrame) -> float:
    """RMS level of one frame in dBFS (silence is -120.0, never -inf)."""
    return rms_dbfs(frame.pcm)


class FrameResampler:
    """Convert a stream of exact frames between sample rates, re-framed at 20 ms.

    ``push(frame)`` accepts frames at ``sr_in`` and returns whole 20 ms frames
    at ``sr_out`` (possibly none: the resampler has a small lookahead).
    ``flush()`` ends the stream and returns the remaining tail; the sum of all
    returned samples equals ``round(total_in * sr_out / sr_in)``, so there is
    no cumulative drift. Output frames carry the turn id of the most recently
    pushed input frame and timestamps computed from the first input frame's
    ``t_mono_ns`` plus the output sample offset. A stream whose ``turn_id``
    changes mid-way is not a supported use (one turn per stream, per the
    transport contract).
    """

    def __init__(self, sr_in: int, sr_out: int, frame_ms: int = 20) -> None:
        if sr_in <= 0 or sr_out <= 0:
            msg = "sample rates must be positive"
            raise ValueError(msg)
        self.sr_in = sr_in
        self.sr_out = sr_out
        self.frame_ms = frame_ms
        self._resampler = StreamResampler(sr_in, sr_out)
        self._framer = Framer(sr_out, frame_ms)
        self._t0_ns: int | None = None
        self._turn_id: int | None = None
        self._emitted_samples = 0
        self._finished = False

    def push(self, frame: AudioFrame) -> list[AudioFrame]:
        """Feed one input frame; return the whole output frames it produced."""
        if self._finished:
            msg = "push() called after flush()"
            raise RuntimeError(msg)
        if frame.sample_rate != self.sr_in:
            msg = f"input frames must be {self.sr_in} Hz (got {frame.sample_rate})"
            raise ValueError(msg)
        if self._t0_ns is None:
            self._t0_ns = frame.t_mono_ns
        self._turn_id = frame.turn_id
        return self._wrap(self._resampler.push(_validate_pcm(frame.pcm)))

    def flush(self, *, pad_tail: bool = True) -> list[AudioFrame]:
        """End the stream; return the tail (padded to a whole frame by default)."""
        if self._finished:
            return []
        self._finished = True
        frames = self._wrap(self._resampler.flush())
        for chunk in self._framer.flush(pad=pad_tail):
            frames.append(self._make_frame(chunk))
        return frames

    def _wrap(self, pcm: NDArray[np.int16]) -> list[AudioFrame]:
        return [self._make_frame(chunk) for chunk in self._framer.push(pcm)]

    def _make_frame(self, chunk: NDArray[np.int16]) -> AudioFrame:
        if self._t0_ns is None:
            msg = "no input frames were pushed"
            raise RuntimeError(msg)
        t_mono_ns = self._t0_ns + _offset_ns(self._emitted_samples, self.sr_out)
        self._emitted_samples += len(chunk)
        return AudioFrame(
            pcm=chunk,
            sample_rate=self.sr_out,
            t_mono_ns=t_mono_ns,
            turn_id=self._turn_id,
        )
