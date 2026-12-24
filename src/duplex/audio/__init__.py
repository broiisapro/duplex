"""Audio utilities.

The numpy-level primitives are sample-rate conversion, level measurement and
exact frame construction; ``frames`` adds the ``AudioFrame``
adapters (frame construction with exact timestamps, buffers from frames,
streaming frame resampling and per-frame levels).
"""

from duplex.audio.frames import FrameResampler, frame_dbfs, frames_from_pcm, pcm_from_frames
from duplex.audio.framing import Framer
from duplex.audio.levels import first_window_below, rms_dbfs, windowed_dbfs
from duplex.audio.phone import phone_quality
from duplex.audio.resample import StreamResampler, clip_to_int16, resample

__all__ = [
    "FrameResampler",
    "Framer",
    "StreamResampler",
    "clip_to_int16",
    "first_window_below",
    "frame_dbfs",
    "frames_from_pcm",
    "pcm_from_frames",
    "phone_quality",
    "resample",
    "rms_dbfs",
    "windowed_dbfs",
]
