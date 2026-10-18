"""Audio utilities.

Wave 02 ships the numpy-level primitives: sample-rate conversion, level
measurement and exact frame construction.  ``AudioFrame`` adapters plug into
these once the core types are frozen (wave 03).
"""

from duplex.audio.framing import Framer
from duplex.audio.levels import first_window_below, rms_dbfs, windowed_dbfs
from duplex.audio.resample import StreamResampler, clip_to_int16, resample

__all__ = [
    "Framer",
    "StreamResampler",
    "clip_to_int16",
    "first_window_below",
    "resample",
    "rms_dbfs",
    "windowed_dbfs",
]
