"""Sound as a phone line carries it.

A phone call carries 8,000 samples a second, so nothing above 4 kHz, in the
8 bits per sample of G.711 mu-law. LiveKit's phone service turns that into the
16 kHz frames the agent gets. ``phone_quality`` does the same to a recording, to
measure and test without a phone.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from duplex.audio.resample import resample

__all__ = ["PHONE_RATE", "mu_law", "phone_quality"]

PHONE_RATE: Final = 8_000

_BIAS: Final = 132
_LOUDEST: Final = 32_635


def mu_law(pcm: np.ndarray) -> np.ndarray:
    """What int16 samples are after G.711 mu-law coding and decoding.

    Every doubling of the level has 16 steps, so loud samples are rounded more
    than quiet ones.
    """
    samples = np.asarray(pcm).astype(np.int32)
    biased = np.minimum(np.abs(samples), _LOUDEST) + _BIAS
    step = 1 << (np.frexp(biased)[1] - 5)
    decoded = biased // step * step + step // 2 - _BIAS
    heard: np.ndarray = np.where(samples < 0, -decoded, decoded).astype(np.int16)
    return heard


def phone_quality(pcm: np.ndarray, sample_rate: int) -> np.ndarray:
    """``pcm`` after a phone call: same rate, same length, nothing above 4 kHz."""
    line = mu_law(resample(pcm, sample_rate, PHONE_RATE))
    heard = resample(line, PHONE_RATE, sample_rate)[: len(pcm)]
    # Resampling twice can end a few samples short.
    return np.pad(heard, (0, len(pcm) - len(heard)))
