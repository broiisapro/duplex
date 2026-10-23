"""Seeded noise beds and mixing for the eval harness.

Scenarios describe noise as ``kind@-30dB`` (for example ``pink@-30dB``). This
module turns that into int16 audio at 16 kHz, mixes it with caller speech at a
chosen SNR, and builds the ``echo_leak`` caller stream by feeding the agent's
own played audio back with a gain and a delay -- the acoustic echo an agent
with a leaky microphone would hear.

Everything is a pure function of its arguments and its seed: two calls with
the same ``(kind, n_samples, sample_rate, dbfs, seed)`` return identical
arrays, which is what keeps eval runs reproducible. Levels are dBFS RMS against
int16 full scale, matching :mod:`duplex.audio.levels`.
"""

from __future__ import annotations

import math
import re
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from duplex.audio.levels import rms_dbfs

__all__ = [
    "NoiseKind",
    "brown_noise",
    "echo_mix",
    "mix",
    "noise_from_spec",
    "pink_noise",
    "rms",
    "scale_to_dbfs",
]

#: Noise beds the scenario schema accepts (``babble`` is a synthetic crowd bed).
NoiseKind = Literal["pink", "brown", "babble"]

#: int16 full scale, the dBFS reference.
FULL_SCALE: Final = 32768.0
#: Floor level returned by :func:`rms` for silence (never -inf).
FLOOR_DBFS: Final = -120.0
#: One 20 ms frame at 16 kHz.
_FRAME_SAMPLES: Final = 320

_SPEC_RE = re.compile(r"^(?P<kind>pink|brown|babble)@(?P<dbfs>-?\d+(?:\.\d+)?)dB$")


def rms(pcm: NDArray[np.int16] | NDArray[np.float64]) -> float:
    """RMS amplitude in int16 units (0.0 for silence)."""
    values = np.asarray(pcm, dtype=np.float64)
    if values.size == 0:
        return 0.0
    return math.sqrt(float(np.mean(values * values)))


def _amplitude(dbfs: float) -> float:
    """RMS amplitude for a dBFS level against int16 full scale."""
    return float(FULL_SCALE * 10.0 ** (dbfs / 20.0))


def scale_to_dbfs(pcm: NDArray[np.int16] | NDArray[np.float64], dbfs: float) -> NDArray[np.int16]:
    """Scale a buffer so its RMS equals ``dbfs`` (clips at int16 bounds)."""
    values = np.asarray(pcm, dtype=np.float64)
    current = rms(values)
    if current <= 0.0:
        return np.zeros(values.size, dtype=np.int16)
    scaled = values * (_amplitude(dbfs) / current)
    return np.clip(np.rint(scaled), -32768, 32767).astype(np.int16)


def _shaped_noise(
    n_samples: int,
    *,
    exponent: float,
    seed: int,
) -> NDArray[np.float64]:
    """White noise shaped to a ``1 / f**exponent`` power spectrum.

    Zero-mean, unit-RMS float64 noise generated from the seeded default
    generator; the DC bin is zeroed so no offset survives.
    """
    if n_samples <= 0:
        return np.empty(0, dtype=np.float64)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n_samples)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0)
    shaping = np.ones_like(freqs)
    shaping[1:] = freqs[1:] ** (-exponent / 2.0)
    shaping[0] = 0.0
    shaped = np.fft.irfft(spectrum * shaping, n=n_samples)
    shaped -= shaped.mean()
    deviation = shaped.std()
    if deviation == 0.0:  # pragma: no cover - only for n_samples == 0
        return np.zeros(n_samples, dtype=np.float64)
    return shaped / deviation


def pink_noise(
    n_samples: int,
    *,
    sample_rate: int = 16_000,
    dbfs: float = -30.0,
    seed: int = 0,
) -> NDArray[np.int16]:
    """Seeded pink (1/f) noise at ``dbfs`` RMS, int16 mono."""
    del sample_rate  # the spectral shape is rate-independent in sample units
    shaped = _shaped_noise(n_samples, exponent=1.0, seed=seed)
    if shaped.size == 0:
        return np.zeros(0, dtype=np.int16)
    return scale_to_dbfs(shaped, dbfs)


def brown_noise(
    n_samples: int,
    *,
    sample_rate: int = 16_000,
    dbfs: float = -30.0,
    seed: int = 0,
) -> NDArray[np.int16]:
    """Seeded brown (1/f**2) noise at ``dbfs`` RMS, int16 mono."""
    del sample_rate
    shaped = _shaped_noise(n_samples, exponent=2.0, seed=seed)
    if shaped.size == 0:
        return np.zeros(0, dtype=np.int16)
    return scale_to_dbfs(shaped, dbfs)


def babble_noise(
    n_samples: int,
    *,
    sample_rate: int = 16_000,
    dbfs: float = -30.0,
    seed: int = 0,
) -> NDArray[np.int16]:
    """Seeded synthetic crowd bed at ``dbfs``.

    A pink bed amplitude-modulated by a slow random envelope, which gives the
    syllable-rate swells of distant conversation without any sample data. It is
    a stand-in for recorded babble (the repository ships no such recording);
    scenarios use it for the noise family, never as a WER reference.
    """
    shaped = _shaped_noise(n_samples, exponent=1.2, seed=seed + 1)
    if shaped.size == 0:
        return np.zeros(0, dtype=np.int16)
    rng = np.random.default_rng(seed)
    # Envelope at ~4 Hz: a new gain every 250 ms, interpolated per sample.
    block = max(1, sample_rate // 4)
    envelope = rng.uniform(0.35, 1.0, size=(n_samples // block) + 2)
    index = np.minimum(np.arange(n_samples) // block, envelope.size - 1)
    next_index = np.minimum(index + 1, envelope.size - 1)
    frac = (np.arange(n_samples) % block) / block
    gains = envelope[index] * (1.0 - frac) + envelope[next_index] * frac
    return scale_to_dbfs(shaped * gains, dbfs)


def noise_from_spec(
    spec: str,
    n_samples: int,
    *,
    sample_rate: int = 16_000,
    seed: int = 0,
) -> NDArray[np.int16]:
    """Parse ``pink@-30dB`` and generate that noise bed."""
    match = _SPEC_RE.match(spec)
    if match is None:
        msg = f"noise spec {spec!r} must look like 'pink@-30dB'"
        raise ValueError(msg)
    kind = match.group("kind")
    dbfs = float(match.group("dbfs"))
    return _generate(kind, n_samples, sample_rate=sample_rate, dbfs=dbfs, seed=seed)


def _generate(
    kind: str,
    n_samples: int,
    *,
    sample_rate: int,
    dbfs: float,
    seed: int,
) -> NDArray[np.int16]:
    if kind == "pink":
        return pink_noise(n_samples, sample_rate=sample_rate, dbfs=dbfs, seed=seed)
    if kind == "brown":
        return brown_noise(n_samples, sample_rate=sample_rate, dbfs=dbfs, seed=seed)
    if kind == "babble":
        return babble_noise(n_samples, sample_rate=sample_rate, dbfs=dbfs, seed=seed)
    msg = f"unknown noise kind {kind!r}; use pink, brown or babble"
    raise ValueError(msg)


def _to_float(pcm: NDArray[np.int16]) -> NDArray[np.float64]:
    values = np.asarray(pcm)
    if values.ndim != 1:
        msg = f"audio must be one-dimensional, got shape {values.shape}"
        raise ValueError(msg)
    return values.astype(np.float64)


def _to_int16(values: NDArray[np.float64]) -> NDArray[np.int16]:
    return np.clip(np.rint(values), -32768, 32767).astype(np.int16)


def mix(
    speech: NDArray[np.int16],
    noise: NDArray[np.int16],
    *,
    snr_db: float | None = None,
    level_dbfs: float | None = None,
) -> NDArray[np.int16]:
    """Mix speech and noise sample by sample.

    Exactly one of ``snr_db`` (noise scaled so speech RMS is that many dB above
    it) and ``level_dbfs`` (noise scaled to an absolute RMS) must be given;
    passing neither means "use the noise as provided", which keeps the function
    useful for pre-scaled beds. The noise is repeated/truncated to the speech
    length. The result clips at int16 bounds.
    """
    voiced = _to_float(speech)
    bed = np.asarray(noise)
    if bed.size == 0:
        return np.asarray(speech, dtype=np.int16).copy()
    if bed.size < voiced.size:
        repeats = -(-voiced.size // bed.size)
        bed = np.tile(bed, repeats)
    bed = bed[: voiced.size]
    if snr_db is not None and level_dbfs is not None:
        msg = "pass snr_db or level_dbfs, not both"
        raise ValueError(msg)
    if snr_db is not None:
        speech_rms = rms(voiced)
        if speech_rms <= 0.0:
            return np.asarray(speech, dtype=np.int16).copy()
        target = speech_rms * 10.0 ** (-snr_db / 20.0)
        current = rms(bed)
        bed_f = _to_float(bed)
        if current > 0.0:
            bed_f = bed_f * (target / current)
    elif level_dbfs is not None:
        bed_f = _to_float(scale_to_dbfs(bed, level_dbfs))
    else:
        bed_f = _to_float(bed)
    return _to_int16(voiced + bed_f)


def echo_mix(
    caller: NDArray[np.int16],
    agent_audio: NDArray[np.int16],
    *,
    gain_db: float = -20.0,
    delay_ms: float = 60.0,
    sample_rate: int = 16_000,
) -> NDArray[np.int16]:
    """Add the agent's own audio back into the caller stream (echo leak).

    ``agent_audio`` is delayed by exactly ``delay_ms`` (rounded to the nearest
    sample) and attenuated by ``gain_db``, then summed into ``caller``. The
    output is as long as the longer input plus the delay, so an impulse at
    agent sample 0 lands at ``round(delay_ms * sample_rate / 1000)``.
    """
    if delay_ms < 0:
        msg = f"delay_ms must be non-negative (got {delay_ms})"
        raise ValueError(msg)
    delay = round(delay_ms * sample_rate / 1000.0)
    owned = _to_float(caller)
    echo = _to_float(agent_audio) * 10.0 ** (gain_db / 20.0)
    length = max(owned.size, echo.size + delay)
    out = np.zeros(length, dtype=np.float64)
    out[: owned.size] += owned
    out[delay : delay + echo.size] += echo
    return _to_int16(out)


def matches_frame_samples(n_samples: int) -> bool:
    """True when ``n_samples`` is a whole number of 20 ms frames at 16 kHz."""
    return n_samples % _FRAME_SAMPLES == 0


def dbfs_of(pcm: NDArray[np.int16]) -> float:
    """Convenience re-export of :func:`duplex.audio.levels.rms_dbfs`."""
    return rms_dbfs(pcm)
