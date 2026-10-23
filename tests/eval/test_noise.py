"""Noise beds, SNR mixing and the echo-leak mixer (analytic checks)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from duplex.audio.levels import rms_dbfs
from duplex.testing.fixtures import silence_pcm, tone_pcm
from duplex_eval.noise import (
    babble_noise,
    brown_noise,
    echo_mix,
    mix,
    noise_from_spec,
    pink_noise,
    rms,
    scale_to_dbfs,
)

RATE = 16000


@pytest.mark.parametrize("generator", [pink_noise, brown_noise, babble_noise])
@pytest.mark.parametrize("dbfs", [-30.0, -20.0, -45.0])
def test_noise_level_is_within_half_a_db(
    generator: Callable[..., NDArray[np.int16]], dbfs: float
) -> None:
    pcm = generator(RATE * 2, sample_rate=RATE, dbfs=dbfs, seed=7)
    assert pcm.dtype == np.int16
    assert pcm.size == RATE * 2
    assert rms_dbfs(pcm) == pytest.approx(dbfs, abs=0.5)


@pytest.mark.parametrize("generator", [pink_noise, brown_noise, babble_noise])
def test_noise_is_seeded_and_reproducible(
    generator: Callable[..., NDArray[np.int16]],
) -> None:
    first = generator(RATE, sample_rate=RATE, dbfs=-30.0, seed=11)
    same = generator(RATE, sample_rate=RATE, dbfs=-30.0, seed=11)
    other = generator(RATE, sample_rate=RATE, dbfs=-30.0, seed=12)
    assert np.array_equal(first, same)
    assert not np.array_equal(first, other)


def test_brown_is_darker_than_pink() -> None:
    pink = pink_noise(RATE * 4, dbfs=-30.0, seed=3).astype(np.float64)
    brown = brown_noise(RATE * 4, dbfs=-30.0, seed=3).astype(np.float64)
    pink_spectrum = np.abs(np.fft.rfft(pink)) ** 2
    brown_spectrum = np.abs(np.fft.rfft(brown)) ** 2
    freqs = np.fft.rfftfreq(pink.size, d=1.0 / RATE)
    low = (freqs > 50) & (freqs < 200)
    high = (freqs > 2000) & (freqs < 5000)
    pink_ratio = pink_spectrum[low].mean() / pink_spectrum[high].mean()
    brown_ratio = brown_spectrum[low].mean() / brown_spectrum[high].mean()
    assert brown_ratio > pink_ratio


def test_noise_from_spec_parses_kind_and_level() -> None:
    pink = noise_from_spec("pink@-30dB", RATE, seed=1)
    assert pink.size == RATE
    assert rms_dbfs(pink) == pytest.approx(-30.0, abs=0.5)
    brown = noise_from_spec("brown@-45.5dB", RATE, seed=1)
    assert rms_dbfs(brown) == pytest.approx(-45.5, abs=0.5)
    with pytest.raises(ValueError, match="noise spec"):
        noise_from_spec("pink-30", RATE)


def test_mix_at_snr_scales_noise_to_the_requested_ratio() -> None:
    speech = tone_pcm(RATE, sample_rate=RATE, amplitude=3000)
    bed = pink_noise(RATE, dbfs=-30.0, seed=5)
    mixed = mix(speech, bed, snr_db=10.0)
    noise_only = (mixed.astype(np.float64) - speech.astype(np.float64)).astype(np.int16)
    observed = rms(speech) / rms(noise_only)
    assert 20 * np.log10(observed) == pytest.approx(10.0, abs=0.5)


def test_mix_at_absolute_level_uses_the_noise_floor() -> None:
    speech = silence_pcm(RATE)
    bed = pink_noise(RATE, dbfs=-10.0, seed=5)
    mixed = mix(speech, bed, level_dbfs=-35.0)
    assert rms_dbfs(mixed) == pytest.approx(-35.0, abs=0.5)


def test_mix_rejects_both_or_neither_scaling() -> None:
    speech = tone_pcm(1000, sample_rate=RATE)
    bed = pink_noise(1000, seed=1)
    with pytest.raises(ValueError, match="not both"):
        mix(speech, bed, snr_db=5.0, level_dbfs=-30.0)
    passthrough = mix(speech, bed)
    assert passthrough.shape == speech.shape


def test_mix_tiles_a_short_noise_bed() -> None:
    speech = tone_pcm(RATE, sample_rate=RATE)
    bed = pink_noise(1000, seed=2)
    mixed = mix(speech, bed, snr_db=0.0)
    assert mixed.size == speech.size


def test_echo_mix_delay_is_exact_in_samples() -> None:
    agent = np.zeros(1600, dtype=np.int16)
    agent[0] = 20000
    caller = silence_pcm(4000)
    out = echo_mix(caller, agent, gain_db=-20.0, delay_ms=60.0, sample_rate=RATE)
    first_nonzero = int(np.flatnonzero(out)[0])
    assert first_nonzero == round(60.0 * RATE / 1000.0) == 960
    expected = round(20000 * 10.0 ** (-20.0 / 20.0))
    assert abs(int(out[960]) - expected) <= 1
    assert np.all(out[:960] == 0)


def test_echo_mix_adds_to_the_caller_and_keeps_the_longer_length() -> None:
    caller = tone_pcm(1000, sample_rate=RATE, amplitude=1000)
    agent = np.zeros(1000, dtype=np.int16)
    agent[0] = 10000
    out = echo_mix(caller, agent, gain_db=-20.0, delay_ms=60.0)
    assert out.size == 1000 + round(60.0 * RATE / 1000.0)
    # The caller's own samples are untouched before the echo arrives.
    assert out[959] == caller[959]
    assert out[960] > 0
    with pytest.raises(ValueError, match="non-negative"):
        echo_mix(caller, agent, delay_ms=-1.0)


def test_scale_to_dbfs_handles_silence() -> None:
    silent = scale_to_dbfs(silence_pcm(100), -30.0)
    assert np.all(silent == 0)
    assert rms(silent) == 0.0
