"""Sound as a phone line carries it: 8 kHz, G.711, back to the rate the agent hears."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from duplex.audio import FrameResampler, frames_from_pcm, pcm_from_frames, phone_quality, rms_dbfs
from duplex.audio.phone import mu_law

FIXTURES = Path(__file__).parents[2] / "fixtures" / "audio"
SPEECH = ("book_tuesday", "hours", "complete", "incomplete", "mmhm")


def _clip(name: str) -> np.ndarray:
    pcm, rate = sf.read(FIXTURES / f"{name}.wav", dtype="int16")
    assert rate == 16_000
    return np.asarray(pcm)


def _tone(frequency: float, rate: int = 16_000) -> np.ndarray:
    t = np.arange(rate) / rate
    return np.rint(8000 * np.sin(2 * np.pi * frequency * t)).astype(np.int16)


def _level_above(pcm: np.ndarray, hz: float, rate: int = 16_000) -> float:
    """Energy above ``hz`` compared with all of it, in dB."""
    power = np.abs(np.fft.rfft(pcm.astype(np.float64))) ** 2
    high = power[np.fft.rfftfreq(len(pcm), 1 / rate) > hz].sum()
    return float(10 * np.log10(high / power.sum()))


def test_mu_law_gives_the_values_of_the_standard() -> None:
    """Pairs from the G.711 decoding table: the quietest, the loudest and some between."""
    pcm = np.array([0, 5, 10, 1000, -1000, 8000, 32767, -32768], dtype=np.int16)
    assert mu_law(pcm).tolist() == [0, 8, 8, 988, -988, 7932, 32124, -32124]


def test_mu_law_changes_nothing_the_second_time() -> None:
    once = mu_law(np.arange(-32768, 32768, dtype=np.int32).astype(np.int16))
    assert len(np.unique(once)) == 255
    assert np.array_equal(mu_law(once), once)


@pytest.mark.parametrize("name", SPEECH)
def test_speech_keeps_its_length_place_and_loudness(name: str) -> None:
    clip = _clip(name)
    heard = phone_quality(clip, 16_000)
    assert heard.dtype == np.int16
    assert heard.size == clip.size
    size = 2 * clip.size
    match = np.fft.irfft(np.fft.rfft(heard, size) * np.conj(np.fft.rfft(clip, size)))
    assert int(np.argmax(match)) == 0  # not a sample early or late
    assert rms_dbfs(heard) == pytest.approx(rms_dbfs(clip), abs=1.0)


def test_nothing_above_4_khz_is_left() -> None:
    assert _level_above(_tone(6000), 4000) > -1
    assert rms_dbfs(phone_quality(_tone(6000), 16_000)) < -60
    noise = _clip("noise_only")
    assert _level_above(phone_quality(noise, 16_000), 4100) < _level_above(noise, 4100) - 25


@pytest.mark.parametrize("rate", [8_000, 16_000, 24_000, 48_000])
@pytest.mark.parametrize("samples", [0, 1, 7, 161, 4_801, 16_000])
def test_every_length_stays_exact(rate: int, samples: int) -> None:
    pcm = np.random.default_rng(1).integers(-3000, 3000, samples, dtype=np.int16)
    assert phone_quality(pcm, rate).size == samples


@pytest.mark.parametrize(("rate_in", "rate_out"), [(8_000, 16_000), (24_000, 8_000)])
def test_a_long_call_in_20_ms_frames_stays_exact(rate_in: int, rate_out: int) -> None:
    """Caller audio on its way in and agent audio on its way out, one minute each."""
    start_ns, minute = 5_000_000_000, 60 * rate_in
    pcm = np.random.default_rng(2).integers(-3000, 3000, minute, dtype=np.int16)
    line = FrameResampler(rate_in, rate_out)
    out = [
        got
        for frame in frames_from_pcm(pcm, sample_rate=rate_in, t0_ns=start_ns)
        for got in line.push(frame)
    ]
    out += line.flush()
    assert len(out) == 3000
    assert {frame.pcm.size for frame in out} == {rate_out // 50}
    assert [frame.t_mono_ns for frame in out] == [start_ns + n * 20_000_000 for n in range(3000)]
    assert pcm_from_frames(out).size == 60 * rate_out
