"""Tests for the AudioFrame adapters: exact frames, exact timestamps, no drift."""

from __future__ import annotations

import numpy as np
import pytest

from duplex.audio.frames import FrameResampler, frame_dbfs, frames_from_pcm, pcm_from_frames
from duplex.core.types import AudioFrame
from duplex.testing.fixtures import silence_pcm, tone_pcm

RATES = (8000, 16000, 24000, 48000)
FRAME_NS = 20_000_000


def _tone_frames(
    sample_rate: int, seconds: float, *, t0_ns: int = 1_000_000_000, turn_id: int | None = 5
) -> list[AudioFrame]:
    return frames_from_pcm(
        tone_pcm(round(sample_rate * seconds), sample_rate=sample_rate),
        sample_rate,
        t0_ns,
        turn_id=turn_id,
    )


@pytest.mark.parametrize("sample_rate", RATES)
def test_frames_from_pcm_exact_sizes_timestamps_and_round_trip(sample_rate: int) -> None:
    pcm = tone_pcm(sample_rate * 3 // 2, sample_rate=sample_rate)
    frames = frames_from_pcm(pcm, sample_rate, t0_ns=1234, turn_id=7)

    assert len(frames) == 75
    for index, frame in enumerate(frames):
        assert frame.sample_rate == sample_rate
        assert len(frame.pcm) == sample_rate // 50
        assert frame.duration_ms == pytest.approx(20.0, abs=1e-9)
        assert frame.t_mono_ns == 1234 + index * FRAME_NS
        assert frame.turn_id == 7
    assert np.array_equal(pcm_from_frames(frames), pcm)


def test_frames_from_pcm_pads_or_drops_the_tail() -> None:
    pcm = tone_pcm(500, sample_rate=16000)

    padded = frames_from_pcm(pcm, 16000, 0)
    assert len(padded) == 2
    assert np.array_equal(padded[0].pcm, pcm[:320])
    assert np.all(padded[1].pcm[:180] == pcm[320:])
    assert np.all(padded[1].pcm[180:] == 0)
    assert padded[1].t_mono_ns == FRAME_NS

    dropped = frames_from_pcm(pcm, 16000, 0, pad_tail=False)
    assert len(dropped) == 1
    assert np.array_equal(dropped[0].pcm, pcm[:320])


def test_frames_from_pcm_empty_input_and_custom_frame_ms() -> None:
    assert frames_from_pcm(np.empty(0, dtype=np.int16), 16000, 0) == []
    pcm = tone_pcm(1000, sample_rate=16000)
    frames = frames_from_pcm(pcm, 16000, 5, frame_ms=10, turn_id=None)
    assert len(frames) == 7  # 62.5 ms -> 7 x 10 ms frames, last padded
    assert len(frames[0].pcm) == 160
    assert frames[3].t_mono_ns == 5 + 3 * 10_000_000
    assert all(frame.turn_id is None for frame in frames)


def test_frames_from_pcm_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        frames_from_pcm(np.zeros((2, 320), dtype=np.int16), 16000, 0)
    with pytest.raises(TypeError, match="int16"):
        frames_from_pcm(np.zeros(320, dtype=np.float32), 16000, 0)


def test_timestamps_do_not_drift_over_60_seconds() -> None:
    for sample_rate in RATES:
        frames = _tone_frames(sample_rate, 60.0, t0_ns=17)
        assert len(frames) == 3000
        assert frames[-1].t_mono_ns == 17 + 2999 * FRAME_NS
        assert [frame.t_mono_ns for frame in frames] == [
            17 + index * FRAME_NS for index in range(3000)
        ]


def test_pcm_from_frames_rejects_mixed_rates() -> None:
    frames = frames_from_pcm(tone_pcm(320, sample_rate=16000), 16000, 0, turn_id=1)
    frames += frames_from_pcm(tone_pcm(480, sample_rate=24000), 24000, 0, turn_id=1)
    with pytest.raises(ValueError, match="sample rate"):
        pcm_from_frames(frames)


def test_pcm_from_frames_empty() -> None:
    pcm = pcm_from_frames([])
    assert pcm.dtype == np.int16
    assert pcm.size == 0


def test_frame_dbfs_silence_is_floored_and_tones_read_back() -> None:
    silence = AudioFrame(pcm=silence_pcm(320), sample_rate=16000, t_mono_ns=0)
    assert frame_dbfs(silence) == -120.0
    amplitude = round(32768 * 10 ** (-20.0 / 20.0) * np.sqrt(2))
    tone = AudioFrame(
        pcm=tone_pcm(320, sample_rate=16000, amplitude=amplitude, freq_hz=440.0),
        sample_rate=16000,
        t_mono_ns=0,
    )
    assert frame_dbfs(tone) == pytest.approx(-20.0, abs=0.3)


@pytest.mark.parametrize(
    ("sr_in", "sr_out"),
    [(16000, 24000), (24000, 16000), (48000, 16000), (16000, 48000), (48000, 24000)],
)
def test_frame_resampler_60s_has_exact_frames_timestamps_and_turn(sr_in: int, sr_out: int) -> None:
    resampler = FrameResampler(sr_in, sr_out)
    collected: list[AudioFrame] = []
    for frame in _tone_frames(sr_in, 60.0, t0_ns=1_000_000_000, turn_id=5):
        collected.extend(resampler.push(frame))
    collected.extend(resampler.flush())

    assert len(collected) == 3000
    for index, frame in enumerate(collected):
        assert frame.sample_rate == sr_out
        assert len(frame.pcm) == sr_out // 50
        assert frame.duration_ms == pytest.approx(20.0, abs=1e-9)
        assert frame.t_mono_ns == 1_000_000_000 + index * FRAME_NS
        assert frame.turn_id == 5


@pytest.mark.parametrize(("sr_in", "sr_out"), [(16000, 24000), (24000, 16000), (48000, 16000)])
def test_frame_resampler_round_trip_preserves_sample_count(sr_in: int, sr_out: int) -> None:
    original = tone_pcm(sr_in * 60, sample_rate=sr_in)
    up = FrameResampler(sr_in, sr_out)
    down = FrameResampler(sr_out, sr_in)
    output: list[AudioFrame] = []
    for frame in frames_from_pcm(original, sr_in, 0, turn_id=3):
        for mid in up.push(frame):
            output.extend(down.push(mid))
    for mid in up.flush():
        output.extend(down.push(mid))
    output.extend(down.flush())

    assert len(output) == 3000
    pcm = pcm_from_frames(output)
    assert pcm.size == original.size
    assert np.count_nonzero(pcm) > 0
    assert [frame.t_mono_ns for frame in output] == [index * FRAME_NS for index in range(3000)]
    assert all(frame.turn_id == 3 for frame in output)


def test_frame_resampler_full_scale_signal_survives_the_round_trip() -> None:
    original = tone_pcm(32000, sample_rate=16000, amplitude=30000)
    up = FrameResampler(16000, 24000)
    down = FrameResampler(24000, 16000)
    output: list[int] = []
    for frame in frames_from_pcm(original, 16000, 0):
        for mid in up.push(frame):
            for out in down.push(mid):
                output.extend(out.pcm.tolist())
    for mid in up.flush():
        for out in down.push(mid):
            output.extend(out.pcm.tolist())
    for out in down.flush():
        output.extend(out.pcm.tolist())
    recovered = np.array(output, dtype=np.int16)
    assert recovered.size == original.size
    assert float(np.sqrt(np.mean(recovered.astype(np.float64) ** 2))) == pytest.approx(
        float(np.sqrt(np.mean(original.astype(np.float64) ** 2))), rel=0.05
    )


def test_frame_resampler_lookahead_and_flush() -> None:
    resampler = FrameResampler(16000, 24000)
    frames = frames_from_pcm(tone_pcm(320, sample_rate=16000), 16000, t0_ns=99, turn_id=1)
    produced = resampler.push(frames[0])
    assert all(len(frame.pcm) == 480 for frame in produced)
    tail = resampler.flush()
    combined = [*produced, *tail]
    assert pcm_from_frames(combined).size == 480  # 20 ms at 16 kHz is 20 ms at 24 kHz
    assert [frame.t_mono_ns for frame in combined] == [
        99 + index * FRAME_NS for index in range(len(combined))
    ]
    assert all(frame.turn_id == 1 for frame in combined)
    assert resampler.flush() == []


def test_frame_resampler_rejects_wrong_rate_and_push_after_flush() -> None:
    resampler = FrameResampler(16000, 24000)
    frame = AudioFrame(pcm=np.zeros(480, dtype=np.int16), sample_rate=24000, t_mono_ns=0)
    with pytest.raises(ValueError, match="16000"):
        resampler.push(frame)
    resampler.push(AudioFrame(pcm=np.zeros(320, dtype=np.int16), sample_rate=16000, t_mono_ns=0))
    resampler.flush()
    with pytest.raises(RuntimeError, match="after flush"):
        resampler.push(
            AudioFrame(pcm=np.zeros(320, dtype=np.int16), sample_rate=16000, t_mono_ns=0)
        )
