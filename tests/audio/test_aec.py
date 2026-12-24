"""Echo cancelling on real speech with a made-up room (runs WebRTC, no model)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray

from duplex.audio.aec import MAX_FAR_MS, EchoCanceller
from duplex.audio.frames import frames_from_pcm, pcm_from_frames
from duplex.audio.resample import resample
from duplex.audio.vad import SileroVAD, default_silero_model_path
from duplex.core.types import AudioFrame, SpeechStart

FIXTURES = Path(__file__).parents[2] / "fixtures" / "audio"
RATE = 16000
FRAME = 320

Pcm = NDArray[np.int16]
Samples = NDArray[np.float64]


def speech(*names: str) -> Pcm:
    return np.concatenate([sf.read(FIXTURES / f"{n}.wav", dtype="int16")[0] for n in names])


def level_db(samples: NDArray[np.generic]) -> float:
    return float(10 * np.log10(np.mean(samples.astype(np.float64) ** 2) + 1e-3))


def echo_of(agent: Pcm, *, delay_ms: int, gain_db: float) -> Samples:
    """``agent`` as the caller's microphone hears it: late, quieter, with reverb."""
    rng = np.random.default_rng(7)
    n = RATE * 120 // 1000
    room = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.02 * RATE)) * 0.3
    room[0] = 1.0
    wet = np.convolve(agent.astype(np.float64), room)
    late = np.concatenate([np.zeros(RATE * delay_ms // 1000), wet])[: len(agent)]
    scale = 10 ** ((level_db(agent) + gain_db - level_db(late)) / 20)
    return np.asarray(late * scale)


def microphone(*parts: Samples) -> Pcm:
    noise = np.random.default_rng(8).standard_normal(len(parts[0])) * 8
    return np.clip(sum(parts, noise), -32768, 32767).astype(np.int16)


def cancel(near: Pcm, agent: Pcm, *, ahead: int = 0) -> Pcm:
    """Run a call: the agent's 24 kHz audio in, the caller's 16 kHz audio through.

    ``ahead`` is how many frames the agent's audio is handed over before it plays.
    """
    canceller = EchoCanceller()
    far = frames_from_pcm(resample(agent, RATE, 24000), 24000, t0_ns=0)
    out = []
    for index, frame in enumerate(frames_from_pcm(near, RATE, t0_ns=0)):
        first = 0 if index == 0 else index + ahead
        for played in far[first : index + ahead + 1]:
            canceller.push_far(played)
        out.append(canceller.process(frame))
    return pcm_from_frames(out)


@pytest.fixture(scope="module")
def agent() -> Pcm:
    pcm = speech("complete", "book_tuesday", "incomplete")
    return pcm[: len(pcm) // FRAME * FRAME]


@pytest.mark.parametrize("delay_ms", [40, 150, 400])
@pytest.mark.parametrize("ahead", [0, 10], ids=["as-played", "200ms-ahead"])
def test_echo_is_at_least_15_db_quieter(agent: Pcm, delay_ms: int, ahead: int) -> None:
    near = microphone(echo_of(agent, delay_ms=delay_ms, gain_db=-20))
    out = cancel(near, agent, ahead=ahead)
    assert level_db(near) - level_db(out) >= 15


def test_a_caller_talking_over_the_echo_survives(agent: Pcm) -> None:
    caller = speech("hours")
    sound = np.flatnonzero(np.abs(caller) > 330)
    caller = caller[sound[0] : sound[-1]]
    start = 5 * RATE
    clean = np.zeros(len(agent))
    clean[start : start + len(caller)] = caller
    near = microphone(clean, echo_of(agent, delay_ms=150, gain_db=-20))

    out = cancel(near, agent)

    late = 128  # the canceller's own 8 ms
    talking = slice(start, start + len(caller))
    loud = level_db(clean[talking]) - 15
    lost = [
        level_db(clean[at : at + FRAME]) - level_db(out[at + late : at + late + FRAME])
        for at in range(start, start + len(caller) - FRAME, FRAME)
        if level_db(clean[at : at + FRAME]) > loud
    ]
    assert np.median(lost) < 6, "most of the caller's speech must stay within 6 dB"


def test_it_adds_at_most_10_ms() -> None:
    near = speech("complete")
    near = near[: len(near) // FRAME * FRAME]
    out = cancel(near, np.zeros(len(near), dtype=np.int16))
    a, b = near.astype(np.float64), out.astype(np.float64)
    # The built-in low cut shifts the lowest sounds, so compare what's above it.
    spectrum = np.fft.rfft(a) * np.conj(np.fft.rfft(b))
    spectrum[np.fft.rfftfreq(len(a), 1 / RATE) < 1000] = 0
    match = np.fft.irfft(np.conj(spectrum), len(a))
    late = int(np.argmax(match[: RATE // 10]))
    assert 0 < late <= RATE * 10 // 1000


def test_length_time_and_turn_are_kept() -> None:
    canceller = EchoCanceller()
    near = AudioFrame(pcm=np.ones(FRAME, np.int16), sample_rate=RATE, t_mono_ns=42, turn_id=3)
    out = canceller.process(near)
    assert (len(out.pcm), out.sample_rate, out.t_mono_ns, out.turn_id) == (FRAME, RATE, 42, 3)
    assert out.pcm.dtype == np.int16
    assert near.pcm.tolist() == [1] * FRAME, "the caller's own frame must not change"


def test_the_agents_audio_is_kept_for_a_limited_time() -> None:
    canceller = EchoCanceller()
    frame = AudioFrame(pcm=np.zeros(480, np.int16), sample_rate=24000, t_mono_ns=0)
    for _ in range(MAX_FAR_MS // 20 + 5):
        canceller.push_far(frame)
    assert canceller.waiting_ms == MAX_FAR_MS
    canceller.process(AudioFrame(pcm=np.zeros(FRAME, np.int16), sample_rate=RATE, t_mono_ns=0))
    assert canceller.waiting_ms == MAX_FAR_MS - 20
    canceller.clear_far()
    assert canceller.waiting_ms == 0


def test_frames_that_are_not_whole_10_ms_blocks_are_rejected() -> None:
    canceller = EchoCanceller()
    odd = AudioFrame(pcm=np.zeros(321, np.int16), sample_rate=RATE, t_mono_ns=0)
    with pytest.raises(ValueError, match="10 ms"):
        canceller.process(odd)
    with pytest.raises(ValueError, match="10 ms"):
        canceller.push_far(odd)


def test_a_pause_in_the_agents_speech_does_not_start_it_over(agent: Pcm) -> None:
    """Without an echo it lets the caller through once it has learned that."""
    pause = np.zeros(2 * RATE, np.int16)
    whole = np.concatenate([agent, agent, pause, agent])
    speaks_again = 2 * len(agent) + len(pause)
    caller = speech("hours")
    start = speaks_again + RATE // 2
    clean = np.zeros(len(whole))
    clean[start : start + len(caller)] = caller

    canceller = EchoCanceller()
    far = frames_from_pcm(resample(whole, RATE, 24000), 24000, t0_ns=0)
    out = []
    for index, frame in enumerate(frames_from_pcm(microphone(clean), RATE, t0_ns=0)):
        if not 2 * len(agent) <= index * FRAME < speaks_again:
            canceller.push_far(far[index])
        out.append(canceller.process(frame))

    talking = slice(start, start + len(caller))
    assert level_db(clean[talking]) - level_db(pcm_from_frames(out)[talking]) < 1


@pytest.mark.skipif(not default_silero_model_path().is_file(), reason="model missing: silero-vad")
def test_voice_detection_hears_the_caller_and_not_the_echo(agent: Pcm) -> None:
    caller = speech("hours")
    start = 5 * RATE
    talking = np.zeros(len(agent))
    talking[start : start + len(caller)] = caller
    echo = echo_of(agent, delay_ms=150, gain_db=-20)

    def starts(pcm: Pcm) -> list[int]:
        vad = SileroVAD()
        events = [e for f in frames_from_pcm(pcm, RATE, t0_ns=0) for e in vad.process(f)]
        return [e.t_mono_ns // 1_000_000 for e in events if isinstance(e, SpeechStart)]

    alone = microphone(echo)
    assert starts(alone), "without the canceller the agent hears itself"
    assert starts(cancel(alone, agent)) == []
    both = starts(cancel(microphone(echo, talking), agent))
    assert both
    assert all(5000 <= at <= 5000 + len(caller) * 1000 // RATE for at in both)
