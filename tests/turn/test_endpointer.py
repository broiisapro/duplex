"""Endpointer: decisions, cancellation, buffer bounds and the seeded fuzz.

Everything runs on :class:`~duplex.core.clock.FakeClock`; no wall-clock or
real audio is involved. The fuzz replays 1,000 seeded random VAD event
sequences against an oracle of the commit rule and requires exactly one
decision per committed turn, never before ``speech_end + eot_silence_ms``.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from duplex.core.clock import FakeClock
from duplex.core.types import AudioFrame, SpeechEnd, SpeechStart
from duplex.testing.fakes import FakeTurnDetector
from duplex.turn.endpointer import EndOfTurn, Endpointer, EndpointerConfig

FRAME_NS = 20_000_000
EOT_NS = 200_000_000
CAP_NS = 1_500_000_000


class SlowDetector:
    """Detector whose ``p_complete`` sleeps on the injected clock."""

    def __init__(self, delay_ms: float, probabilities: Sequence[float], clock: FakeClock) -> None:
        self.delay_ms = delay_ms
        self.probabilities = list(probabilities)
        self.clock = clock
        self.calls: list[np.ndarray] = []

    async def p_complete(self, audio_16k: np.ndarray) -> float:
        self.calls.append(np.asarray(audio_16k))
        await self.clock.sleep(self.delay_ms / 1000.0)
        index = min(len(self.calls) - 1, len(self.probabilities) - 1)
        return self.probabilities[index]


class RaisingDetector:
    """Detector that always raises."""

    async def p_complete(self, audio_16k: np.ndarray) -> float:
        raise RuntimeError("detector exploded")


def _frame(t_mono_ns: int, value: int = 0) -> AudioFrame:
    return AudioFrame(
        pcm=np.full(320, value, dtype=np.int16), sample_rate=16000, t_mono_ns=t_mono_ns
    )


def _frames(count: int, *, value: int = 0) -> list[AudioFrame]:
    return [_frame(index * FRAME_NS, value=index % 100) for index in range(count)]


async def _settle(clock: FakeClock, rounds: int = 8) -> None:
    for _ in range(rounds):
        await clock.settle()
        await asyncio.sleep(0)


def _start_turn(
    endpoint: Endpointer, frames: Sequence[AudioFrame], *, at: int = 5, value: int = 0
) -> None:
    for index, frame in enumerate(frames):
        endpoint.on_frame(frame)
        if index == at:
            endpoint.on_vad(SpeechStart(t_mono_ns=frame.t_mono_ns))


async def _advance(clock: FakeClock, ms: float) -> None:
    clock.advance(ms)
    await _settle(clock)


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="mode"):
        EndpointerConfig(mode="whatever")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="p_complete_threshold"):
        EndpointerConfig(p_complete_threshold=1.5)
    with pytest.raises(ValueError, match="non-negative"):
        EndpointerConfig(pre_roll_ms=-1)
    with pytest.raises(ValueError, match="max_silence_ms"):
        EndpointerConfig(eot_silence_ms=500, max_silence_ms=400)
    with pytest.raises(ValueError, match="max_detector_audio_s"):
        EndpointerConfig(max_detector_audio_s=0)


def test_module_uses_the_injected_clock_only() -> None:
    source = Path("src/duplex/turn/endpointer.py").read_text()
    assert "time.time" not in source
    assert "monotonic_ns" not in source
    assert "import time" not in source


async def test_complete_utterance_decides_semantically_at_eot_silence() -> None:
    clock = FakeClock()
    detector = FakeTurnDetector([0.9])
    endpoint = Endpointer(detector, clock)
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(20)
    _start_turn(endpoint, frames, at=5)
    speech_end_ns = frames[19].t_mono_ns  # 380 ms
    endpoint.on_vad(SpeechEnd(t_mono_ns=speech_end_ns))
    assert endpoint.in_turn is True
    await _settle(clock)

    await _advance(clock, 579)
    assert consumer.done() is False

    await _advance(clock, 1)
    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.reason == "semantic"
    assert decision.p_complete == pytest.approx(0.9)
    assert decision.speech_start_ns == frames[5].t_mono_ns
    assert decision.speech_end_ns == speech_end_ns
    assert decision.decided_ns == speech_end_ns + EOT_NS
    assert decision.turn_audio.size == 20 * 320
    assert endpoint.in_turn is False


async def test_detector_time_is_added_on_the_clock() -> None:
    clock = FakeClock()
    detector = SlowDetector(delay_ms=30.0, probabilities=[0.9], clock=clock)
    endpoint = Endpointer(detector, clock)
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(10)
    _start_turn(endpoint, frames, at=2)
    speech_end_ns = frames[9].t_mono_ns  # 180 ms
    endpoint.on_vad(SpeechEnd(t_mono_ns=speech_end_ns))
    await _settle(clock)

    await _advance(clock, 380)  # eot deadline; the detector call starts
    assert consumer.done() is False
    assert len(detector.calls) == 1

    await _advance(clock, 30)  # detector delay
    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.reason == "semantic"
    assert decision.decided_ns == speech_end_ns + EOT_NS + 30_000_000


async def test_semantic_decision_reports_the_detector_call_times() -> None:
    """The last detector call is bracketed for the eot_decision stage (§5)."""
    clock = FakeClock()
    detector = SlowDetector(delay_ms=30.0, probabilities=[0.9], clock=clock)
    endpoint = Endpointer(detector, clock)
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(10)
    _start_turn(endpoint, frames, at=2)
    speech_end_ns = frames[9].t_mono_ns
    endpoint.on_vad(SpeechEnd(t_mono_ns=speech_end_ns))
    await _settle(clock)
    await _advance(clock, 380)  # eot deadline: the detector call starts
    await _advance(clock, 30)  # its 30 ms of work

    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.reason == "semantic"
    assert decision.detector_start_ns == speech_end_ns + EOT_NS
    assert decision.detector_end_ns == decision.detector_start_ns + 30_000_000
    assert decision.detector_end_ns <= decision.decided_ns


async def test_a_detector_cut_at_the_cap_reports_its_timing() -> None:
    clock = FakeClock()
    detector = SlowDetector(delay_ms=5_000.0, probabilities=[0.99], clock=clock)
    endpoint = Endpointer(detector, clock)
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(10)
    _start_turn(endpoint, frames, at=2)
    speech_end_ns = frames[9].t_mono_ns
    endpoint.on_vad(SpeechEnd(t_mono_ns=speech_end_ns))
    await _settle(clock)

    await _advance(clock, 380)  # the detector call starts at the eot deadline
    await _advance(clock, 1300)  # the cap is reached while it sleeps
    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.reason == "cap"
    assert decision.detector_start_ns == speech_end_ns + EOT_NS
    assert decision.detector_end_ns == speech_end_ns + CAP_NS
    assert decision.detector_end_ns == decision.decided_ns


async def test_silence_mode_has_no_detector_timing() -> None:
    clock = FakeClock()
    detector = FakeTurnDetector([0.9])
    endpoint = Endpointer(detector, clock, EndpointerConfig(mode="silence"))
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(10)
    _start_turn(endpoint, frames, at=2)
    speech_end_ns = frames[9].t_mono_ns
    endpoint.on_vad(SpeechEnd(t_mono_ns=speech_end_ns))
    await _settle(clock)
    await _advance(clock, 880)  # speech_end + silence_only_ms

    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.reason == "silence"
    assert decision.detector_start_ns is None
    assert decision.detector_end_ns is None
    assert detector.calls == []


async def test_an_aborted_detector_call_is_not_reported() -> None:
    """A newer VAD event cancels the call; the turn continues, so no timing."""
    clock = FakeClock()
    detector = SlowDetector(delay_ms=100.0, probabilities=[0.9], clock=clock)
    endpoint = Endpointer(detector, clock)
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(10)
    _start_turn(endpoint, frames, at=2)
    speech_end_ns = frames[9].t_mono_ns
    endpoint.on_vad(SpeechEnd(t_mono_ns=speech_end_ns))
    await _settle(clock)
    await _advance(clock, 380)  # eot deadline: the call starts
    assert len(detector.calls) == 1

    endpoint.on_vad(SpeechStart(t_mono_ns=400_000_000))
    await _settle(clock)
    assert consumer.done() is False  # the newer speech cancelled the call
    endpoint.on_vad(SpeechEnd(t_mono_ns=600_000_000))
    await _settle(clock)

    # The next committed turn gets its own call (eot at 800 ms, 100 ms long);
    # the aborted call left no timing on the decision.
    await _advance(clock, 420)  # from 380 ms to the new eot deadline at 800 ms
    await _advance(clock, 100)  # the detector's work
    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.reason == "semantic"
    assert decision.speech_end_ns == 600_000_000
    assert decision.detector_start_ns == 800_000_000
    assert decision.detector_end_ns == 900_000_000
    assert len(detector.calls) == 2


async def test_incomplete_utterance_decides_at_the_cap() -> None:
    clock = FakeClock()
    detector = FakeTurnDetector([0.2])
    endpoint = Endpointer(detector, clock)
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(10)
    _start_turn(endpoint, frames, at=2)
    speech_end_ns = frames[9].t_mono_ns
    endpoint.on_vad(SpeechEnd(t_mono_ns=speech_end_ns))
    await _settle(clock)

    await _advance(clock, 1679)
    assert consumer.done() is False
    await _advance(clock, 1)
    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.reason == "cap"
    assert decision.p_complete == pytest.approx(0.2)
    assert decision.decided_ns == speech_end_ns + CAP_NS
    assert decision.speech_end_ns == speech_end_ns


async def test_detector_raising_counts_as_not_complete_and_decides_at_cap() -> None:
    clock = FakeClock()
    endpoint = Endpointer(RaisingDetector(), clock)
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(10)
    _start_turn(endpoint, frames, at=2)
    speech_end_ns = frames[9].t_mono_ns
    endpoint.on_vad(SpeechEnd(t_mono_ns=speech_end_ns))
    await _settle(clock)

    await _advance(clock, 1680)
    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.reason == "cap"
    assert decision.p_complete is None
    assert decision.decided_ns == speech_end_ns + CAP_NS


async def test_detector_slower_than_the_cap_decides_at_the_cap() -> None:
    clock = FakeClock()
    detector = SlowDetector(delay_ms=5_000.0, probabilities=[0.99], clock=clock)
    endpoint = Endpointer(detector, clock)
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(10)
    _start_turn(endpoint, frames, at=2)
    speech_end_ns = frames[9].t_mono_ns
    endpoint.on_vad(SpeechEnd(t_mono_ns=speech_end_ns))
    await _settle(clock)

    await _advance(clock, 380)  # eot deadline: the slow detector call starts
    assert consumer.done() is False
    assert len(detector.calls) == 1
    await _advance(clock, 1300)  # the cap is reached while the detector sleeps
    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.reason == "cap"
    assert decision.p_complete is None
    assert decision.decided_ns == speech_end_ns + CAP_NS
    assert endpoint.in_turn is False


async def test_speech_start_during_the_eot_wait_cancels_the_pending_decision() -> None:
    clock = FakeClock()
    detector = FakeTurnDetector([0.9])
    endpoint = Endpointer(detector, clock)
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(30)
    _start_turn(endpoint, frames, at=2)
    first_end_ns = frames[10].t_mono_ns  # 200 ms, deadline 400 ms
    endpoint.on_vad(SpeechEnd(t_mono_ns=first_end_ns))
    await _settle(clock)

    await _advance(clock, 350)  # inside the 200 ms wait
    endpoint.on_frame(_frame(350_000_000))
    endpoint.on_vad(SpeechStart(t_mono_ns=350_000_000))
    await _settle(clock)
    await _advance(clock, 500)  # pass the original deadline: still no decision
    assert consumer.done() is False

    second_end_ns = 850_000_000
    endpoint.on_frame(_frame(second_end_ns))
    endpoint.on_vad(SpeechEnd(t_mono_ns=second_end_ns))
    await _settle(clock)
    await _advance(clock, 200)
    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.speech_start_ns == frames[2].t_mono_ns
    assert decision.speech_end_ns == second_end_ns
    assert decision.decided_ns == second_end_ns + EOT_NS


async def test_speech_start_during_a_slow_detector_call_cancels_it() -> None:
    clock = FakeClock()
    detector = SlowDetector(delay_ms=300.0, probabilities=[0.1, 0.9], clock=clock)
    endpoint = Endpointer(detector, clock)
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(30)
    _start_turn(endpoint, frames, at=1)
    first_end_ns = frames[5].t_mono_ns  # 100 ms, deadline 300 ms
    endpoint.on_vad(SpeechEnd(t_mono_ns=first_end_ns))
    await _settle(clock)

    await _advance(clock, 300)  # the slow detector call starts at 300 ms (ends 600)
    assert len(detector.calls) == 1
    assert consumer.done() is False

    endpoint.on_frame(_frame(300_000_000))
    endpoint.on_vad(SpeechStart(t_mono_ns=300_000_000))
    await _settle(clock)
    await _advance(clock, 400)  # the first call would have returned by now
    assert consumer.done() is False, "the cancelled detector output must be ignored"

    second_end_ns = clock.now_ns()
    endpoint.on_frame(_frame(second_end_ns))
    endpoint.on_vad(SpeechEnd(t_mono_ns=second_end_ns))
    await _settle(clock)
    await _advance(clock, 200)  # second detector call starts
    assert consumer.done() is False
    assert len(detector.calls) == 2
    await _advance(clock, 300)  # ... and completes
    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.reason == "semantic"
    assert decision.p_complete == pytest.approx(0.9)
    assert decision.speech_end_ns == second_end_ns
    assert decision.decided_ns == second_end_ns + EOT_NS + 300_000_000


async def test_silence_mode_decides_at_silence_only_without_detector_calls() -> None:
    clock = FakeClock()
    detector = FakeTurnDetector([0.9])
    endpoint = Endpointer(detector, clock, EndpointerConfig(mode="silence"))
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(10)
    _start_turn(endpoint, frames, at=2)
    speech_end_ns = frames[9].t_mono_ns
    endpoint.on_vad(SpeechEnd(t_mono_ns=speech_end_ns))
    await _settle(clock)

    await _advance(clock, 879)
    assert consumer.done() is False
    await _advance(clock, 1)
    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.reason == "silence"
    assert decision.p_complete is None
    assert decision.decided_ns == speech_end_ns + 700_000_000
    assert detector.calls == []


async def test_pre_roll_is_the_last_200ms_before_the_turn() -> None:
    clock = FakeClock()
    endpoint = Endpointer(FakeTurnDetector([0.9]), clock, EndpointerConfig(mode="silence"))
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(15)
    _start_turn(endpoint, frames, at=14)  # SpeechStart on the last fed frame
    endpoint.on_vad(SpeechEnd(t_mono_ns=frames[14].t_mono_ns))
    await _settle(clock)
    await _advance(clock, 980)
    decision = await asyncio.wait_for(consumer, timeout=1.0)

    assert decision.turn_audio.size == 10 * 320
    assert np.array_equal(decision.turn_audio[:320], frames[5].pcm)
    assert np.array_equal(decision.turn_audio[-320:], frames[14].pcm)


async def test_turn_audio_is_bounded_to_15s_with_a_dropped_counter() -> None:
    clock = FakeClock()
    endpoint = Endpointer(FakeTurnDetector([0.9]), clock, EndpointerConfig(mode="silence"))
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    speech_frames = _frames(2, value=1)
    silence_frames = [_frame(40_000_000 + index * FRAME_NS, value=2) for index in range(1000)]
    for frame in speech_frames:
        endpoint.on_frame(frame)
    endpoint.on_vad(SpeechStart(t_mono_ns=speech_frames[0].t_mono_ns))
    for frame in silence_frames:
        endpoint.on_frame(frame)
    speech_end_ns = 240_000_000
    endpoint.on_vad(SpeechEnd(t_mono_ns=speech_end_ns))
    await _settle(clock)
    await _advance(clock, speech_end_ns / 1_000_000 + 700)
    decision = await asyncio.wait_for(consumer, timeout=1.0)

    assert decision.turn_audio.size == 240_000  # 15 s
    total = (len(speech_frames) + len(silence_frames)) * 320
    assert endpoint.dropped_turn_samples == total - 240_000


async def test_detector_receives_at_most_max_detector_audio() -> None:
    clock = FakeClock()
    detector = FakeTurnDetector([0.9])
    endpoint = Endpointer(detector, clock)
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(700)  # 14 s
    _start_turn(endpoint, frames, at=0)
    speech_end_ns = frames[-1].t_mono_ns  # 13.98 s
    endpoint.on_vad(SpeechEnd(t_mono_ns=speech_end_ns))
    await _settle(clock)
    await _advance(clock, speech_end_ns / 1_000_000 + 200)
    await asyncio.wait_for(consumer, timeout=1.0)

    assert len(detector.calls) == 1
    assert detector.calls[0].size == 8 * 16000


async def test_reset_mid_turn_drops_the_turn_and_keeps_waiting() -> None:
    clock = FakeClock()
    endpoint = Endpointer(FakeTurnDetector([0.9]), clock)
    consumer = asyncio.create_task(endpoint.next_end_of_turn())

    frames = _frames(20)
    _start_turn(endpoint, frames, at=2)
    endpoint.on_vad(SpeechEnd(t_mono_ns=frames[5].t_mono_ns))
    await _settle(clock)
    assert endpoint.in_turn is True

    endpoint.reset()
    await _settle(clock)
    in_turn_after_reset: bool = endpoint.in_turn
    assert in_turn_after_reset is False
    await _advance(clock, 2_000)
    assert consumer.done() is False, "a reset turn must never be decided"

    now_ns = clock.now_ns()
    endpoint.on_frame(_frame(now_ns))
    endpoint.on_vad(SpeechStart(t_mono_ns=now_ns))
    endpoint.on_vad(SpeechEnd(t_mono_ns=now_ns))
    await _settle(clock)
    await _advance(clock, 200)
    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.speech_start_ns == now_ns
    assert decision.reason == "semantic"


async def test_frame_rate_is_validated() -> None:
    endpoint = Endpointer(FakeTurnDetector([0.9]), FakeClock())
    frame = AudioFrame(pcm=np.zeros(480, dtype=np.int16), sample_rate=24000, t_mono_ns=0)
    with pytest.raises(ValueError, match="16000"):
        endpoint.on_frame(frame)


async def _fuzz_seed(seed: int) -> tuple[list[EndOfTurn], list[tuple[int, int]]]:
    """Feed one seeded random event sequence; return (decisions, oracle)."""
    rng = random.Random(seed)
    clock = FakeClock()
    endpoint = Endpointer(FakeTurnDetector([0.9]), clock, EndpointerConfig())
    results: list[EndOfTurn] = []

    async def drain() -> None:
        while True:
            results.append(await endpoint.next_end_of_turn())

    consumer = asyncio.create_task(drain())
    await _settle(clock)

    expected: list[tuple[int, int]] = []  # (speech_start_ns, speech_end_ns)
    segment_open = False
    pending_anchor_ns: int | None = None
    turn_start_ns = 0
    for _ in range(rng.randint(4, 30)):
        clock.advance(rng.randint(1, 300))
        now_ns = clock.now_ns()
        endpoint.on_frame(_frame(now_ns, value=rng.randint(0, 100)))
        roll = rng.random()
        if roll < 0.45:
            endpoint.on_vad(SpeechStart(t_mono_ns=now_ns))
            if not segment_open:
                segment_open = True
                turn_start_ns = now_ns
                pending_anchor_ns = None
        elif roll < 0.85 and segment_open:
            endpoint.on_vad(SpeechEnd(t_mono_ns=now_ns))
            pending_anchor_ns = now_ns
        await _settle(clock)
        # The 200 ms wait is inside this window: any pending anchor commits now
        # (detector p=0.9 -> semantic at speech_end + eot_silence_ms).
        await _advance(clock, 201)
        if segment_open and pending_anchor_ns is not None:
            expected.append((turn_start_ns, pending_anchor_ns))
            segment_open = False
            pending_anchor_ns = None
    if segment_open and pending_anchor_ns is not None:
        expected.append((turn_start_ns, pending_anchor_ns))

    clock.advance(2_000)
    await _settle(clock, rounds=10)
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer
    return results, expected


async def test_fuzz_1000_seeded_sequences() -> None:
    """Exactly one decision per committed turn, never before speech_end + 200 ms.

    The seeds run concurrently on one loop (each with its own FakeClock), so
    the fuzz stays fast on a loaded machine without weakening the oracle.
    """
    outcomes = await asyncio.gather(
        *(asyncio.create_task(_fuzz_seed(seed)) for seed in range(1000))
    )
    for seed, (results, expected) in enumerate(outcomes):
        assert len(results) == len(expected), f"seed {seed}: {results} vs {expected}"
        for decision, (start_ns, end_ns) in zip(results, expected, strict=True):
            assert decision.speech_start_ns == start_ns, f"seed {seed}"
            assert decision.speech_end_ns == end_ns, f"seed {seed}"
            assert decision.decided_ns >= decision.speech_end_ns + EOT_NS, f"seed {seed}"
            assert decision.decided_ns <= decision.speech_end_ns + CAP_NS, f"seed {seed}"
            assert decision.reason in ("semantic", "cap"), f"seed {seed}"
        anchors = [decision.speech_end_ns for decision in results]
        assert anchors == sorted(set(anchors)), f"seed {seed}: anchors {anchors}"
        decided = [decision.decided_ns for decision in results]
        assert decided == sorted(decided), f"seed {seed}: decided {decided}"


# -- asking the detector a second time ----------------------------------------

TWICE = EndpointerConfig(eot_recheck_ms=400, p_complete_first=0.7)


async def _silence_after_speech(
    endpoint: Endpointer, clock: FakeClock
) -> tuple[asyncio.Task[EndOfTurn], int]:
    """Say 200 ms, stop, and bring the clock to the end of the speech."""
    consumer = asyncio.create_task(endpoint.next_end_of_turn())
    frames = _frames(10)
    _start_turn(endpoint, frames, at=2)
    speech_end_ns = frames[9].t_mono_ns  # 180 ms
    endpoint.on_vad(SpeechEnd(t_mono_ns=speech_end_ns))
    await _settle(clock)
    await _advance(clock, 180)
    return consumer, speech_end_ns


@pytest.mark.parametrize(
    ("answers", "waited_ms", "reason", "asked"),
    [
        ([0.7], 200, "semantic", 1),
        ([0.69, 0.5], 400, "semantic", 2),
        ([0.1, 0.9], 400, "semantic", 2),
        ([0.69, 0.49], 1500, "cap", 2),
    ],
)
async def test_an_unsure_detector_is_asked_once_more(
    answers: list[float], waited_ms: int, reason: str, asked: int
) -> None:
    clock = FakeClock()
    detector = FakeTurnDetector(answers)
    consumer, speech_end_ns = await _silence_after_speech(Endpointer(detector, clock, TWICE), clock)
    for _ in range(waited_ms // 20):
        assert not consumer.done()
        await _advance(clock, 20)
    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.reason == reason
    assert decision.p_complete == pytest.approx(answers[-1])
    assert decision.decided_ns == speech_end_ns + waited_ms * 1_000_000
    assert len(detector.calls) == asked
    assert decision.detector_start_ns == speech_end_ns + (200 if asked == 1 else 400) * 1_000_000


async def test_speech_between_the_two_questions_goes_on_with_the_turn() -> None:
    clock = FakeClock()
    detector = FakeTurnDetector([0.6, 0.9])
    endpoint = Endpointer(detector, clock, TWICE)
    consumer, speech_end_ns = await _silence_after_speech(endpoint, clock)
    await _advance(clock, 300)
    assert len(detector.calls) == 1
    endpoint.on_vad(SpeechStart(t_mono_ns=speech_end_ns + 300_000_000))
    await _advance(clock, 1500)
    assert not consumer.done()
    assert len(detector.calls) == 1  # nothing is asked while the caller speaks
    second_end_ns = clock.now_ns()
    endpoint.on_vad(SpeechEnd(t_mono_ns=second_end_ns))
    await _settle(clock)
    await _advance(clock, 200)
    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.speech_end_ns == second_end_ns


async def test_a_detector_that_failed_gets_a_second_chance() -> None:
    class FailsOnce(FakeTurnDetector):
        async def p_complete(self, audio_16k: Any) -> float:
            answer = await super().p_complete(audio_16k)
            if len(self.calls) == 1:
                raise RuntimeError("busy")
            return answer

    clock = FakeClock()
    consumer, speech_end_ns = await _silence_after_speech(
        Endpointer(FailsOnce([0.9, 0.9]), clock, TWICE), clock
    )
    await _advance(clock, 200)
    assert not consumer.done()
    await _advance(clock, 200)
    decision = await asyncio.wait_for(consumer, timeout=1.0)
    assert decision.decided_ns == speech_end_ns + 400_000_000


@pytest.mark.parametrize(
    ("changes", "name"),
    [
        ({"eot_recheck_ms": 200}, "eot_recheck_ms"),
        ({"eot_recheck_ms": 1500}, "eot_recheck_ms"),
        ({"eot_recheck_ms": -1}, "eot_recheck_ms"),
        ({"p_complete_first": 1.1}, "p_complete_first"),
    ],
)
def test_the_second_question_must_fit_between_the_first_and_the_cap(
    changes: dict[str, Any], name: str
) -> None:
    with pytest.raises(ValueError, match=name):
        EndpointerConfig(**changes)
