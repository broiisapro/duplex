"""The recogniser's first guess at a short sound doesn't cut the agent off.

A transcript of the first quarter second is often wrong: "Get out of here." for
"Got it.". Words count once they cover 400 ms, and after 600 ms of speech the
session decides with what it has.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from duplex.core.types import ASREvent, AudioFrame, Done, TextDelta
from duplex.testing.fakes import FakeASR, FakeASRStream

SCRIPTS = [[TextDelta("Second answer."), Done({}, "stop")]]
MS = 1_000_000


class GuessingStream(FakeASRStream):
    """Gives each partial once, when the sound has lasted that long."""

    guesses: list[tuple[int, str]]
    start_ns: int | None = None

    async def push(self, frame: AudioFrame) -> None:
        if self.start_ns is None and frame.pcm.any():
            self.start_ns = frame.t_mono_ns
        self._pushed_ns += round(frame.duration_ms * MS)
        self._last_frame_ns = frame.t_mono_ns
        while self.guesses and self.start_ns is not None:
            at_ms, text = self.guesses[0]
            if frame.t_mono_ns - self.start_ns < at_ms * MS:
                return
            self.guesses.pop(0)
            await self._events.put(ASREvent("partial", text, frame.t_mono_ns, self._turn_id))


class GuessingASR(FakeASR):
    def __init__(self, guesses: Sequence[tuple[int, str]]) -> None:
        super().__init__([guesses[-1][1] if guesses else ""])
        self.guesses = list(guesses)

    def open(self, session_id: str) -> FakeASRStream:
        stream = GuessingStream(self, session_id)
        stream.guesses = self.guesses
        return stream


async def talk_over_the_agent(
    make_harness: Callable[..., Any], guesses: Sequence[tuple[int, str]], *, speech_ms: int
) -> tuple[int | None, int, str]:
    """Make a sound of ``speech_ms`` while the agent speaks.

    Returns when it was taken for an interruption, how often the agent went on,
    and the session's state at the end.
    """
    harness = make_harness(scripts=SCRIPTS, tts_frame_delay_ms=5.0)
    harness.session._asr = GuessingASR(guesses)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "speaking", max_steps=20)
    interrupted_at_ms = None
    first_state = ""
    for at_ms in range(0, speech_ms + 200, 20):
        if at_ms < speech_ms:
            harness.inject_speech()
        else:
            harness.inject_silence()
        await harness.pump()
        first_state = first_state or harness.session.state
        if interrupted_at_ms is None and harness.session.bargeins_confirmed:
            interrupted_at_ms = at_ms
    went_on, state = harness.session.false_pauses, harness.session.state
    await harness.close()
    assert first_state == "paused", "the agent goes quiet at once"
    return interrupted_at_ms, went_on, state


async def test_a_wrong_first_guess_does_not_interrupt(make_harness: Callable[..., Any]) -> None:
    guesses = [(240, "Get out of here."), (540, "Got it.")]
    result = await talk_over_the_agent(make_harness, guesses, speech_ms=580)
    assert result == (None, 1, "speaking")


async def test_words_interrupt_once_they_cover_400_ms(make_harness: Callable[..., Any]) -> None:
    guesses = [(240, "No."), (440, "No, wait.")]
    at_ms, _, _ = await talk_over_the_agent(make_harness, guesses, speech_ms=1000)
    assert at_ms is not None
    assert 440 <= at_ms <= 460


async def test_a_single_early_guess_counts_when_the_sound_ends(
    make_harness: Callable[..., Any],
) -> None:
    at_ms, _, _ = await talk_over_the_agent(make_harness, [(240, "Stop.")], speech_ms=480)
    assert at_ms is not None
    assert 480 <= at_ms <= 500


async def test_600_ms_of_speech_without_words_interrupts(make_harness: Callable[..., Any]) -> None:
    at_ms, _, _ = await talk_over_the_agent(make_harness, [], speech_ms=1000)
    assert at_ms is not None
    assert 580 <= at_ms <= 620
