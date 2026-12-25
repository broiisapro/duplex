"""Words the voice never said don't count as heard, so nothing is booked on them."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from agent.test_conversation_booking import (
    TODAY,
    SteppedModel,
    clinic,
    confirm_booking,
    find,
    newest,
    say,
)
from duplex.agent.config import SessionConfig
from duplex.agent.playback import Playback
from duplex.core.cancel import CancelToken
from duplex.core.clock import FakeClock
from duplex.core.types import AudioFrame, LLMEvent, Message, TextDelta
from duplex.testing.fakes import FakeTransport, FakeTTS
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy

ASK = "I'd like an initial assessment on Tuesday at two, please."


class SickVoice(FakeTTS):
    """Makes ``frames`` frames of any text with ``word`` in it, then stops or fails."""

    def __init__(self, clock: Any, word: str, frames: int, *, fails: bool) -> None:
        super().__init__(clock=clock)
        self.word, self.frames, self.fails = word, frames, fails
        #: The failure waits for this: earlier, it ends the whole turn.
        self.ready: Callable[[], bool] = lambda: True

    def synthesize(self, text: str, voice: str, cancel: CancelToken) -> AsyncIterator[AudioFrame]:
        frames = super().synthesize(text, voice, cancel)
        return self._sick(frames) if self.word in text else frames

    async def _sick(self, frames: AsyncIterator[AudioFrame]) -> AsyncIterator[AudioFrame]:
        while not self.ready():  # noqa: ASYNC110 - the fake clock only moves between steps
            await asyncio.sleep(0)
        left = self.frames
        async for frame in frames:
            if not left:
                break
            left -= 1
            yield frame
        if self.fails:
            raise RuntimeError("the voice failed")


def read_out(messages: list[Message]) -> list[LLMEvent]:
    return [TextDelta(newest(messages, "read_out"))]


def heard(harness: Any) -> list[str]:
    return [event.text for event in harness.events_of("agent.text") if event.played]


@pytest.mark.parametrize(
    ("word", "frames", "fails", "booked"),
    [
        ("a word nobody says", 0, True, 1),
        ("November", 0, True, 0),
        ("November", 3, True, 0),
        ("November", 0, False, 0),
        ("That's an", 0, False, 0),
    ],
    ids=["healthy", "no time", "half the time", "silent time", "silent start"],
)
async def test_an_appointment_that_was_not_heard_is_not_booked(
    make_harness: Callable[..., Any], word: str, frames: int, fails: bool, booked: int
) -> None:
    async with clinic() as http:
        before = len((await http.get("/admin/state")).json()["bookings"])
        steps = [find("tuesday", time="14:00"), read_out, confirm_booking, say("Anything else?")]
        harness = make_harness(
            transcripts=[ASK, "Yes, please book it."],
            provider_wrapper=lambda _inner, _clock: SteppedModel(steps),
            config=SessionConfig(today_iso=TODAY.isoformat(), session_id="voice"),
            tools=ClinicClient("http://clinic", client=http),
            policy=ToolPolicy(),
        )
        voice = SickVoice(harness.clock, word, frames, fails=fails)
        voice.ready = lambda: any(text.endswith("on Tuesday,") for text in heard(harness))
        if word == "That's an":
            voice.ready = lambda: True
        harness.session._tts = voice
        await harness.start()
        await harness.run_until(lambda: harness.events_of("agent.text") != [])
        await harness.run_until(lambda: harness.session.state == "listening")
        for turn in (1, 2):
            await harness.speak_then_silence(45, 0)
            await harness.run_until(
                lambda turn=turn: (
                    harness.session.turns_committed == turn and harness.session.state == "listening"
                ),
                max_steps=2000,
            )
        assert not any(word in text for text in heard(harness))
        after = len((await http.get("/admin/state")).json()["bookings"])
        await harness.close()
    assert after - before == booked


async def play(playback: Playback, clock: FakeClock, voice: FakeTTS, texts: list[str]) -> list[Any]:
    """Play the chunks of turn 1 one after the other; a failure takes the place of a result."""
    results = []
    for index, text in enumerate(texts):
        frames = voice.synthesize(text, "af_heart", CancelToken())
        task = asyncio.create_task(playback.submit(1, index, text, frames))
        for _ in range(500):
            for _ in range(40):
                await asyncio.sleep(0)
            if task.done():
                break
            clock.advance(20)
        results.append((await asyncio.gather(task, return_exceptions=True))[0])
    for _ in range(30):  # what a failed voice had made is still played
        clock.advance(20)
        for _ in range(40):
            await asyncio.sleep(0)
    return results


@pytest.mark.parametrize(
    ("frames", "fails", "text"),
    [
        (0, False, "one two seven"),
        (0, True, "one two seven"),
        (3, True, "one two three"),
        (6, True, "one two three four"),
    ],
)
async def test_only_words_with_sound_count_as_heard(frames: int, fails: bool, text: str) -> None:
    """The fake voice makes 60 ms, three frames, for each word.

    The count stops at a chunk that was heard in part.
    """
    clock = FakeClock()
    playback = Playback(FakeTransport(clock), clock)
    voice = SickVoice(clock, "three", frames, fails=fails)
    _, sick, last = await play(playback, clock, voice, ["one two", "three four five six", "seven"])
    assert isinstance(sick, RuntimeError) if fails else not sick.played
    assert last.played
    assert playback.played_text(1) == text
    await playback.aclose()


async def test_a_failed_first_chunk_counts_for_nothing() -> None:
    """Nothing has shown yet how long a word takes, so nothing is assumed."""
    clock = FakeClock()
    playback = Playback(FakeTransport(clock), clock)
    voice = SickVoice(clock, "three", 3, fails=True)
    await play(playback, clock, voice, ["three four five six"])
    assert playback.played_text(1) == ""
    assert playback.samples_per_word() is None
    await playback.aclose()
