"""A caller who talks over the greeting still hears that they talk to an AI."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from duplex.agent.prompts import (
    DISCLOSURE_TEXT,
    EMERGENCY_TEXT,
    NO_REPLY_TEXT,
    RECORDING_NOTICE,
    fixed_texts,
)
from duplex.agent.session import introduction
from duplex.core.cancel import CancelToken
from duplex.core.events import ConsentUpdateEvent
from duplex.core.types import AudioFrame, Done, TextDelta
from duplex.testing.fakes import FakeTTS

IT_IS_AN_AI = "I'm an AI assistant for this fictional clinic."
OPEN = "We are open on Saturday."


async def talk_over_the_greeting(
    make_harness: Callable[..., Any],
    said: list[str],
    *,
    after_ms: int = 0,
    recording: bool = False,
    languages: list[str] | None = None,
) -> Any:
    harness = make_harness(
        transcripts=said,
        scripts=[[TextDelta(OPEN), Done({}, "stop")]] * len(said),
        tts_frame_delay_ms=5.0,
    )
    if languages is not None:
        harness.asr._languages = languages
    await harness.start()
    if recording:
        harness.transport.inject_client_event(
            ConsentUpdateEvent(session_id="test-session", seq=1, recording=True)
        )
    await harness.run_until(lambda: harness.session.state == "speaking", max_steps=20)
    for _ in range(after_ms // 20):
        harness.inject_silence()
        await harness.pump()
    await harness.speak_then_silence(35, 0)
    assert harness.session.bargeins_confirmed == 1
    return harness


def heard(harness: Any) -> list[str]:
    return [event.text for event in harness.events_of("agent.text") if event.played]


async def next_answer(harness: Any, turn: int) -> None:
    await harness.run_until(
        lambda: harness.session.turns_committed == turn and harness.session.state == "listening",
        max_steps=2000,
    )


async def test_the_next_reply_says_it_once(make_harness: Callable[..., Any]) -> None:
    harness = await talk_over_the_greeting(make_harness, ["Are you open?", "And on Friday?"])
    await next_answer(harness, 1)
    assert heard(harness) == [IT_IS_AN_AI, OPEN]
    await harness.speak_then_silence(20, 0)
    await next_answer(harness, 2)
    assert heard(harness) == [IT_IS_AN_AI, OPEN, OPEN]
    await harness.close()


async def test_a_greeting_heard_to_its_end_is_not_repeated(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(
        transcripts=["Are you open?"], scripts=[[TextDelta(OPEN), Done({}, "stop")]]
    )
    await harness.start()
    await harness.run_until(lambda: heard(harness) == [DISCLOSURE_TEXT])
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await next_answer(harness, 1)
    assert heard(harness) == [DISCLOSURE_TEXT, OPEN]
    await harness.close()


async def test_who_heard_that_part_is_not_told_again(make_harness: Callable[..., Any]) -> None:
    """The caller cuts in at the very end, during "How can I help you today?"."""
    harness = make_harness()
    await harness.start()
    await harness.run_until(lambda: heard(harness) == [DISCLOSURE_TEXT])
    greeting_ms = sum(sent.frame.duration_ms for sent in harness.transport.accepted_frames())
    await harness.close()

    harness = await talk_over_the_greeting(
        make_harness, ["Are you open?"], after_ms=int(greeting_ms) - 200
    )
    await next_answer(harness, 1)
    assert heard(harness) == [OPEN]
    await harness.close()


async def test_cut_off_again_it_comes_again(make_harness: Callable[..., Any]) -> None:
    harness = await talk_over_the_greeting(make_harness, ["Hello?", "Are you open?"])
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    await harness.run_until(lambda: harness.session.state == "speaking")
    await harness.speak_then_silence(35, 0)
    await next_answer(harness, 2)
    assert heard(harness) == [IT_IS_AN_AI, OPEN]
    await harness.close()


async def test_it_comes_before_the_recording_notice(make_harness: Callable[..., Any]) -> None:
    harness = await talk_over_the_greeting(make_harness, ["Are you open?"], recording=True)
    await next_answer(harness, 1)
    assert heard(harness) == [IT_IS_AN_AI, RECORDING_NOTICE, OPEN]
    await harness.close()


async def test_an_emergency_text_goes_first(make_harness: Callable[..., Any]) -> None:
    harness = await talk_over_the_greeting(make_harness, ["My father has chest pain!"])
    await harness.run_until(harness.task.done, max_steps=2000)
    assert heard(harness) == [EMERGENCY_TEXT]
    await harness.close()


async def test_it_comes_before_please_say_it_again(make_harness: Callable[..., Any]) -> None:
    harness = await talk_over_the_greeting(make_harness, ["Are you open?"])

    async def broken() -> Any:
        raise RuntimeError("the recogniser failed")

    harness.session._asr_stream.finalize = broken
    await next_answer(harness, 1)
    assert heard(harness) == [IT_IS_AN_AI, NO_REPLY_TEXT]
    await harness.close()


async def test_a_french_caller_hears_it_in_french(make_harness: Callable[..., Any]) -> None:
    harness = await talk_over_the_greeting(
        make_harness, ["Vous ouvrez à quelle heure ?"], languages=["fr"]
    )
    await next_answer(harness, 1)
    assert heard(harness) == ["Je suis une assistante IA pour cette clinique fictive.", OPEN]
    await harness.close()


async def test_who_goes_on_in_french_hears_it_once_in_french(
    make_harness: Callable[..., Any],
) -> None:
    """The greeting was heard, but it was English."""
    said = ["Vous ouvrez à quelle heure ?", "Et samedi ?", "And on Sunday?", "Et lundi ?"]
    harness = make_harness(
        transcripts=said, scripts=[[TextDelta(OPEN), Done({}, "stop")]] * len(said)
    )
    harness.asr._languages = ["fr", "fr", "en", "fr"]
    await harness.start()
    await harness.run_until(lambda: heard(harness) == [DISCLOSURE_TEXT])
    await harness.run_until(lambda: harness.session.state == "listening")
    for turn in range(1, len(said) + 1):
        await harness.speak_then_silence(20, 0)
        await next_answer(harness, turn)
    french = "Je suis une assistante IA pour cette clinique fictive."
    assert heard(harness) == [DISCLOSURE_TEXT, french, OPEN, OPEN, OPEN, OPEN]
    await harness.close()


@pytest.mark.parametrize("still_on", [True, False])
async def test_and_once_in_french_that_the_call_is_recorded(
    make_harness: Callable[..., Any], still_on: bool
) -> None:
    said = ["Vous ouvrez à quelle heure ?", "Et samedi ?"]
    harness = make_harness(transcripts=said, scripts=[[TextDelta(OPEN), Done({}, "stop")]] * 2)
    harness.asr._languages = ["fr", "fr"]
    await harness.start()
    for seq, recording in enumerate((True, still_on), start=1):
        harness.transport.inject_client_event(
            ConsentUpdateEvent(session_id="test-session", seq=seq, recording=recording)
        )
    await harness.run_until(lambda: heard(harness) == [DISCLOSURE_TEXT, RECORDING_NOTICE])
    await harness.run_until(lambda: harness.session.state == "listening")
    for turn in (1, 2):
        await harness.speak_then_silence(20, 0)
        await next_answer(harness, turn)
    french = fixed_texts("fr")
    notices = [introduction(french.disclosure)] + [french.recording_notice] * still_on
    assert heard(harness)[2:] == [*notices, OPEN, OPEN]
    await harness.close()


async def test_a_french_emergency_text_goes_first(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(transcripts=["J'étouffe !"])
    await harness.start()
    await harness.run_until(lambda: heard(harness) == [DISCLOSURE_TEXT])
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(harness.task.done, max_steps=2000)
    assert heard(harness) == [DISCLOSURE_TEXT, fixed_texts("fr").emergency]


class VoiceDownAtFirst(FakeTTS):
    """Fails, or makes no sound, the first ``times`` that ``word`` comes up."""

    def __init__(self, clock: Any, word: str, *, times: int, fails: bool) -> None:
        super().__init__(clock=clock)
        self.word, self.times, self.fails = word, times, fails

    def synthesize(self, text: str, voice: str, cancel: CancelToken) -> AsyncIterator[AudioFrame]:
        if self.word not in text or not self.times:
            return super().synthesize(text, voice, cancel)
        self.times -= 1
        return self._nothing()

    async def _nothing(self) -> AsyncIterator[AudioFrame]:
        if self.fails:
            raise RuntimeError("the voice failed")
        nothing: list[AudioFrame] = []
        for frame in nothing:
            yield frame


@pytest.mark.parametrize("fails", [True, False], ids=["fails", "silent"])
@pytest.mark.parametrize("times", [1, 2])
async def test_a_voice_that_failed_in_the_greeting(
    make_harness: Callable[..., Any], fails: bool, times: int
) -> None:
    """The second time it is the repeated sentence that nobody hears."""
    harness = make_harness(
        transcripts=["Are you open?"] * 3, scripts=[[TextDelta(OPEN), Done({}, "stop")]] * 3
    )
    harness.session._tts = VoiceDownAtFirst(harness.clock, "AI", times=times, fails=fails)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    for turn in (1, 2, 3):
        await harness.speak_then_silence(20, 0)
        await next_answer(harness, turn)
    said = [OPEN, OPEN, OPEN]
    said.insert(times - 1, IT_IS_AN_AI)
    assert heard(harness) == said
    await harness.close()


@pytest.mark.parametrize("fails", [True, False], ids=["fails", "silent"])
async def test_a_voice_that_failed_in_the_recording_notice(
    make_harness: Callable[..., Any], fails: bool
) -> None:
    harness = make_harness(
        transcripts=["Are you open?"], scripts=[[TextDelta(OPEN), Done({}, "stop")]]
    )
    harness.session._tts = VoiceDownAtFirst(harness.clock, "recorded", times=1, fails=fails)
    await harness.start()
    harness.transport.inject_client_event(
        ConsentUpdateEvent(session_id="test-session", seq=1, recording=True)
    )
    await harness.run_until(lambda: heard(harness) == [DISCLOSURE_TEXT])
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await next_answer(harness, 1)
    assert heard(harness) == [DISCLOSURE_TEXT, RECORDING_NOTICE, OPEN]
    await harness.close()


@pytest.mark.parametrize(
    ("language", "sentence"),
    [("en", IT_IS_AN_AI), ("fr", "Je suis une assistante IA pour cette clinique fictive.")],
)
def test_every_greeting_has_the_sentence(language: str, sentence: str) -> None:
    assert introduction(fixed_texts(language).disclosure) == sentence
