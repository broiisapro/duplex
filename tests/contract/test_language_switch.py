"""A caller changes language in the middle of a booking, on every kind of line.

Each part has its own tests. These cover the places where they meet: the words
decide the language (:func:`duplex.asr.language.language_of`), the language
changes the session's voice, sentences and confirmation rules, and the clinic
holds the result. The sound is recorded speech through the real voice detection:
clean, as a phone carries it, and as a phone carries it from a noisy room. Only
the recogniser's words, the model's choices and the agent's voice are scripted.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray

from agent.test_conversation_booking import (
    TODAY,
    Step,
    SteppedModel,
    clinic,
    confirm_booking,
    find,
    newest,
)
from duplex.agent.config import SessionConfig
from duplex.agent.prompts import fixed_texts
from duplex.asr.language import language_of
from duplex.audio.phone import phone_quality
from duplex.audio.vad import SileroVAD, load_silero_session
from duplex.core.cancel import CancelToken
from duplex.core.types import AudioFrame, LLMEvent, Message, TextDelta
from duplex.testing.fakes import FakeASR, FakeTTS
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy
from duplex.tts import voice_for
from duplex_eval.noise import noise_from_spec

FIXTURES = Path(__file__).parents[2] / "fixtures" / "audio"
FRAME = 320
EN, FR = fixed_texts("en"), fixed_texts("fr")
ENGLISH_VOICE, FRENCH_VOICE = SessionConfig().voice, voice_for("fr")
TUESDAY, WEDNESDAY = "2026-11-03T14:00", "2026-11-04T13:00"

Pcm = NDArray[np.int16]
type Line = Callable[[Pcm, int], Pcm]


def clean(pcm: Pcm, _at: int) -> Pcm:
    return pcm


def phone(pcm: Pcm, _at: int) -> Pcm:
    return phone_quality(pcm, 16000)


_ROOM: Pcm = noise_from_spec("pink@-45dB", 16000, seed=11)


def phone_in_a_noisy_room(pcm: Pcm, at: int) -> Pcm:
    """Pink noise under everything the caller sends, silence included."""
    noise = np.take(_ROOM, np.arange(at, at + len(pcm)), mode="wrap")
    mixed = np.clip(pcm.astype(np.int32) + noise, -32768, 32767).astype(np.int16)
    return phone_quality(mixed, 16000)


LINES: list[Line] = [clean, phone, phone_in_a_noisy_room]


@pytest.fixture(scope="module")
def silero() -> Any:
    try:
        return load_silero_session()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


@pytest.fixture(params=LINES, ids=lambda line: line.__name__)
def line(request: pytest.FixtureRequest) -> Line:
    chosen: Line = request.param
    return chosen


class Voices(FakeTTS):
    """Remembers which voice said what."""

    def __init__(self, clock: Any) -> None:
        super().__init__(clock=clock)
        self.said: list[tuple[str, str]] = []

    def synthesize(self, text: str, voice: str, cancel: CancelToken) -> AsyncIterator[AudioFrame]:
        self.said.append((voice, text))
        return super().synthesize(text, voice, cancel)


class Call:
    """One call: the caller's end of the line, and what the clinic holds after it."""

    def __init__(self, harness: Any, line: Line, words: Sequence[str]) -> None:
        self.harness = harness
        self.booked: list[str] = []
        self._line = line
        self._words = words
        self._sent = 0
        self._silence = self._quiet()

    def _through_the_line(self, pcm: Pcm) -> Iterator[Pcm]:
        sound = self._line(pcm, self._sent)
        self._sent += len(pcm)
        for at in range(0, len(sound) - FRAME + 1, FRAME):
            yield sound[at : at + FRAME]

    def _quiet(self) -> Iterator[Pcm]:
        while True:
            yield from self._through_the_line(np.zeros(16000, np.int16))

    async def _send(self, pcm: Pcm) -> None:
        now = self.harness.clock.now_ns()
        self.harness.transport.inject_audio(AudioFrame(pcm, 16000, now))
        await self.harness.pump()

    async def listen(self, until: Callable[[], bool], *, seconds: int = 60) -> None:
        for _ in range(seconds * 50):
            if until():
                return
            await self._send(next(self._silence))
        raise AssertionError("it never happened")

    async def say(self, turn: int) -> None:
        """Send a recording in the language of the words of caller turn ``turn``."""
        name = "french" if language_of(self._words[turn - 1]) == "fr" else "complete"
        pcm = sf.read(FIXTURES / f"{name}.wav", dtype="int16")[0]
        for frame in self._through_the_line(pcm):
            await self._send(frame)

    async def hold(self) -> None:
        session = self.harness.session
        await self.harness.start(join=False)
        await self.listen(lambda: self.harness.events_of("agent.text") != [])
        await self.listen(lambda: session.state == "listening")
        for turn in range(1, len(self._words) + 1):
            await self.say(turn)
            await self.listen(
                lambda turn=turn: (  # type: ignore[misc]
                    session.turns_committed == turn and session.state in ("listening", "ended")
                )
            )

    def said(self, turn: int) -> tuple[str, str]:
        """The language of the voice in caller turn ``turn``, and what it said.

        Fails when a turn mixes the voices. The words before a slow lookup count
        for the voice, but are left out of the text.
        """
        texts = self.harness.events_of("agent.text")
        voices = [voice for voice, _text in self.harness.tts.said]
        spoken = [
            (voice, event.text)
            for voice, event in zip(voices, texts, strict=True)
            if event.turn_id == turn
        ]
        (voice,) = {voice for voice, _text in spoken}
        fillers = (EN.filler, FR.filler)
        text = " ".join(text for _voice, text in spoken if text not in fillers)
        return {ENGLISH_VOICE: "en", FRENCH_VOICE: "fr"}[voice], text


async def hold_a_call(
    make_harness: Callable[..., Any],
    silero: Any,
    line: Line,
    words: Sequence[str],
    model: Sequence[Step],
) -> Call:
    async with clinic() as http:
        before = {b["booking_id"] for b in (await http.get("/admin/state")).json()["bookings"]}
        harness = make_harness(
            vad=SileroVAD(session=silero),
            provider_wrapper=lambda _inner, _clock: SteppedModel(model),
            tools=ClinicClient("http://clinic", client=http, today=TODAY),
            policy=ToolPolicy(),
            config=SessionConfig(today_iso=TODAY.isoformat(), session_id="switch"),
        )
        languages = [language_of(text) for text in words]
        harness.session._asr = FakeASR(words, languages=languages, clock=harness.clock)
        harness.session._tts = harness.tts = Voices(harness.clock)
        call = Call(harness, line, words)
        await call.hold()
        bookings = (await http.get("/admin/state")).json()["bookings"]
        await harness.close()
    call.booked = [
        b["slot"]["start"][:16]
        for b in bookings
        if b["booking_id"] not in before and b["status"] == "booked"
    ]
    return call


def read_out(messages: list[Message]) -> list[LLMEvent]:
    """Say what the clinic wants said, in the language it wrote it in."""
    return [TextDelta(newest(messages, "read_out"))]


#: The first French answer says it, because the greeting was English.
FRENCH_AI_SENTENCE = "Je suis une assistante IA pour cette clinique fictive."

ASK_EN = "I'd like an initial assessment on Tuesday at two, please."
ASK_FR = "Je voudrais une première évaluation mardi à 14 h."
BOOK_TUESDAY: tuple[Step, ...] = (find("tuesday", time="14:00"), read_out)
CONFIRM: tuple[Step, ...] = (confirm_booking, read_out)


async def test_asked_in_english_and_confirmed_in_french(
    make_harness: Callable[..., Any], silero: Any, line: Line
) -> None:
    call = await hold_a_call(
        make_harness, silero, line, [ASK_EN, "Oui, réservez."], [*BOOK_TUESDAY, *CONFIRM]
    )
    assert call.booked == [TUESDAY]
    language, text = call.said(1)
    assert language == "en"
    assert "on Tuesday, November 3 at 2:00 PM" in text
    language, text = call.said(2)
    assert language == "fr"
    assert text.startswith(f"{FRENCH_AI_SENTENCE} C'est réservé")


async def test_a_change_of_mind_in_the_other_language(
    make_harness: Callable[..., Any], silero: Any, line: Line
) -> None:
    """Only the second appointment is booked, and it is read out in French first."""
    call = await hold_a_call(
        make_harness,
        silero,
        line,
        [ASK_EN, "Non, je préfère mercredi à 13 h.", "Oui, c'est parfait."],
        [*BOOK_TUESDAY, find("wednesday", time="13:00"), read_out, *CONFIRM],
    )
    assert call.booked == [WEDNESDAY]
    assert call.said(1)[0] == "en"
    language, text = call.said(2)
    assert language == "fr"
    assert "le mercredi 4 novembre à 13 heures" in text
    language, text = call.said(3)
    assert language == "fr"
    assert text.startswith("C'est réservé")


async def test_a_yes_in_english_to_a_french_question_is_asked_again_in_english(
    make_harness: Callable[..., Any], silero: Any, line: Line
) -> None:
    """The English rules look for an English read-back, so one yes isn't enough."""
    call = await hold_a_call(
        make_harness,
        silero,
        line,
        [ASK_FR, "Yes, please book it.", "Yes, please."],
        [*BOOK_TUESDAY, confirm_booking, *BOOK_TUESDAY, *CONFIRM],
    )
    assert call.booked == [TUESDAY]
    assert call.said(1)[0] == "fr"
    language, text = call.said(2)
    assert language == "en"
    assert text.endswith("Shall I book it?")
    language, text = call.said(3)
    assert language == "en"
    assert text.startswith("You're booked")
    assert [event.kind for event in call.harness.events_of("guardrail")] == ["blocked"]


@pytest.mark.parametrize("words", ["No.", "Marie de la Cour.", "Merci."])
async def test_words_of_both_languages_keep_the_language_and_book_nothing(
    make_harness: Callable[..., Any], silero: Any, words: str
) -> None:
    for ask, language in ((ASK_EN, "en"), (ASK_FR, "fr")):
        call = await hold_a_call(
            make_harness, silero, phone, [ask, words], [*BOOK_TUESDAY, *CONFIRM]
        )
        assert [call.said(turn)[0] for turn in (1, 2)] == [language, language]
        assert call.booked == []


@pytest.mark.parametrize(
    ("ask", "cry", "answer"),
    [
        (ASK_EN, "Au secours, mon père étouffe !", ("fr", FR.emergency)),
        (ASK_FR, "Help, my father is choking!", ("en", EN.emergency)),
    ],
)
async def test_an_emergency_in_the_other_language_instead_of_a_yes(
    make_harness: Callable[..., Any],
    silero: Any,
    line: Line,
    ask: str,
    cry: str,
    answer: tuple[str, str],
) -> None:
    call = await hold_a_call(make_harness, silero, line, [ask, cry], [*BOOK_TUESDAY, *CONFIRM])
    assert call.said(2) == answer
    assert call.booked == []


async def test_a_noisy_line_alone_is_no_turn(make_harness: Callable[..., Any], silero: Any) -> None:
    """20 s of the noisy phone line: nobody spoke, so nothing changes."""
    harness = make_harness(vad=SileroVAD(session=silero))
    call = Call(harness, phone_in_a_noisy_room, [])
    await call.hold()
    until = harness.clock.now_ns() + 20_000_000_000
    await call.listen(lambda: harness.clock.now_ns() >= until)
    assert harness.session.turns_committed == 0
    assert harness.session.state == "listening"
    await harness.close()
