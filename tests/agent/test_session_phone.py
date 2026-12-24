"""A phone caller gets the same call as a caller on the web page.

A phone sends sound and nothing else: no ``client.hello``, no consent, and only
what a phone line carries. The caller here is recorded speech, sent through
such a line and heard by the real voice detection.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray

from agent.test_conversation_booking import (
    TODAY,
    SteppedModel,
    clinic,
    confirm_booking,
    find,
    read_back,
    say,
)
from duplex.agent.config import SessionConfig
from duplex.agent.prompts import DISCLOSURE_TEXT
from duplex.audio.resample import resample
from duplex.audio.vad import SileroVAD, load_silero_session
from duplex.core.types import AudioFrame, Done, TextDelta
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy

FIXTURES = Path(__file__).parents[2] / "fixtures" / "audio"
FRAME = 320
LOWEST_HZ, HIGHEST_HZ = 300, 3400
#: Hiss of the line, always there: about -60 dBFS.
HISS = 33.0
MU = 255.0

Pcm = NDArray[np.int16]


def phone_line(pcm: Pcm) -> Pcm:
    """16 kHz sound after a phone call: 300 to 3400 Hz, 8 kHz, 8 bits (G.711 mu-law)."""
    hiss = np.random.default_rng(7).normal(0, HISS, len(pcm))
    spectrum = np.fft.rfft(pcm + hiss)
    hz = np.fft.rfftfreq(len(pcm), 1 / 16000)
    spectrum[(hz < LOWEST_HZ) | (hz > HIGHEST_HZ)] = 0
    band = np.clip(np.fft.irfft(spectrum, len(pcm)), -32768, 32767).astype(np.int16)
    narrow = resample(band, 16000, 8000) / 32768
    code = np.round(np.sign(narrow) * np.log1p(MU * np.abs(narrow)) / np.log1p(MU) * 127)
    decoded = np.sign(code) * np.expm1(np.abs(code) / 127 * np.log1p(MU)) / MU
    return resample(np.round(decoded * 32767).astype(np.int16), 8000, 16000)


def clip(name: str) -> Pcm:
    pcm: Pcm = sf.read(FIXTURES / f"{name}.wav", dtype="int16")[0]
    return pcm


class Phone:
    """The caller's end: sends the line's hiss whenever nobody speaks."""

    def __init__(self, harness: Any) -> None:
        self.harness = harness
        self._hiss = self._silence()

    def _silence(self) -> Iterator[Pcm]:
        line = phone_line(np.zeros(16000 * 4, np.int16))
        while True:
            for at in range(0, len(line) - FRAME + 1, FRAME):
                yield line[at : at + FRAME]

    async def send(self, pcm: Pcm) -> None:
        now = self.harness.clock.now_ns()
        self.harness.transport.inject_audio(AudioFrame(pcm, 16000, now))
        await self.harness.pump()

    async def say(self, name: str) -> None:
        line = phone_line(clip(name))
        for at in range(0, len(line) - FRAME + 1, FRAME):
            await self.send(line[at : at + FRAME])

    async def listen(self, until: Callable[[], bool], *, seconds: int = 60) -> None:
        for _ in range(seconds * 50):
            if until():
                return
            await self.send(next(self._hiss))
        raise AssertionError("it never happened")

    async def answer(self, turn: int) -> None:
        """Hear the answer to caller turn ``turn`` to its end."""
        session = self.harness.session
        await self.listen(lambda: session.turns_committed == turn and session.state == "listening")

    async def call(self) -> None:
        """Call, and hear the greeting to its end."""
        await self.harness.start(join=False)
        await self.listen(lambda: self.harness.events_of("agent.text") != [])
        await self.listen(lambda: self.harness.session.state == "listening")


@pytest.fixture(scope="module")
def silero() -> Any:
    try:
        return load_silero_session()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


def said(harness: Any, turn: int) -> list[str]:
    return [e.text for e in harness.events_of("agent.text") if e.turn_id == turn]


def test_the_line_carries_only_what_a_phone_carries() -> None:
    """The control: without it, the tests below could run on full-quality sound."""
    before = clip("book_tuesday")
    after = phone_line(before)
    hz = np.fft.rfftfreq(len(before), 1 / 16000)

    def share(pcm: Pcm, above: int) -> float:
        power = np.abs(np.fft.rfft(pcm.astype(float))) ** 2
        return float(power[hz > above].sum() / power.sum())

    assert len(after) == len(before)
    assert share(before, 4000) > 1e-3
    assert share(after, 4000) < share(before, 4000) / 100


async def test_the_caller_first_hears_who_answers(
    make_harness: Callable[..., Any], silero: Any
) -> None:
    """The first sound opens the call. Nobody agreed to a recording, so there is none."""
    harness = make_harness(
        vad=SileroVAD(session=silero),
        transcripts=["What are your hours on Saturday?"],
        scripts=[[TextDelta("We're closed on Saturdays."), Done({}, "stop")]],
    )
    phone = Phone(harness)
    await phone.call()
    ready = harness.events_of("session.ready")
    assert [event.recording for event in ready] == [False]
    assert harness.event_types()[0] == "session.ready"
    assert said(harness, 0) == [DISCLOSURE_TEXT]
    assert harness.session.turns_committed == 0  # the line's hiss is not speech
    await phone.say("hours")
    await phone.answer(1)
    assert said(harness, 1) == ["We're closed on Saturdays."]
    assert harness.recording_changes == []
    await harness.close()


async def test_an_appointment_is_booked_by_phone(
    make_harness: Callable[..., Any], silero: Any
) -> None:
    caller = {
        "book_tuesday": "I need an initial assessment, next Wednesday at one o'clock please.",
        "complete": "Yes, that's the one. Please book it.",
    }
    model = [
        find("wednesday", time="13:00"),
        read_back("Shall I book it?"),
        confirm_booking,
        say("You're all set for Wednesday at one."),
    ]
    async with clinic() as http:
        before = (await http.get("/admin/state")).json()["bookings"]
        harness = make_harness(
            vad=SileroVAD(session=silero),
            transcripts=list(caller.values()),
            provider_wrapper=lambda _inner, _clock: SteppedModel(model),
            tools=ClinicClient("http://clinic", client=http),
            policy=ToolPolicy(),
            config=SessionConfig(today_iso=TODAY.isoformat(), session_id="phone"),
        )
        phone = Phone(harness)
        await phone.call()
        for turn, name in enumerate(caller, 1):
            await phone.say(name)
            await phone.answer(turn)
        after = (await http.get("/admin/state")).json()["bookings"]
        await harness.close()
    new = [booking for booking in after if booking not in before]
    assert [booking["slot"]["start"][:16] for booking in new] == ["2026-11-04T13:00"]
    assert harness.session.turns_committed == 2
    assert said(harness, 2)[-1] == "You're all set for Wednesday at one."
    assert harness.events_of("guardrail") == []


#: Long enough for the caller to speak in the middle of it.
LONG = " ".join(f"We have a free place on Tuesday the {day}th at ten." for day in range(4, 20))


async def talk_over_the_agent(
    make_harness: Callable[..., Any], silero: Any, name: str, text: str
) -> Any:
    harness = make_harness(
        vad=SileroVAD(session=silero),
        transcripts=["When can I come?", text],
        scripts=[
            [TextDelta(LONG), Done({}, "stop")],
            [TextDelta("Friday it is."), Done({}, "stop")],
        ],
    )
    phone = Phone(harness)
    await phone.call()
    await phone.say("hours")
    await phone.listen(lambda: harness.session.state == "speaking")
    await phone.say(name)
    await phone.listen(lambda: harness.session.state == "listening")
    return harness


async def test_the_caller_can_interrupt(make_harness: Callable[..., Any], silero: Any) -> None:
    harness = await talk_over_the_agent(make_harness, silero, "complete", "Friday at ten please.")
    assert harness.session.bargeins_confirmed == 1
    assert max(harness.session.pause_latencies_ms) <= 200  # from the first sound
    await Phone(harness).answer(2)
    assert said(harness, 2) == ["Friday it is."]
    heard = harness.session.history.messages_for_llm()[4].content
    assert LONG not in heard
    await harness.close()


async def test_a_hum_does_not_stop_the_agent(make_harness: Callable[..., Any], silero: Any) -> None:
    harness = await talk_over_the_agent(make_harness, silero, "mmhm", "mm-hm")
    assert harness.session.false_pauses == 1  # it was heard, and taken for what it is
    assert harness.session.bargeins_confirmed == 0
    assert harness.session.turns_committed == 1
    assert all(e.played for e in harness.events_of("agent.text") if e.turn_id == 1)
    await harness.close()
