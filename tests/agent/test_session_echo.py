"""The agent does not interrupt itself when its own voice comes back.

A made-up room plays the agent's audio back into the caller's microphone, late
and 20 dB quieter. The agent speaks recorded speech, because the fake engine's
tone does not set off voice detection.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray

import duplex.agent.session as session_module
from duplex.agent.bargein import whose_words
from duplex.agent.config import SessionConfig
from duplex.agent.prompts import NO_REPLY_TEXT
from duplex.audio.resample import resample
from duplex.audio.vad import SileroVAD, load_silero_session
from duplex.core.cancel import CancelToken
from duplex.core.events import ClientHelloEvent
from duplex.core.types import ASREvent, AudioFrame, Done, TextDelta, VADEvent
from duplex.testing.fakes import FakeVAD

FIXTURES = Path(__file__).parents[2] / "fixtures" / "audio"
MIC_FRAME = 320
AGENT_FRAME = 480
FRAME_NS = 20_000_000
#: How late the echo is; the microphone hears the agent this much after it plays.
ECHO_DELAY_NS = 6 * FRAME_NS
ECHO_GAIN = 0.1  # -20 dB

Pcm = NDArray[np.int16]


def clip(name: str) -> Pcm:
    pcm: Pcm = sf.read(FIXTURES / f"{name}.wav", dtype="int16")[0]
    return pcm


def config(*, server_aec: bool) -> SessionConfig:
    return SessionConfig(today_iso="2026-10-20", session_id="test-session", server_aec=server_aec)


def hello(*, aec: bool = False, headphones: bool | None = None, seq: int = 1) -> ClientHelloEvent:
    return ClientHelloEvent(
        session_id="test-session", seq=seq, ua="pytest", aec=aec, headphones=headphones
    )


class SpeechTTS:
    """Says the same recorded speech whatever the text is."""

    sample_rate = 24000

    def __init__(self) -> None:
        pcm = np.concatenate([clip(name) for name in ("complete", "book_tuesday", "incomplete")])
        self.pcm = pcm[: len(pcm) // MIC_FRAME * MIC_FRAME]
        self._out = resample(self.pcm, 16000, 24000)
        #: Agent frame -> the same 20 ms at the microphone's rate.
        self.at_microphone = {
            self._out[24 * at : 24 * at + AGENT_FRAME].tobytes(): self.pcm[
                16 * at : 16 * at + MIC_FRAME
            ]
            for at in range(0, len(self.pcm) // 16, 20)
        }

    def voices(self) -> list[str]:
        return ["af_heart"]

    async def synthesize(
        self, text: str, voice: str, cancel: CancelToken
    ) -> AsyncIterator[AudioFrame]:
        for at in range(0, len(self._out), AGENT_FRAME):
            if cancel.is_set:
                return
            yield AudioFrame(pcm=self._out[at : at + AGENT_FRAME], sample_rate=24000, t_mono_ns=0)


class ListeningVAD(FakeVAD):
    """Keeps every frame voice detection was given."""

    def __init__(self) -> None:
        super().__init__(energy_threshold=100)
        self.heard: list[AudioFrame] = []

    def process(self, frame: AudioFrame) -> list[VADEvent]:
        self.heard.append(frame)
        return list(super().process(frame))


class RecordingCanceller:
    """Stands in for ``EchoCanceller`` and writes down what it is asked to do."""

    made: list[RecordingCanceller]

    def __init__(self) -> None:
        self.waiting: list[AudioFrame] = []
        self.pushed: list[AudioFrame] = []
        self.cleared = 0
        self.most_waiting_ms = 0
        self.made.append(self)

    @property
    def waiting_ms(self) -> int:
        return len(self.waiting) * 20

    def push_far(self, frame: AudioFrame) -> None:
        self.waiting.append(frame)
        self.pushed.append(frame)

    def clear_far(self) -> None:
        self.waiting.clear()
        self.cleared += 1

    def process(self, near: AudioFrame) -> AudioFrame:
        self.most_waiting_ms = max(self.most_waiting_ms, self.waiting_ms)
        if self.waiting:
            self.waiting.pop(0)
        return AudioFrame(pcm=near.pcm // 2, sample_rate=16000, t_mono_ns=near.t_mono_ns)


@pytest.fixture
def cancellers(monkeypatch: pytest.MonkeyPatch) -> list[RecordingCanceller]:
    made: list[RecordingCanceller] = []
    monkeypatch.setattr(RecordingCanceller, "made", made, raising=False)
    monkeypatch.setattr(session_module, "EchoCanceller", RecordingCanceller)
    return made


@pytest.fixture(scope="module")
def silero() -> Any:
    try:
        return load_silero_session()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


async def call_in_an_echoing_room(
    make_harness: Callable[..., Any],
    silero: Any,
    *,
    server_aec: bool,
    caller: Pcm | None = None,
    caller_at_ms: int = 0,
    device: ClientHelloEvent | None = None,
    echo_delay_ns: int = ECHO_DELAY_NS,
    moves_at_ms: int | None = None,
    moves_to_ns: int = 0,
    more_ms: int = 500,
    **kwargs: Any,
) -> tuple[Any, int | None]:
    """Run the agent's first sentence with its echo in the caller's microphone.

    Returns the harness and when the agent first paused, in milliseconds.
    """
    paused_at_ms = None
    tts = SpeechTTS()
    harness = make_harness(
        vad=SileroVAD(session=silero), tts=tts, config=config(server_aec=server_aec), **kwargs
    )
    await harness.start(join=False)
    harness.transport.inject_client_event(device or hello())
    await harness.pump()
    noise = np.random.default_rng(8)
    for step in range(len(tts.pcm) // MIC_FRAME + more_ms // 20):
        now = harness.clock.now_ns()
        if step * 20 == moves_at_ms:
            echo_delay_ns = moves_to_ns
        mic = noise.standard_normal(MIC_FRAME) * 8
        for sent in harness.transport.accepted_frames():
            if sent.play_at_ns <= now - echo_delay_ns < sent.play_at_ns + FRAME_NS:
                mic += tts.at_microphone[sent.frame.pcm.tobytes()] * ECHO_GAIN
        at = (step * 20 - caller_at_ms) * 16
        if caller is not None and 0 <= at <= len(caller) - MIC_FRAME:
            mic += caller[at : at + MIC_FRAME]
        pcm = np.clip(mic, -32768, 32767).astype(np.int16)
        harness.transport.inject_audio(AudioFrame(pcm=pcm, sample_rate=16000, t_mono_ns=now))
        await harness.pump()
        if paused_at_ms is None and harness.playback.pauses:
            paused_at_ms = step * 20
    return harness, paused_at_ms


async def test_the_agent_hears_itself_without_the_canceller(
    make_harness: Callable[..., Any], silero: Any
) -> None:
    """The control: this room does make the agent stop."""
    harness, paused_at_ms = await call_in_an_echoing_room(make_harness, silero, server_aec=False)
    assert paused_at_ms is not None
    await harness.close()


async def test_the_agent_does_not_interrupt_itself_with_the_canceller(
    make_harness: Callable[..., Any], silero: Any
) -> None:
    harness, paused_at_ms = await call_in_an_echoing_room(make_harness, silero, server_aec=True)
    assert paused_at_ms is None
    assert harness.session.turns_committed == 0
    assert [event.played for event in harness.events_of("agent.text")] == [True]
    await harness.close()


async def test_the_caller_can_still_interrupt_over_the_echo(
    make_harness: Callable[..., Any], silero: Any
) -> None:
    caller = clip("hours")
    harness, paused_at_ms = await call_in_an_echoing_room(
        make_harness,
        silero,
        server_aec=True,
        caller=caller,
        caller_at_ms=5000,
        transcripts=["What are your opening hours?"],
    )
    assert paused_at_ms is not None
    assert 5000 < paused_at_ms <= 5000 + len(caller) // 16
    assert harness.session.bargeins_confirmed == 1
    await harness.close()


@pytest.mark.parametrize("echo_delay_ms", [60, 260], ids=["a noise", "an interruption"])
@pytest.mark.parametrize("device", [hello(), hello(aec=True)], ids=["echo", "says it has none"])
async def test_an_agent_that_hears_itself_gets_over_it(
    make_harness: Callable[..., Any], silero: Any, echo_delay_ms: int, device: ClientHelloEvent
) -> None:
    """Its pauses count as noise or as interruptions, depending on how late the echo is."""
    harness, paused_at_ms = await call_in_an_echoing_room(
        make_harness,
        silero,
        server_aec=False,
        device=device,
        echo_delay_ns=echo_delay_ms * 1_000_000,
        more_ms=8_000,
        scripts=[[TextDelta("Sure, that works."), Done({}, "stop")]] * 5,
    )
    assert paused_at_ms is not None
    assert harness.playback.pauses == 3
    assert harness.session.false_pauses == (3 if echo_delay_ms == 60 else 0)
    assert any(event.played for event in harness.events_of("agent.text"))
    await harness.close()


async def interrupt(harness: Any, times: int, frames: int = 8) -> None:
    for _ in range(times):
        await harness.run_until(lambda: harness.session.state == "speaking")
        await harness.speak_then_silence(frames, 15)


def talking_agent(make_harness: Callable[..., Any], transcripts: list[str]) -> Any:
    return make_harness(
        config=config(server_aec=False),
        transcripts=transcripts,
        tts_frame_delay_ms=5.0,
        scripts=[[TextDelta("Sure, that works."), Done({}, "stop")]] * 9,
    )


@pytest.mark.parametrize(
    ("said", "echo"),
    [
        (["", "", ""], True),
        (["", ""], False),
        (["What time do you open?"] * 3, False),
        (["", "", "What time do you open?", "", ""], False),
        (["Hi, you've reached the", "Sure, that work", "Sure, that works."], True),
        (["the", "that", "that"], False),
    ],
    ids=[
        "nothing",
        "nothing, twice",
        "the caller",
        "in between",
        "its own words",
        "a word of its own",
    ],
)
async def test_only_sounds_without_a_word_of_the_caller_count(
    make_harness: Callable[..., Any],
    cancellers: list[RecordingCanceller],
    said: list[str],
    echo: bool,
) -> None:
    harness = talking_agent(make_harness, said)
    await join(harness, hello(aec=True))
    await interrupt(harness, len(said), frames=30)
    assert harness.playback.pauses == len(said)
    assert len(cancellers) == echo
    await harness.close()


@pytest.mark.parametrize(
    ("said", "who"),
    [
        ("", "nobody"),
        ("we have an opening on Tuesday", "agent"),
        ("We have an opening on t", "agent"),
        ("ave an opening", "agent"),
        ("we have an opening on Tuesday at too", "agent"),
        ("we have an opening on choose day", "agent"),
        ("we have an opening no Wednesday", "caller"),
        ("Do you have anything on Friday?", "caller"),
        ("Tuesday", "unclear"),
        ("no, Tuesday", "caller"),
        ("Yes, Tuesday at two.", "caller"),
        ("Not Tuesday at two.", "caller"),
        ("Would that suit you", "agent"),
        ("Oui, Tuesday at two.", "caller"),
        ("no, wait", "caller"),
        ("mm-hm", "caller"),
    ],
)
def test_whose_words(said: str, who: str) -> None:
    own = "We have an opening on Tuesday at two with Priya. Would that suit you?"
    assert whose_words(said, own) == who


async def test_an_echo_that_moves_does_not_stop_the_agent_for_good(
    make_harness: Callable[..., Any], silero: Any
) -> None:
    """The canceller has learned one delay when the echo gets another."""
    harness, paused_at_ms = await call_in_an_echoing_room(
        make_harness,
        silero,
        server_aec=True,
        device=hello(),
        moves_at_ms=5_000,
        moves_to_ns=FRAME_NS,
        more_ms=10_000,
        scripts=[[TextDelta("Sure, that works."), Done({}, "stop")]] * 5,
    )
    assert paused_at_ms is not None
    assert harness.playback.pauses == 1
    assert any(event.played for event in harness.events_of("agent.text"))
    await harness.close()


async def still_hearing_itself(
    make_harness: Callable[..., Any], transcripts: list[str], scripts: list[Any] | None = None
) -> Any:
    """An agent whose echo gets through the canceller, just as it starts to speak again."""
    long = [
        [TextDelta("We open at eight and close at six on every weekday. " * 4), Done({}, "stop")]
    ]
    harness = make_harness(
        config=config(server_aec=True),
        transcripts=["", *transcripts],
        tts_frame_delay_ms=5.0,
        scripts=scripts or long * 9,
    )
    await join(harness, hello())
    await interrupt(harness, 1, frames=5)
    assert harness.playback.pauses == 1
    return harness


@pytest.mark.usefixtures("cancellers")
@pytest.mark.parametrize("said", ["", "mm-hm", "Hi, you've reached the Harbourview"])
async def test_then_only_words_of_the_caller_stop_it(
    make_harness: Callable[..., Any], said: str
) -> None:
    harness = await still_hearing_itself(make_harness, [said])
    await harness.run_until(lambda: harness.session.state == "speaking")
    await harness.speak_then_silence(45, 40)
    await harness.run_until(lambda: harness.session.state == "listening")
    assert harness.playback.pauses == 1
    assert harness.session.bargeins_confirmed == 0
    assert harness.session.turns_committed == 0
    assert harness.events_of("agent.text")[-1].played
    await harness.close()


@pytest.mark.usefixtures("cancellers")
@pytest.mark.parametrize("bursts", [[25], [50], [5, 5, 5], [5, 40, 5]], ids=str)
async def test_without_words_no_sound_ends_a_reply_while_echo_is_cancelled(
    make_harness: Callable[..., Any], bursts: list[int]
) -> None:
    """Neither a long one nor several that the end-of-turn detection joins."""
    harness = make_harness(
        config=config(server_aec=True), transcripts=[""] * 3, tts_frame_delay_ms=5.0
    )
    await join(harness, hello())
    await harness.run_until(lambda: harness.session.state == "speaking")
    for frames in bursts:
        await harness.speak_then_silence(frames, 5)
    await harness.speak_then_silence(0, 60)
    assert harness.playback.pauses == 1
    assert [event.played for event in harness.events_of("agent.text")] == [True]
    assert harness.session.turns_committed == 0
    assert harness.session.bargeins_confirmed == 0
    await harness.close()


@pytest.mark.usefixtures("cancellers")
async def test_a_sound_from_before_the_reply_does_not_end_it_either(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(
        config=config(server_aec=True),
        transcripts=["", "What time do you open?", ""],
        scripts=[[TextDelta("We open at eight on every weekday. " * 6), Done({}, "stop")]] * 3,
        token_delay_ms=200.0,
        tts_frame_delay_ms=5.0,
    )
    await join(harness, hello())
    await interrupt(harness, 1, frames=5)
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.session.state == "thinking")
    await harness.speak_then_silence(30, 60)
    await harness.run_until(lambda: harness.session.state == "listening")
    assert harness.session.turns_committed == 1
    assert all(event.played for event in harness.events_of("agent.text"))
    await harness.close()


@pytest.mark.usefixtures("cancellers")
async def test_words_that_come_after_the_agent_went_on_interrupt_it(
    make_harness: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recogniser needs longer than the agent waits, and the caller goes on speaking."""
    harness = make_harness(
        config=config(server_aec=True),
        transcripts=["What time do you open on Friday?"],
        scripts=[[TextDelta("At eight."), Done({}, "stop")]] * 3,
        tts_frame_delay_ms=5.0,
    )
    hears = harness.session._on_asr_event
    monkeypatch.setattr(harness.session, "_on_asr_event", no_partials)
    await join(harness, hello())
    await harness.run_until(lambda: harness.session.state == "speaking")
    for _ in range(35):
        harness.inject_speech()
        await harness.pump()
    assert harness.session.false_pauses == 1
    assert harness.session.state == "speaking"
    monkeypatch.setattr(harness.session, "_on_asr_event", hears)
    for _ in range(20):
        harness.inject_speech()
        await harness.pump()
    assert harness.session.bargeins_confirmed == 1
    await harness.close()


@pytest.mark.usefixtures("cancellers")
async def test_and_they_do_stop_it(make_harness: Callable[..., Any]) -> None:
    harness = await still_hearing_itself(make_harness, ["What time do you open on Friday?"])
    await harness.run_until(lambda: harness.session.state == "speaking")
    await harness.speak_then_silence(45, 0)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    assert harness.session.bargeins_confirmed == 1
    assert not harness.events_of("agent.text")[0].played
    await harness.run_until(lambda: harness.session.state == "listening")
    assert harness.events_of("agent.text")[-1].played
    await harness.close()


@pytest.mark.usefixtures("cancellers")
async def test_words_that_come_only_with_the_final_count_too(
    make_harness: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = await still_hearing_itself(make_harness, ["What time do you open on Friday?"])
    monkeypatch.setattr(harness.session, "_on_asr_event", no_partials)
    await harness.run_until(lambda: harness.session.state == "speaking")
    await harness.speak_then_silence(45, 0)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    assert harness.events_of("transcript.final")[-1].text == "What time do you open on Friday?"
    await harness.close()


async def no_partials(_event: Any) -> None:
    """A recogniser that is too slow to say anything before the caller has finished."""


@pytest.mark.usefixtures("cancellers")
@pytest.mark.parametrize(
    ("said", "frames"),
    [
        ("Yes, today.", 30),
        ("Yes, help you today.", 24),
        ("Don't help you today.", 24),
        ("How can I help you today?", 60),
    ],
    ids=["other words", "yes", "no", "only its words, but later than an echo"],
)
async def test_an_answer_over_the_last_words_is_not_lost(
    make_harness: Callable[..., Any], said: str, frames: int
) -> None:
    harness = await still_hearing_itself(make_harness, [said])
    await harness.run_until(
        lambda: (
            harness.session.state == "speaking" and (harness.playback.unheard_ms(0) or 9_999) <= 200
        )
    )
    await harness.speak_then_silence(frames, 0)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    assert harness.events_of("transcript.final")[-1].text == said
    await harness.close()


@pytest.mark.usefixtures("cancellers")
async def test_an_echo_that_outlasts_the_agent_is_no_answer(
    make_harness: Callable[..., Any],
) -> None:
    """Its first word or two could be anyone's, so only the whole of it is judged."""
    harness = await still_hearing_itself(make_harness, ["can I help you today"])
    await harness.run_until(
        lambda: (
            harness.session.state == "speaking" and (harness.playback.unheard_ms(0) or 9_999) <= 100
        )
    )
    for _ in range(22):
        harness.inject_speech()
        await harness.pump()
    assert harness.session.state == "listening"
    first_words = ASREvent("partial", "can I", harness.clock.now_ns(), 1)
    await harness.session._on_asr_event(first_words)
    await harness.speak_then_silence(2, 60)
    assert harness.session.state == "listening"
    assert harness.session.turns_committed == 0
    assert harness.session.bargeins_confirmed == 0
    await harness.close()


async def test_the_model_is_not_asked_about_nothing(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(transcripts=["", "What time do you open?"], scripts=[[Done({}, "stop")]])
    await harness.start()
    await harness.run_until(lambda: harness.events_of("agent.text") != [])
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    await harness.run_until(lambda: harness.session.state == "listening")
    assert harness.events_of("agent.text")[-1].text == NO_REPLY_TEXT
    assert harness.llm.requests == []
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.session.turns_committed == 2)
    assert len(harness.llm.requests) == 1
    await harness.close()


async def test_a_sentence_heard_to_its_end_starts_the_count_again(
    make_harness: Callable[..., Any], cancellers: list[RecordingCanceller]
) -> None:
    harness = talking_agent(make_harness, ["", "", "What time do you open?", ""])
    await join(harness, hello(aec=True))
    await interrupt(harness, 2, frames=5)
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await interrupt(harness, 1, frames=5)
    assert harness.session.false_pauses == 3
    assert cancellers == []
    await harness.close()


async def test_only_headphones_end_it(
    make_harness: Callable[..., Any], cancellers: list[RecordingCanceller]
) -> None:
    """The echo is proven, so a device that says it has none isn't believed."""
    loud = AudioFrame(pcm=np.full(MIC_FRAME, 8000, np.int16), sample_rate=16000, t_mono_ns=0)
    harness = talking_agent(make_harness, ["", "", ""])
    await join(harness, hello(aec=True))
    await interrupt(harness, 3)
    await join_again(harness, hello(aec=True, seq=2))
    assert len(cancellers) == 1
    assert harness.session._without_echo(loud).pcm.max() == 4000
    await join_again(harness, hello(headphones=True, seq=3))
    assert harness.session._without_echo(loud).pcm.max() == 8000
    await harness.close()


async def join(harness: Any, event: ClientHelloEvent | None) -> None:
    await harness.start(join=False)
    if event is not None:
        harness.transport.inject_client_event(event)
    await harness.pump()


@pytest.mark.parametrize(
    ("server_aec", "event"),
    [
        (False, hello()),
        (True, hello(aec=True)),
        (True, hello(headphones=True)),
        (True, None),
    ],
    ids=["switched-off", "device-cancels", "headphones", "device-unknown"],
)
async def test_the_callers_audio_is_left_alone(
    make_harness: Callable[..., Any],
    cancellers: list[RecordingCanceller],
    server_aec: bool,
    event: ClientHelloEvent | None,
) -> None:
    vad = ListeningVAD()
    harness = make_harness(vad=vad, config=config(server_aec=server_aec))
    await join(harness, event)
    harness.inject_speech()
    await harness.pump()
    assert cancellers == []
    assert vad.heard[-1].pcm.max() == 8000
    await harness.close()


async def test_every_listener_gets_the_cleaned_audio(
    make_harness: Callable[..., Any], cancellers: list[RecordingCanceller]
) -> None:
    vad = ListeningVAD()
    harness = make_harness(vad=vad, config=config(server_aec=True), transcripts=["hello"])
    to_recogniser: list[AudioFrame] = []
    opened = harness.asr.open

    def listening_open(session_id: str) -> Any:
        stream = opened(session_id)
        push = stream.push

        async def record(frame: AudioFrame) -> None:
            to_recogniser.append(frame)
            await push(frame)

        stream.push = record
        return stream

    harness.asr.open = listening_open
    await join(harness, hello())
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    assert len(cancellers) == 1
    assert vad.heard[-1].pcm.max() == 4000
    assert to_recogniser
    assert to_recogniser[-1].pcm.max() == 4000
    await harness.close()


async def test_a_second_hello_keeps_or_drops_the_canceller(
    make_harness: Callable[..., Any], cancellers: list[RecordingCanceller]
) -> None:
    """What it has learned survives a reconnect; plugging in headphones ends it."""
    vad = ListeningVAD()
    harness = make_harness(vad=vad, config=config(server_aec=True))
    await join(harness, hello())
    await join_again(harness, hello(seq=2))
    assert len(cancellers) == 1
    harness.inject_speech()
    await harness.pump()
    assert vad.heard[-1].pcm.max() == 4000

    await join_again(harness, hello(headphones=True, seq=3))
    harness.inject_speech()
    await harness.pump()
    assert vad.heard[-1].pcm.max() == 8000
    await harness.close()


async def join_again(harness: Any, event: ClientHelloEvent) -> None:
    harness.transport.inject_client_event(event)
    await harness.pump()


async def test_it_gets_every_frame_that_is_played_and_forgets_the_rest(
    make_harness: Callable[..., Any], cancellers: list[RecordingCanceller]
) -> None:
    harness = make_harness(config=config(server_aec=True), transcripts=["hello"])
    await join(harness, hello())
    for _ in range(10):
        harness.inject_silence()
        await harness.pump()
    (canceller,) = cancellers
    sent = [out.frame for out in harness.transport.accepted_frames()]
    assert sent
    assert [f.pcm.tobytes() for f in canceller.pushed] == [f.pcm.tobytes() for f in sent]

    await harness.speak_then_silence(2, 0)
    assert harness.playback.pauses == 1
    assert canceller.cleared >= 1
    assert canceller.waiting == [], "audio that was thrown away can't come back as an echo"
    await harness.close()


async def test_agent_audio_does_not_pile_up_while_the_caller_is_muted(
    make_harness: Callable[..., Any], cancellers: list[RecordingCanceller]
) -> None:
    """A muted microphone may send nothing, and the canceller counts time in its frames."""
    harness = make_harness(config=config(server_aec=True))
    await join(harness, hello())
    for _ in range(30):
        await harness.pump()
    (canceller,) = cancellers
    assert canceller.waiting_ms > 400
    harness.inject_silence()
    await harness.pump()
    assert canceller.most_waiting_ms <= 400
    await harness.close()


@pytest.mark.parametrize("method", ["__init__", "process"])
async def test_a_canceller_that_fails_does_not_cost_the_call(
    make_harness: Callable[..., Any],
    cancellers: list[RecordingCanceller],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    def broken(*_args: object) -> None:
        raise RuntimeError("the audio module failed")

    monkeypatch.setattr(RecordingCanceller, method, broken)
    vad = ListeningVAD()
    harness = make_harness(vad=vad, config=config(server_aec=True))
    await join(harness, hello())
    assert len(harness.events_of("session.ready")) == 1
    await harness.speak_then_silence(2, 0)
    assert [frame.pcm.max() for frame in vad.heard] == [8000, 8000]
    await harness.close()
