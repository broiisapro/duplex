"""Scenario driver: timing directives, exact ground truth, call recording.

All tests run on a :class:`~duplex.core.clock.FakeClock` with a scripted fake
agent: the agent reacts to the caller's speech, its replies place frames at the
clock time they are "played", and data-channel events are parsed models.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from duplex.audio.frames import frame_dbfs
from duplex.core.clock import FakeClock
from duplex.core.events import (
    AgentState,
    AgentStateEvent,
    AgentTextEvent,
    ClientEvent,
    ClientHelloEvent,
    ServerEvent,
    SessionEndEvent,
    SessionReadyEvent,
    TranscriptFinalEvent,
)
from duplex.core.types import AudioFrame
from duplex.schemas.scenario import Scenario
from duplex_eval.driver import (
    ANSWER_PATIENCE_MS,
    ScenarioDriver,
    _RunState,
)
from duplex_eval.synth import CallerClip, CallerSynthError, FakeCallerSynth

SESSION_ID = "driver-test"
FRAME_NS = 20_000_000
THRESHOLD = -45.0


@dataclass(frozen=True, slots=True)
class SentFrame:
    """A caller frame as the fake channel received it."""

    at_ns: int
    scheduled_ns: int
    rms_dbfs: float
    pcm: np.ndarray


class ScriptedChannel:
    """A fake agent that answers each caller utterance after a fixed delay.

    It sends a disclosure at start, then one tone reply per caller speech run.
    Replies are paced on the injected clock exactly like the loopback transport
    (20 ms frames, ``t_mono_ns`` = play time). Events are real pydantic models.
    """

    def __init__(
        self,
        clock: FakeClock,
        *,
        reply_delay_ms: int = 250,
        reply_ms: int = 500,
        disclose_ms: int = 300,
        end_after_replies: int | None = None,
        end_reason: str = "farewell",
        speak: bool = True,
        max_replies: int | None = None,
        lookup_ms: int | None = None,
        quiet_state: AgentState = "speaking",
        sentences: int = 1,
        finals_per_line: int = 0,
    ) -> None:
        self.clock = clock
        self.reply_delay_ms = reply_delay_ms
        self.reply_ms = reply_ms
        self.disclose_ms = disclose_ms
        self.end_after_replies = end_after_replies
        self.end_reason = end_reason
        self.speak = speak
        self.max_replies = max_replies
        self.lookup_ms = lookup_ms
        self.quiet_state = quiet_state
        self.sentences = sentences
        self.finals_per_line = finals_per_line
        self._finals = 0
        self.sent: list[SentFrame] = []
        self.said: list[ClientEvent] = []
        self.reply_starts_ns: list[int] = []
        self._audio: asyncio.Queue[AudioFrame | None] = asyncio.Queue()
        self._events: asyncio.Queue[ServerEvent | None] = asyncio.Queue()
        self._seq = 0
        self._turn_id = 0
        self._replies = 0
        self._in_speech = False
        self._closed = False
        self._tasks: set[asyncio.Task[None]] = set()

    # -- CallerChannel -------------------------------------------------------

    async def send_audio(self, frame: AudioFrame) -> None:
        if self._closed:
            return
        level = frame_dbfs(frame)
        self.sent.append(
            SentFrame(
                at_ns=self.clock.now_ns(),
                scheduled_ns=frame.t_mono_ns,
                rms_dbfs=level,
                pcm=np.asarray(frame.pcm).copy(),
            )
        )
        if level > THRESHOLD:
            self._in_speech = True
        elif self._in_speech:
            self._in_speech = False
            self._spawn(self._reply(self.reply_delay_ms))

    async def send_event(self, event: ClientEvent) -> None:
        self.said.append(event)

    def received_audio(self) -> AsyncIterator[AudioFrame]:
        return self._audio_iter()

    async def _audio_iter(self) -> AsyncIterator[AudioFrame]:
        while True:
            frame = await self._audio.get()
            if frame is None:
                return
            yield frame

    def events(self) -> AsyncIterator[ServerEvent]:
        return self._event_iter()

    async def _event_iter(self) -> AsyncIterator[ServerEvent]:
        while True:
            event = await self._events.get()
            if event is None:
                return
            yield event

    # -- script --------------------------------------------------------------

    async def start(self) -> None:
        self._emit(
            SessionReadyEvent(
                session_id=SESSION_ID,
                seq=self._next(),
                disclosure_text="Hello, this is the clinic.",
                recording=False,
            )
        )
        if self.speak:
            self._spawn(self._speak(delay_ms=0, duration_ms=self.disclose_ms, text="Hello"))

    def end(self, reason: str | None = None) -> None:
        self._emit(
            SessionEndEvent(
                session_id=SESSION_ID,
                seq=self._next(),
                reason=reason or self.end_reason,
            )
        )

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._audio.put_nowait(None)
        self._events.put_nowait(None)

    async def _reply(self, delay_ms: int) -> None:
        await self.clock.sleep(delay_ms / 1000.0)
        if self._closed:
            return
        if not self.speak or self._replies == self.max_replies:
            return
        self._replies += 1
        for _ in range(self.finals_per_line):
            self._finals += 1
            self._emit(
                TranscriptFinalEvent(
                    session_id=SESSION_ID, seq=self._next(), turn_id=self._finals, text="part"
                )
            )
        for _ in range(self.sentences - 1):
            await self._speak(delay_ms=0, duration_ms=200, text="One sentence.")
        if self.lookup_ms is not None:
            self._state("speaking")
            await self._speak(delay_ms=0, duration_ms=200, text="One moment, let me check.")
            self._state(self.quiet_state)
            await self.clock.sleep(self.lookup_ms / 1000.0)
            self._state("speaking")
        await self._speak(
            delay_ms=0,
            duration_ms=self.reply_ms,
            text=f"Reply number {self._replies}.",
        )
        if self.lookup_ms is not None:
            self._state("listening")
        if self.end_after_replies is not None and self._replies >= self.end_after_replies:
            self.end()

    async def _speak(self, *, delay_ms: int, duration_ms: int, text: str) -> None:
        if delay_ms:
            await self.clock.sleep(delay_ms / 1000.0)
        turn_id = self._turn_id
        self._turn_id += 1
        self.reply_starts_ns.append(self.clock.now_ns())
        self._emit(
            AgentTextEvent(
                session_id=SESSION_ID,
                seq=self._next(),
                turn_id=turn_id,
                chunk_index=0,
                text=text,
                played=True,
            )
        )
        n_frames = max(1, round(duration_ms / 20))
        for index in range(n_frames):
            pcm = np.round(
                8000 * np.sin(2.0 * np.pi * 440.0 * (index * 480 + np.arange(480)) / 24000.0)
            ).astype(np.int16)
            self._audio.put_nowait(
                AudioFrame(
                    pcm=pcm, sample_rate=24000, t_mono_ns=self.clock.now_ns(), turn_id=turn_id
                )
            )
            await self.clock.sleep(0.02)
        silence = np.zeros(480, dtype=np.int16)
        for _ in range(10):  # 200 ms of silence so the driver closes the run
            self._audio.put_nowait(
                AudioFrame(
                    pcm=silence, sample_rate=24000, t_mono_ns=self.clock.now_ns(), turn_id=turn_id
                )
            )
            await self.clock.sleep(0.02)

    def _state(self, state: AgentState) -> None:
        self._emit(AgentStateEvent(session_id=SESSION_ID, seq=self._next(), state=state))

    def _emit(self, event: ServerEvent) -> None:
        self._events.put_nowait(event)

    def _next(self) -> int:
        self._seq += 1
        return self._seq

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


async def pump(
    clock: FakeClock,
    task: asyncio.Task[Any],
    *,
    step_ms: float = 20.0,
    max_steps: int = 20_000,
) -> Any:
    """Advance the fake clock until ``task`` completes (deterministic pump)."""
    for _ in range(max_steps):
        if task.done():
            break
        clock.advance(step_ms)
        for _ in range(8):
            await asyncio.sleep(0)
        await clock.settle()
    if not task.done():
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        raise AssertionError("the driver did not finish within the pump budget")
    return await task


def scenario(*turns: dict[str, Any], max_turns: int = 8, family: str = "booking") -> Scenario:
    return Scenario.model_validate(
        {
            "id": "driver_test",
            "family": family,
            "caller_voice": "am_adam",
            "max_turns": max_turns,
            "turns": list(turns),
        }
    )


async def run_call(
    scenario_obj: Scenario,
    channel: ScriptedChannel,
    clock: FakeClock,
    *,
    timeout_s: float = 60.0,
    synth: FakeCallerSynth | None = None,
) -> Any:
    await channel.start()
    driver = ScenarioDriver(scenario_obj, synth or FakeCallerSynth(), clock, timeout_s=timeout_s)
    task = asyncio.create_task(driver.run(channel))
    outcome = await pump(clock, task)
    await channel.close()
    return outcome


async def test_driver_sends_turns_after_agent_silence_and_records_truth() -> None:
    clock = FakeClock()
    channel = ScriptedChannel(
        clock, reply_delay_ms=250, reply_ms=500, disclose_ms=300, end_after_replies=2
    )
    scen = scenario(
        {"say": "I'd like to book an appointment.", "after_agent_silence_ms": 100},
        {"say": "Tuesday afternoon please.", "after_agent_silence_ms": 200},
    )
    outcome = await run_call(scen, channel, clock)

    assert outcome.ended_reason == "farewell"
    assert [u.kind for u in outcome.utterances] == ["turn", "turn"]
    assert [u.text for u in outcome.utterances] == [
        "I'd like to book an appointment.",
        "Tuesday afternoon please.",
    ]

    synth = FakeCallerSynth()
    for utterance in outcome.utterances:
        clip = await synth.synthesize(utterance.text, "am_adam")
        expected_ns = (
            (clip.speech_end_sample - 1 - clip.speech_start_sample) * 1_000_000_000
        ) // 16000
        assert utterance.last_sample_ns - utterance.first_sample_ns == expected_ns

    # Turn 1 starts 100 ms after the disclosure's last voiced frame ended.
    disclosure = outcome.agent_utterances[0]
    assert outcome.utterances[0].first_sample_ns >= disclosure.end_ns + 100_000_000

    # Frames are paced on one exact 20 ms grid from the start; no drift.
    scheduled = [frame.scheduled_ns for frame in channel.sent]
    assert len(scheduled) > 100
    for index, t_ns in enumerate(scheduled):
        assert t_ns == scheduled[0] + index * FRAME_NS

    # Every received agent frame is recorded with its receipt timestamp.
    assert outcome.frames
    assert all(frame.sample_rate == 24000 for frame in outcome.frames)
    assert all(frame.t_ns > 0 for frame in outcome.frames)
    assert outcome.agent_utterances[0].text == "Hello"
    assert len(outcome.agent_utterances) >= 2


async def test_interruption_starts_from_the_current_agent_audio_start() -> None:
    clock = FakeClock()
    channel = ScriptedChannel(
        clock, reply_delay_ms=300, reply_ms=1200, disclose_ms=200, end_after_replies=2
    )
    scen = scenario(
        {"say": "Tell me about your services.", "after_agent_silence_ms": 100},
        {
            "say": "Wait, stop for a second.",
            "interrupt_after_agent_audio_ms": 300,
        },
    )
    outcome = await run_call(scen, channel, clock)

    kinds = [u.kind for u in outcome.utterances]
    assert kinds == ["turn", "interruption"]
    reply_start = channel.reply_starts_ns[1]  # the reply interrupted by turn 2
    interruption = outcome.utterances[1]
    expected = reply_start + 300_000_000 + 50_000_000  # 50 ms speech pad
    assert 0 <= interruption.first_sample_ns - expected <= 3 * FRAME_NS
    assert interruption.last_sample_ns > interruption.first_sample_ns


async def test_backchannel_is_tagged_and_does_not_wait_for_silence() -> None:
    clock = FakeClock()
    channel = ScriptedChannel(clock, reply_delay_ms=200, reply_ms=1500, disclose_ms=200)
    scen = scenario(
        {"say": "I need an appointment.", "after_agent_silence_ms": 100},
        {"say": "mm-hm", "backchannel_at_agent_audio_ms": 400},
    )
    outcome = await run_call(scen, channel, clock, timeout_s=30.0)

    assert [u.kind for u in outcome.utterances] == ["turn", "backchannel"]
    backchannel = outcome.utterances[1]
    reply_start = channel.reply_starts_ns[1]  # reply to the first turn
    assert (
        abs(backchannel.first_sample_ns - (reply_start + 400_000_000 + 50_000_000)) <= 3 * FRAME_NS
    )
    assert outcome.ended_reason == "turns_exhausted"


async def test_an_answer_in_four_sentences_is_one_turn() -> None:
    """The turn limit counts the caller's turns, not the pauses in the answer."""
    clock = FakeClock()
    channel = ScriptedChannel(
        clock, reply_delay_ms=200, reply_ms=300, disclose_ms=200, sentences=4, finals_per_line=1
    )
    scen = scenario(
        {"say": "Cancel my booking.", "after_agent_silence_ms": 300},
        {"say": "Yes, cancel it please.", "after_agent_silence_ms": 300},
        max_turns=2,
    )
    outcome = await run_call(scen, channel, clock)
    assert outcome.ended_reason == "turns_exhausted"
    assert len(channel.reply_starts_ns) == 1 + 2 * 4  # both answers were heard out


async def test_more_caller_turns_than_the_limit_end_the_call() -> None:
    """Even when the agent answers each line in one breath."""
    clock = FakeClock()
    channel = ScriptedChannel(
        clock, reply_delay_ms=200, reply_ms=300, disclose_ms=200, finals_per_line=2
    )
    scen = scenario(
        {"say": "Cancel my booking.", "after_agent_silence_ms": 300},
        {"say": "Yes, cancel it please.", "after_agent_silence_ms": 300},
        max_turns=3,
    )
    outcome = await run_call(scen, channel, clock)
    assert outcome.ended_reason == "max_turns"


async def test_noise_turn_has_no_speech_bounds() -> None:
    clock = FakeClock()
    channel = ScriptedChannel(clock, reply_delay_ms=200, reply_ms=200, disclose_ms=200, speak=True)
    scen = scenario(
        {"say": "", "noise": "pink@-30dB", "after_agent_silence_ms": 100},
    )
    outcome = await run_call(scen, channel, clock, timeout_s=20.0)
    utterance = outcome.utterances[0]
    assert utterance.kind == "noise"
    assert utterance.first_sample_ns == utterance.last_sample_ns
    # The driver transmitted a second of noise, then waited for a reply.
    assert len(channel.sent) >= 50


async def test_caller_waits_for_a_slow_answer_before_every_turn() -> None:
    """The caller must not talk over an agent that is only slow to start."""
    clock = FakeClock()
    channel = ScriptedChannel(clock, reply_delay_ms=4000, reply_ms=600, disclose_ms=200)
    scen = scenario(
        {"say": "I'd like to book an appointment.", "after_agent_silence_ms": 100},
        {"say": "Tuesday afternoon please.", "after_agent_silence_ms": 100},
        {"say": "Yes, that works.", "after_agent_silence_ms": 100},
    )
    outcome = await run_call(scen, channel, clock)

    assert len(outcome.utterances) == 3
    answers = channel.reply_starts_ns[1:]  # the first one is the disclosure
    assert len(answers) == 3
    for turn, answer in zip(outcome.utterances[1:], answers, strict=False):
        assert turn.first_sample_ns >= answer + 600_000_000
    # The answer to the last turn is part of the call, however slow it was.
    assert outcome.frames[-1].t_ns > answers[-1]
    assert outcome.ended_reason == "turns_exhausted"
    assert not outcome.errors


async def test_a_turn_without_an_answer_is_recorded_and_the_caller_goes_on() -> None:
    clock = FakeClock()
    channel = ScriptedChannel(clock, reply_delay_ms=60_000, disclose_ms=200)
    scen = scenario(
        {"say": "Hello, are you there?", "after_agent_silence_ms": 100},
        {"say": "Can you hear me?", "after_agent_silence_ms": 100},
    )
    outcome = await run_call(scen, channel, clock)

    first, second = outcome.utterances
    patience_ns = int(ANSWER_PATIENCE_MS * 1_000_000)
    assert 0 <= second.first_sample_ns - first.last_sample_ns - patience_ns <= 400_000_000
    assert outcome.ended_reason == "turns_exhausted"
    assert outcome.errors == [
        "the agent didn't answer caller turn 1 within 10 s",
        "the agent didn't answer caller turn 2 within 10 s",
    ]


async def test_speech_from_before_the_turn_is_not_an_answer() -> None:
    """An agent that talks on past an interruption hasn't answered it."""
    clock = FakeClock()
    channel = ScriptedChannel(clock, reply_delay_ms=1500, reply_ms=1500, disclose_ms=200)
    scen = scenario(
        {"say": "Tell me about your services.", "after_agent_silence_ms": 100},
        {"say": "Wait, stop.", "interrupt_after_agent_audio_ms": 900},
        {"say": "Where are you?", "after_agent_silence_ms": 100},
    )
    outcome = await run_call(scen, channel, clock)

    _disclosure, old_reply, answer, *_ = channel.reply_starts_ns
    _first, interruption, third = outcome.utterances
    assert old_reply < interruption.last_sample_ns < old_reply + 1_500_000_000
    assert third.first_sample_ns >= answer + 1_500_000_000
    assert not outcome.errors


async def test_caller_waits_while_the_agent_looks_something_up() -> None:
    """ "One moment, let me check." is not the end of the agent's answer."""
    clock = FakeClock()
    channel = ScriptedChannel(
        clock, reply_delay_ms=300, reply_ms=400, disclose_ms=200, lookup_ms=3000
    )
    scen = scenario(
        {"say": "Is Tuesday free?", "after_agent_silence_ms": 100},
        {"say": "Two o'clock, please.", "after_agent_silence_ms": 100},
    )
    outcome = await run_call(scen, channel, clock)

    _disclosure, filler, answer, *_ = channel.reply_starts_ns
    assert answer - filler >= 3_000_000_000
    assert outcome.utterances[1].first_sample_ns >= answer + 400_000_000
    assert len(channel.reply_starts_ns) == 5  # the last answer was heard out too
    assert outcome.frames[-1].t_ns > channel.reply_starts_ns[-1]
    assert not outcome.errors


async def test_caller_waits_while_the_agent_is_paused() -> None:
    """A caller's "mm-hm" pauses the agent, which then goes on with its answer."""
    clock = FakeClock()
    channel = ScriptedChannel(
        clock,
        reply_delay_ms=300,
        reply_ms=400,
        disclose_ms=200,
        lookup_ms=800,
        quiet_state="paused",
    )
    scen = scenario(
        {"say": "Read it back, please.", "after_agent_silence_ms": 100},
        {"say": "Yes, that's it.", "after_agent_silence_ms": 100},
    )
    outcome = await run_call(scen, channel, clock)

    _disclosure, _first_part, rest, *_ = channel.reply_starts_ns
    assert outcome.utterances[1].first_sample_ns >= rest + 400_000_000
    assert not outcome.errors


async def test_a_lookup_that_never_ends_is_recorded() -> None:
    clock = FakeClock()
    channel = ScriptedChannel(
        clock, reply_delay_ms=300, reply_ms=400, disclose_ms=200, lookup_ms=60_000
    )
    scen = scenario({"say": "Is Tuesday free?", "after_agent_silence_ms": 100})
    outcome = await run_call(scen, channel, clock)
    assert outcome.ended_reason == "turns_exhausted"
    assert outcome.errors == ["the agent didn't finish answering caller turn 1 within 10 s"]


async def test_an_interruption_does_not_wait_forever_for_a_silent_agent() -> None:
    clock = FakeClock()
    channel = ScriptedChannel(clock, reply_delay_ms=60_000, disclose_ms=200)
    scen = scenario(
        {"say": "Hello?", "after_agent_silence_ms": 100},
        {"say": "Wait.", "interrupt_after_agent_audio_ms": 300},
    )
    outcome = await run_call(scen, channel, clock)
    assert outcome.ended_reason == "turns_exhausted"
    assert outcome.errors == [
        "the agent didn't answer caller turn 1 within 10 s",
        "the agent didn't answer caller turn 2 within 10 s",
    ]


async def test_a_backchannel_needs_no_answer() -> None:
    clock = FakeClock()
    channel = ScriptedChannel(
        clock, reply_delay_ms=200, reply_ms=1500, disclose_ms=200, max_replies=1
    )
    scen = scenario(
        {"say": "I need an appointment.", "after_agent_silence_ms": 100},
        {"say": "mm-hm", "backchannel_at_agent_audio_ms": 400},
    )
    outcome = await run_call(scen, channel, clock)
    assert outcome.ended_reason == "turns_exhausted"
    assert not outcome.errors
    # Hung up after the usual pause, not after waiting for an answer.
    ended_ns = channel.sent[-1].scheduled_ns
    assert ended_ns - outcome.frames[-1].t_ns < 2_500_000_000


@pytest.mark.parametrize("family", ["echo_leak", "booking"])
async def test_only_a_caller_with_echo_says_the_device_leaves_it_in(family: str) -> None:
    clock = FakeClock()
    channel = ScriptedChannel(clock)
    await run_call(scenario({"say": "Hello."}, family=family), channel, clock)
    hellos = [event for event in channel.said if isinstance(event, ClientHelloEvent)]
    if family == "echo_leak":
        assert [(hello.aec, hello.headphones) for hello in hellos] == [(False, False)]
    else:
        assert channel.said == []


async def test_everything_the_agent_says_comes_back_as_echo_in_time() -> None:
    clock = FakeClock()
    channel = ScriptedChannel(clock, max_replies=3, reply_ms=400)
    scen = scenario({"say": "Hello.", "after_agent_silence_ms": 1_500}, family="echo_leak")
    await run_call(scen, channel, clock)

    def loud(start_ns: int, end_ns: int) -> set[bool]:
        return {f.rms_dbfs > THRESHOLD for f in channel.sent if start_ns <= f.scheduled_ns < end_ns}

    # The greeting and three replies, each after a pause without any audio.
    assert len(channel.reply_starts_ns) == 4
    for start_ns in channel.reply_starts_ns:
        # 60 ms later it is in the caller's microphone, and not before.
        assert loud(start_ns + 4 * FRAME_NS, start_ns + 15 * FRAME_NS) == {True}
        assert loud(start_ns - 5 * FRAME_NS, start_ns + 2 * FRAME_NS) <= {False}


async def test_uneven_arrival_leaves_no_holes_in_the_echo() -> None:
    state = _RunState(started_ns=0, t0_ns=0, agent16_capacity=16_000)
    pcm = np.ones(320, dtype=np.int16)
    # Two early, one late, then speech that starts again after half a second.
    for arrival_ms in (0, 5, 10, 85, 600):
        state.write_agent16(pcm, arrival_ms * 1_000_000)
    assert np.flatnonzero(state.agent16).tolist() == [*range(4 * 320), *range(9_600, 9_920)]


async def test_session_end_stops_the_call() -> None:
    clock = FakeClock()
    channel = ScriptedChannel(clock, reply_delay_ms=100, reply_ms=300, disclose_ms=200)
    scen = scenario({"say": "Hello.", "after_agent_silence_ms": 100})
    channel.end("caller_goodbye")
    outcome = await run_call(scen, channel, clock)
    assert outcome.ended_reason == "caller_goodbye"
    assert len(outcome.frames) <= 2


async def test_a_broken_call_says_what_broke() -> None:
    class NoVoice(FakeCallerSynth):
        async def synthesize(self, text: str, voice: str) -> CallerClip:
            try:
                raise FileNotFoundError("no model file")
            except FileNotFoundError as exc:
                raise CallerSynthError("caller synthesis failed") from exc

    clock = FakeClock()
    channel = ScriptedChannel(clock, reply_delay_ms=100, reply_ms=300, disclose_ms=200)
    outcome = await run_call(scenario({"say": "Hello."}), channel, clock, synth=NoVoice())
    assert outcome.ended_reason == "error"
    assert outcome.errors == [
        "CallerSynthError: caller synthesis failed (FileNotFoundError: no model file)"
    ]


async def test_timeout_is_recorded_not_raised() -> None:
    clock = FakeClock()
    channel = ScriptedChannel(clock, speak=False)
    driver = ScenarioDriver(scenario({"say": "Hello."}), FakeCallerSynth(), clock, timeout_s=0.2)
    outcome = await driver.run(channel)
    await channel.close()
    assert outcome.ended_reason == "timeout"
    assert outcome.errors
    assert "timed out" in outcome.errors[0]
