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
    AgentTextEvent,
    ServerEvent,
    SessionEndEvent,
    SessionReadyEvent,
)
from duplex.core.types import AudioFrame
from duplex.schemas.scenario import Scenario
from duplex_eval.driver import (
    ScenarioDriver,
)
from duplex_eval.synth import FakeCallerSynth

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
    ) -> None:
        self.clock = clock
        self.reply_delay_ms = reply_delay_ms
        self.reply_ms = reply_ms
        self.disclose_ms = disclose_ms
        self.end_after_replies = end_after_replies
        self.end_reason = end_reason
        self.speak = speak
        self.sent: list[SentFrame] = []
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
        if not self.speak:
            return
        self._replies += 1
        await self._speak(
            delay_ms=0,
            duration_ms=self.reply_ms,
            text=f"Reply number {self._replies}.",
        )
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
) -> Any:
    await channel.start()
    driver = ScenarioDriver(scenario_obj, FakeCallerSynth(), clock, timeout_s=timeout_s)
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


async def test_session_end_stops_the_call() -> None:
    clock = FakeClock()
    channel = ScriptedChannel(clock, reply_delay_ms=100, reply_ms=300, disclose_ms=200)
    scen = scenario({"say": "Hello.", "after_agent_silence_ms": 100})
    channel.end("caller_goodbye")
    outcome = await run_call(scen, channel, clock)
    assert outcome.ended_reason == "caller_goodbye"
    assert len(outcome.frames) <= 2


async def test_timeout_is_recorded_not_raised() -> None:
    clock = FakeClock()
    channel = ScriptedChannel(clock, speak=False)
    driver = ScenarioDriver(scenario({"say": "Hello."}), FakeCallerSynth(), clock, timeout_s=0.2)
    outcome = await driver.run(channel)
    await channel.close()
    assert outcome.ended_reason == "timeout"
    assert outcome.errors
    assert "timed out" in outcome.errors[0]
