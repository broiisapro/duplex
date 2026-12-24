"""Whole calls through the framework: real voice and turn detection, stand-in models and room."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from livekit import rtc
from livekit.agents import Agent, AgentSession, llm
from livekit.agents.voice import io
from plugins import HEARD_RATE, SPOKEN_RATE, messages_from

from agent import FrameworkCall, turn_context
from duplex.agent.factory import load_engines
from duplex.agent.prompts import DISCLOSURE_TEXT, EMERGENCY_TEXT
from duplex.core.cancel import CancelToken
from duplex.core.config import load_settings
from duplex.core.events import EventBase
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolCallEvent, ToolSpec
from duplex.testing.fakes import FakeASR, FakeToolBackend, FakeTTS

AUDIO = Path(__file__).parents[2] / "fixtures" / "audio"
TODAY = "2026-03-02"
SUMMARY = "an initial assessment with Priya Nair on Tuesday, March 3 at 2 pm"


class Mic(io.AudioInput):
    """The caller's microphone in real time: what the test says, and silence in between."""

    def __init__(self) -> None:
        super().__init__(label="mic")
        self._pcm = np.zeros(0, np.int16)
        self._next = time.monotonic()

    def say(self, name: str) -> None:
        self._pcm, rate = sf.read(AUDIO / f"{name}.wav", dtype="int16")
        assert rate == HEARD_RATE

    async def __anext__(self) -> rtc.AudioFrame:
        size = HEARD_RATE // 50
        self._next = max(self._next + 0.02, time.monotonic() - 0.2)
        await asyncio.sleep(max(0.0, self._next - time.monotonic()))
        now, self._pcm = self._pcm[:size], self._pcm[size:]
        return rtc.AudioFrame(np.pad(now, (0, size - len(now))).tobytes(), HEARD_RATE, 1, size)


class Speaker(io.AudioOutput):
    """Plays in real time and reports how far it came."""

    def __init__(self) -> None:
        super().__init__(
            label="speaker",
            capabilities=io.AudioOutputCapabilities(pause=False),
            sample_rate=SPOKEN_RATE,
        )
        self.pcm: list[np.ndarray] = []
        self.interrupted = 0
        self._started: float | None = None
        self._length = 0.0
        self._end: asyncio.Task[None] | None = None

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        if self._started is None:
            self._started = time.monotonic()
            self.on_playback_started(created_at=time.time())
        self._length += frame.duration
        self.pcm.append(np.frombuffer(frame.data, np.int16).copy())

    def flush(self) -> None:
        super().flush()
        if self._started is not None and self._end is None:
            self._end = asyncio.create_task(self._play_out())

    def clear_buffer(self) -> None:
        if self._started is not None:
            if self._end is not None:
                self._end.cancel()
            self.interrupted += 1
            self._finish(min(self._length, time.monotonic() - self._started), interrupted=True)

    async def _play_out(self) -> None:
        assert self._started is not None
        await asyncio.sleep(max(0.0, self._started + self._length - time.monotonic()))
        self._finish(self._length, interrupted=False)

    def _finish(self, position: float, *, interrupted: bool) -> None:
        self._started, self._length, self._end = None, 0.0, None
        self.on_playback_finished(playback_position=position, interrupted=interrupted)


class Room:
    """A room without a server."""

    def __init__(self, *, empty: bool = False) -> None:
        self.joined, self.talking = asyncio.Event(), asyncio.Event()
        if not empty:
            self.joined.set()
            self.talking.set()
        self.mic, self.speaker = Mic(), Speaker()
        self.events: list[Any] = []
        self.closed = False

    async def begin(self, session: AgentSession, agent: Agent) -> None:
        session.input.audio, session.output.audio = self.mic, self.speaker
        await session.start(agent, record=False)

    async def send_event(self, event: EventBase) -> None:
        self.events.append(event)

    async def close(self) -> None:
        self.closed = True

    def of(self, kind: str) -> list[Any]:
        return [event for event in self.events if event.type == kind]

    async def until(self, check: Callable[[], bool]) -> None:
        """Wait for ``check`` itself, however slow the machine is, but not for ever."""
        for _ in range(6_000):
            if check():
                return
            await asyncio.sleep(0.01)
        pytest.fail(f"did not happen within 60 s: {self.events}")

    async def quiet(self, texts: int) -> None:
        """Wait until the agent has said ``texts`` things and is listening."""
        await self.until(
            lambda: (
                len(self.of("agent.text")) >= texts
                and self.of("agent.state")[-1].state == "listening"
            )
        )


class Ears(FakeASR):
    """Returns the next transcript for each piece of speech."""

    def transcript_for(self, turn_id: int) -> str:
        return super().transcript_for(len(self.opens) - 1)


class Brain:
    """A model whose answer depends on the conversation only, so an early reply does no harm."""

    name = "stand-in"

    def __init__(self, answer: Callable[[list[Message]], Sequence[LLMEvent]]) -> None:
        self._answer = answer
        self.requests: list[tuple[list[Message], list[ToolSpec]]] = []

    async def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        self.requests.append((messages, tools))
        for event in self._answer(messages):
            if cancel.is_set:
                return
            yield event
        yield Done({}, "stop")


@contextlib.asynccontextmanager
async def _call(engines: Any, room: Room) -> AsyncIterator[FrameworkCall]:
    call = FrameworkCall(engines, room, session_id="s1", voice="af_heart", today_iso=TODAY)
    running = asyncio.create_task(call.run())
    try:
        yield call
    finally:
        await call.close("test_over")
        await asyncio.wait_for(running, 30)
    assert room.closed
    assert [event.seq for event in room.events] == list(range(len(room.events)))


def _engines(
    heard: Sequence[str],
    answer: Callable[[list[Message]], Sequence[LLMEvent]],
    tools: FakeToolBackend | None = None,
) -> tuple[Any, Brain]:
    brain = Brain(answer)
    return SimpleNamespace(
        asr=Ears(heard),
        tts=FakeTTS(),
        llm_factory=lambda: brain,
        tools=tools or FakeToolBackend(),
    ), brain


async def test_a_question_is_answered_with_a_tool() -> None:
    def answer(messages: list[Message]) -> Sequence[LLMEvent]:
        if messages[-1].role == "tool":
            return [TextDelta("We're open "), TextDelta("from nine to one.")]
        return [ToolCallEvent("c1", "clinic_faq", '{"topic": "hours"}')]

    tools = FakeToolBackend({"clinic_faq": {"answer": "9 to 1"}})
    engines, brain = _engines(["What are your hours on Saturday?"], answer, tools)
    room = Room()
    async with _call(engines, room):
        await room.quiet(1)
        room.mic.say("hours")
        await room.quiet(2)

    assert room.events[0].type == "session.ready"
    assert [event.text for event in room.of("transcript.final")] == [
        "What are your hours on Saturday?"
    ]
    said = room.of("agent.text")
    assert [(event.turn_id, event.text) for event in said] == [
        (0, DISCLOSURE_TEXT),
        (1, "We're open from nine to one."),
    ]
    assert tools.calls == [("clinic_faq", {"topic": "hours"})]
    assert room.of("tool.call")[0].name == "clinic_faq"
    assert room.of("tool.result")[0].ok
    assert room.events[-1].type == "session.end"
    assert room.events[-1].reason == "test_over"
    messages, specs = brain.requests[-1]
    assert messages[0].role == "system"
    assert TODAY in messages[0].content
    assert "confirm_booking" in {spec.name for spec in specs}


async def test_nothing_is_booked_before_the_caller_says_yes() -> None:
    def answer(messages: list[Message]) -> Sequence[LLMEvent]:
        confirm = ToolCallEvent(f"c{len(messages)}", "confirm_booking", '{"proposal_id": "p1"}')
        last = messages[-1]
        if last.role == "user":
            propose = ToolCallEvent("c0", "propose_booking", '{"slot_id": "s1"}')
            return [propose if "book" in last.content else confirm]
        if "p1" in last.content:
            return [confirm]
        if "error" in last.content:
            return [TextDelta(f"That's {SUMMARY}. Shall I book it?")]
        return [TextDelta("You're booked.")]

    tools = FakeToolBackend(
        {
            "propose_booking": {"proposal_id": "p1", "summary": SUMMARY},
            "confirm_booking": {"booking_id": "b1"},
        }
    )
    engines, _ = _engines(["I'd like to book on Tuesday.", "Yes, please."], answer, tools)
    room = Room()
    async with _call(engines, room):
        await room.quiet(1)
        room.mic.say("complete")
        await room.quiet(2)
        assert [name for name, _ in tools.calls] == ["propose_booking"]
        assert [event.kind for event in room.of("guardrail")] == ["blocked"]
        room.mic.say("hours")
        await room.quiet(3)

    assert [name for name, _ in tools.calls] == ["propose_booking", "confirm_booking"]
    assert room.of("agent.text")[-1].text == "You're booked."


async def test_an_emergency_gets_the_fixed_sentence_and_ends_the_call() -> None:
    engines, _ = _engines(
        ["I have chest pain and I can't breathe."], lambda _: [TextDelta("Let me look.")]
    )
    room = Room()
    async with _call(engines, room):
        await room.quiet(1)
        room.mic.say("hours")
        await room.until(lambda: bool(room.of("session.end")))

    assert [event.kind for event in room.of("guardrail")] == ["emergency"]
    assert [event.text for event in room.of("agent.text")] == [DISCLOSURE_TEXT, EMERGENCY_TEXT]
    assert room.events[-1].reason == "agent_end_call"


async def test_the_call_ends_after_the_goodbye() -> None:
    def answer(messages: list[Message]) -> Sequence[LLMEvent]:
        if messages[-1].role == "tool":
            return [TextDelta("Goodbye!")]
        return [ToolCallEvent("c1", "end_call", "{}")]

    engines, _ = _engines(["That's all, thank you."], answer)
    room = Room()
    async with _call(engines, room):
        await room.quiet(1)
        room.mic.say("hours")
        await room.until(lambda: bool(room.of("session.end")))

    assert room.of("agent.text")[-1].text == "Goodbye!"
    assert room.events[-1].reason == "agent_end_call"


async def test_the_caller_can_interrupt() -> None:
    long = "We have many times free this week. " * 40
    engines, _ = _engines(
        ["When are you free?", "Stop, please."],
        lambda messages: [TextDelta("Of course." if "Stop" in messages[-1].content else long)],
    )
    room = Room()
    async with _call(engines, room):
        await room.quiet(1)
        room.mic.say("hours")
        await room.until(lambda: room.of("agent.state")[-1].state == "speaking")
        await asyncio.sleep(3.5)  # the framework allows no interruption in the first 3 s
        assert room.speaker.interrupted == 0
        room.mic.say("complete")
        await room.until(lambda: "Of course." in [e.text for e in room.of("agent.text")])

    assert room.speaker.interrupted >= 1


async def test_a_call_that_nobody_joins_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agent.CALLER_JOIN_TIMEOUT_MS", 10)
    engines, _ = _engines([], lambda _: [])
    room = Room(empty=True)
    call = FrameworkCall(engines, room, session_id="s1", voice="af_heart", today_iso=TODAY)
    await asyncio.wait_for(call.run(), 30)
    assert [(event.type, event.reason) for event in room.events] == [
        ("session.end", "caller_never_joined")
    ]


def _history() -> llm.ChatContext:
    chat = llm.ChatContext.empty()
    chat.add_message(role="system", content="Be brief.")
    chat.add_message(role="assistant", content="Hello.")
    chat.add_message(role="user", content="Tuesday at two.")
    chat.add_message(role="assistant", content="Let me check.")
    chat.items.append(llm.FunctionCall(call_id="c1", name="find_slots", arguments="{}"))
    chat.items.append(
        llm.FunctionCallOutput(call_id="c1", name="find_slots", output="[]", is_error=False)
    )
    return chat


def test_tool_calls_belong_to_the_message_before_them() -> None:
    messages = messages_from(_history())
    assert [message.role for message in messages] == [
        "system",
        "assistant",
        "user",
        "assistant",
        "tool",
    ]
    assert [call.name for call in messages[3].tool_calls] == ["find_slots"]
    assert messages[4].tool_call_id == "c1"


def test_the_policy_sees_what_was_said_before_the_callers_turn() -> None:
    context = turn_context(_history())
    assert context.previous_agent_text_played == "Hello."
    assert context.last_user_text == "Tuesday at two."
    assert turn_context(llm.ChatContext.empty()).last_user_text == ""


@pytest.mark.mlx
async def test_a_short_call_with_the_real_models() -> None:
    engines = await load_engines(load_settings(), "real")
    answer = {"answer": "On Saturday the clinic is open from 9 am to 1 pm."}
    room = Room()
    try:
        tools: Any = FakeToolBackend({"clinic_faq": answer})
        async with _call(replace(engines, tools=tools), room):
            await room.quiet(1)
            room.mic.say("hours")
            await room.quiet(2)
    finally:
        await engines.aclose()
    assert "saturday" in room.of("transcript.final")[0].text.lower()
    reply = room.of("agent.text")[1].text.lower()
    assert "nine" in reply or "9" in reply
    assert np.abs(np.concatenate(room.speaker.pcm)).max() > 1_000
