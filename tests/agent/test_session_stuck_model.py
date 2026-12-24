"""The language model or the voice stops answering in the middle of a call.

Like the real ones, these stand-ins don't stop when they're cancelled: a reply
waits for its place in the model's queue before it ends. The session must never
wait for them without a limit, and a turn it has let go must not come back.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import pytest

from duplex.agent.prompts import DISCLOSURE_TEXT, EMERGENCY_TEXT, FILLER_TEXT, NO_REPLY_TEXT
from duplex.agent.session import STUCK_TURN_MS
from duplex.core.cancel import CancelToken
from duplex.core.types import (
    AudioFrame,
    Done,
    LLMEvent,
    Message,
    TextDelta,
    ToolCallEvent,
    ToolSpec,
)
from duplex.testing.fakes import FakeTTS

HANG = "hang"
STALE = "This is the old answer."
HOURS = "We're open until five."
FIND = ToolCallEvent(id="c1", name="get_services", args_json="{}")

type Script = Sequence[LLMEvent | str | float]


async def until(event: asyncio.Event) -> None:
    """Wait for ``event`` and ignore every cancel, like a job that is running."""
    while not event.is_set():
        with contextlib.suppress(asyncio.CancelledError):
            await event.wait()


class StuckModel:
    """One script per request: events, seconds to wait, or ``HANG``."""

    name = "stuck"

    def __init__(self, clock: Any, scripts: Sequence[Script]) -> None:
        self._clock, self._scripts = clock, list(scripts)
        self.requests: list[list[Message]] = []
        self.released = asyncio.Event()

    async def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        script = self._scripts[len(self.requests)]
        self.requests.append(messages)
        for step in script:
            if step == HANG:
                await until(self.released)
                yield TextDelta(STALE)
                yield FIND
                yield Done({}, "stop")
            elif isinstance(step, float):
                await self._clock.sleep(step)
            else:
                assert not isinstance(step, (str, int))
                yield step


class StuckVoice(FakeTTS):
    """Speaks ``healthy`` texts, then never delivers a sound again."""

    def __init__(self, healthy: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.healthy = healthy
        self.released = asyncio.Event()

    async def synthesize(
        self, text: str, voice: str, cancel: CancelToken
    ) -> AsyncIterator[AudioFrame]:
        self.healthy -= 1
        if self.healthy < 0:
            await until(self.released)
        async for frame in super().synthesize(text, voice, cancel):
            yield frame


def reply(text: str) -> Script:
    return [TextDelta(text), Done({}, "stop")]


def build(make_harness: Callable[..., Any], scripts: Sequence[Script], **kwargs: Any) -> Any:
    kwargs.setdefault("transcripts", [f"question {n}" for n in range(len(scripts))])
    return make_harness(provider_wrapper=lambda _inner, clock: StuckModel(clock, scripts), **kwargs)


async def start(harness: Any) -> None:
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")


async def speak(harness: Any, turn: int) -> None:
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.session.turns_committed == turn, max_steps=100)


async def answered(harness: Any) -> None:
    await harness.run_until(lambda: harness.session.state in ("listening", "ended"), max_steps=3000)


def heard(harness: Any, turn: int) -> str:
    return " ".join(
        e.text for e in harness.events_of("agent.text") if e.turn_id == turn and e.played
    )


async def finish(harness: Any) -> None:
    """Let the stuck jobs end, so nothing outlives the test."""
    for part in (harness.llm, harness.tts):
        if hasattr(part, "released"):
            part.released.set()
    await harness.close()


async def test_speaking_again_gets_an_answer_at_once(make_harness: Callable[..., Any]) -> None:
    harness = build(make_harness, [[HANG], reply(HOURS)])
    try:
        await start(harness)
        await speak(harness, 1)
        await speak(harness, 2)
        before = harness.clock.now_ns()
        await harness.run_until(lambda: harness.session.state == "speaking", max_steps=50)
        assert (harness.clock.now_ns() - before) / 1e6 <= 500
        await answered(harness)
        assert heard(harness, 2) == HOURS
    finally:
        await finish(harness)


async def test_a_turn_that_was_let_go_stays_away(make_harness: Callable[..., Any]) -> None:
    harness = build(make_harness, [[HANG], reply(f"{HOURS} Is there anything else?")])
    try:
        await start(harness)
        await speak(harness, 1)
        await speak(harness, 2)
        await harness.run_until(lambda: harness.session.state == "speaking", max_steps=50)
        harness.llm.released.set()  # the old job wakes up during the new answer
        await answered(harness)
        assert STALE not in " ".join(e.text for e in harness.events_of("agent.text"))
        assert STALE not in repr(harness.session.history.messages_for_llm())
        assert harness.events_of("tool.call") == []
        assert heard(harness, 2) == f"{HOURS} Is there anything else?"
        assert len(harness.llm.requests) == 2
    finally:
        await finish(harness)


async def test_many_stuck_turns_use_nothing_up(make_harness: Callable[..., Any]) -> None:
    stuck: Script = [TextDelta("Well, let me see. "), HANG]
    harness = build(make_harness, [*[stuck] * 7, reply(HOURS)])
    try:
        await start(harness)
        for turn in range(1, 9):
            await speak(harness, turn)
        await answered(harness)
        assert heard(harness, 8) == HOURS
    finally:
        await finish(harness)


async def test_many_stuck_sentences_use_nothing_up(make_harness: Callable[..., Any]) -> None:
    voice = StuckVoice(healthy=1)
    harness = build(make_harness, [reply(HOURS)] * 7, tts=voice)
    try:
        await start(harness)
        for turn in range(1, 7):
            await speak(harness, turn)
        voice.healthy = 99
        await speak(harness, 7)
        await answered(harness)
        assert heard(harness, 7) == HOURS
    finally:
        await finish(harness)


async def test_the_second_cancel_comes_before_letting_go(
    make_harness: Callable[..., Any],
) -> None:
    """The real model connection waits for its queue on the first one only."""
    cancels: list[int] = []

    class Queued(StuckModel):
        async def stream(
            self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
        ) -> AsyncIterator[LLMEvent]:
            if self.requests:
                async for event in super().stream(messages, tools, cancel):
                    yield event
                return
            self.requests.append(messages)
            try:
                await self.released.wait()
            finally:
                cancels.append(1)
                try:
                    await self.released.wait()
                finally:
                    cancels.append(2)

    harness = make_harness(
        provider_wrapper=lambda _inner, clock: Queued(clock, [[], reply(HOURS)]),
        transcripts=["one", "two"],
    )
    try:
        await start(harness)
        await speak(harness, 1)
        await speak(harness, 2)
        await answered(harness)
        assert cancels == [1, 2]
        assert not harness.session._let_go
        assert heard(harness, 2) == HOURS
    finally:
        await finish(harness)


async def test_the_session_can_be_cancelled_while_it_waits(
    make_harness: Callable[..., Any],
) -> None:
    harness = build(make_harness, [[HANG], reply(HOURS)])
    try:
        await start(harness)
        await speak(harness, 1)
        harness.session._playback.cancel(1)
        waiting = asyncio.create_task(harness.session._interrupt_active_turn("test"))
        for _ in range(6):  # 120 ms: the worker has been cancelled, but doesn't stop
            await harness.pump()
        assert not waiting.done()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
    finally:
        await finish(harness)


@pytest.mark.parametrize("steps", [None, *range(12)])
async def test_the_call_ends_in_time(make_harness: Callable[..., Any], steps: int | None) -> None:
    """Closed, or cancelled at different moments of the main loop."""
    harness = build(make_harness, [[HANG]])
    try:
        await start(harness)
        await speak(harness, 1)
        before = harness.clock.now_ns()
        if steps is None:
            await harness.session.close("test")
        else:
            harness.inject_silence()
            for _ in range(steps):
                await asyncio.sleep(0)
            harness.task.cancel()
        while not harness.task.done():
            await harness.pump()
            assert (harness.clock.now_ns() - before) / 1e6 < 2000
        assert harness.task.cancelled() is (steps is not None)
    finally:
        harness.llm.released.set()


async def test_silence_from_the_model_ends_in_a_question(
    make_harness: Callable[..., Any],
) -> None:
    harness = build(make_harness, [[HANG], reply(HOURS)])
    try:
        await start(harness)
        await speak(harness, 1)
        before = harness.clock.now_ns()
        await answered(harness)
        assert heard(harness, 1) == NO_REPLY_TEXT
        assert (harness.clock.now_ns() - before) / 1e6 >= STUCK_TURN_MS
        await speak(harness, 2)
        await answered(harness)
        assert heard(harness, 2) == HOURS
        assert harness.session.history.messages_for_llm()[-3].content == NO_REPLY_TEXT
    finally:
        await finish(harness)


async def test_silence_after_a_tool_ends_in_a_question(make_harness: Callable[..., Any]) -> None:
    harness = build(
        make_harness, [[FIND, Done({}, "tool_calls")], [HANG]], slow_tools=frozenset({FIND.name})
    )
    try:
        await start(harness)
        await speak(harness, 1)
        await answered(harness)
        assert heard(harness, 1) == f"{FILLER_TEXT} {NO_REPLY_TEXT}"
        indexes = [e.chunk_index for e in harness.events_of("agent.text") if e.turn_id == 1]
        assert len(indexes) == len(set(indexes))
    finally:
        await finish(harness)


async def test_a_slow_model_is_not_cut_off(make_harness: Callable[..., Any]) -> None:
    almost = STUCK_TURN_MS / 1000 - 2
    harness = build(
        make_harness,
        [[almost, TextDelta("We're open "), almost, TextDelta("until five."), Done({}, "stop")]],
    )
    try:
        await start(harness)
        await speak(harness, 1)
        await answered(harness)
        assert heard(harness, 1) == HOURS
    finally:
        await finish(harness)


async def test_a_long_answer_is_not_cut_off(make_harness: Callable[..., Any]) -> None:
    long = " ".join(f"We have a free place at {hour} on Tuesday afternoon." for hour in range(45))
    harness = build(make_harness, [reply(long)])
    try:
        await start(harness)
        await speak(harness, 1)
        before = harness.clock.now_ns()
        await answered(harness)
        assert (harness.clock.now_ns() - before) / 1e6 > 2 * STUCK_TURN_MS
        assert heard(harness, 1) == long
    finally:
        await finish(harness)


@pytest.mark.parametrize("healthy", [0, 1], ids=["from the start", "after the disclosure"])
async def test_a_dead_voice_ends_the_call(make_harness: Callable[..., Any], healthy: int) -> None:
    harness = build(make_harness, [reply(HOURS)], tts=StuckVoice(healthy))
    try:
        await harness.start()
        if healthy:
            await harness.run_until(lambda: harness.session.state == "listening")
            await speak(harness, 1)
        await harness.run_until(harness.task.done, max_steps=2 * STUCK_TURN_MS // 20 + 200)
        assert harness.task.done()
        assert harness.events_of("session.end")[-1].reason == "agent_stuck"
        assert HOURS not in repr(harness.session.history.messages_for_llm())
    finally:
        await finish(harness)


@pytest.mark.parametrize(("healthy", "wanted"), [(0, DISCLOSURE_TEXT), (1, EMERGENCY_TEXT)])
async def test_a_voice_that_hangs_once_repeats_what_must_be_said(
    make_harness: Callable[..., Any], healthy: int, wanted: str
) -> None:
    voice = StuckVoice(healthy)
    harness = build(
        make_harness, [reply(HOURS)], tts=voice, transcripts=["my father has chest pain"]
    )
    try:
        await harness.start()
        if healthy:
            await harness.run_until(lambda: harness.session.state == "listening")
            await speak(harness, 1)
        await harness.run_until(lambda: voice.healthy == -1)
        voice.healthy = 99
        await answered(harness)
        assert heard(harness, healthy) == wanted
    finally:
        await finish(harness)
