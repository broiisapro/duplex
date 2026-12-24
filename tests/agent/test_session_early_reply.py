"""The model may start before the end of the caller's turn is decided.

With ``[session] speculative`` on, it starts on the last partial transcript.
The caller only hears that reply if the turn ends with the same words.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import pytest

from duplex.agent.config import SessionConfig
from duplex.agent.ports import NullTracer, TurnMetricsData
from duplex.agent.prompts import EMERGENCY_TEXT, NO_REPLY_TEXT
from duplex.agent.session import EARLY_REPLIES_PER_TURN
from duplex.agent.speculative import MAX_WAITING_EVENTS, EarlyReply, same_words
from duplex.core.cancel import CancelToken
from duplex.core.types import (
    ASREvent,
    Done,
    LLMEvent,
    Message,
    TextDelta,
    ToolCallEvent,
    ToolSpec,
)
from duplex.testing.fakes import FakeASR, FakeASRStream
from duplex.turn.endpointer import EndpointerConfig

ASKED = "What are your opening hours?"
HOURS = "We're open until five."
FIND = ToolCallEvent(id="c1", name="get_services", args_json="{}")
#: The detector says no, so a turn ends after 600 ms of silence.
WAIT = EndpointerConfig(max_silence_ms=600)
FIRST_WORD_MS = 200


class SlowModel:
    """Its first word takes 200 ms. Remembers what each request was and became."""

    name = "slow"

    def __init__(self, clock: Any, reply: Callable[[str, int], Sequence[LLMEvent]]) -> None:
        self._clock, self._reply = clock, reply
        self.requests: list[list[Message]] = []
        self.finished: list[int] = []
        self.hang = False
        self.fail_first = False

    async def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        number = len(self.requests)
        self.requests.append(messages)
        if self.fail_first and number == 0:
            raise RuntimeError("no model")
        while self.hang:
            with contextlib.suppress(asyncio.CancelledError):
                await self._clock.sleep(1)
        await self._clock.sleep(FIRST_WORD_MS / 1000)
        for event in self._reply(messages[-1].content, number):
            if cancel.is_set:
                return
            yield event
        self.finished.append(number)

    def asked(self) -> list[str]:
        return [messages[-1].content for messages in self.requests]


class HeardAs(FakeASR):
    """Partials say ``partial`` at once; the final says something of its own."""

    def __init__(self, clock: Any, partial: str, finals: Sequence[str]) -> None:
        super().__init__(finals, partial_cadence_ms=100, clock=clock)
        self.partial = partial

    def open(self, session_id: str) -> FakeASRStream:
        engine = self

        class Stream(FakeASRStream):
            def _partial_text(self) -> str:
                return engine.partial

        return Stream(self, session_id)


class MetricsTracer(NullTracer):
    """Has metrics for every turn, so that the session sends them."""

    def end_turn(
        self, turn_id: int, *, interrupted: bool, agent_text_played: str
    ) -> TurnMetricsData:
        return TurnMetricsData(turn_id, interrupted, {}, None)


def say(text: str) -> list[LLMEvent]:
    return [*(TextDelta(f"{word} ") for word in text.split()), Done({}, "stop")]


def build(
    make_harness: Callable[..., Any],
    reply: Callable[[str, int], Sequence[LLMEvent]] = lambda _text, _number: say(HOURS),
    *,
    partial: str = ASKED,
    finals: Sequence[str] = (ASKED,),
    early: bool = True,
    **kwargs: Any,
) -> Any:
    harness = make_harness(
        provider_wrapper=lambda _inner, clock: SlowModel(clock, reply),
        config=SessionConfig(today_iso="2026-10-20", session_id="early", speculative=early),
        endpointer_config=WAIT,
        detector_probabilities=(0.0,),
        **kwargs,
    )
    harness.session._tracer = MetricsTracer()
    harness.session._asr = harness.asr = HeardAs(harness.clock, partial, finals)
    return harness


async def start(harness: Any) -> None:
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")


async def answered(harness: Any, turn: int = 1) -> None:
    await harness.run_until(lambda: harness.session.turns_committed == turn, max_steps=200)
    await harness.run_until(lambda: harness.session.state == "listening", max_steps=1500)


def heard(harness: Any, turn: int = 1) -> str:
    return " ".join(
        e.text for e in harness.events_of("agent.text") if e.turn_id == turn and e.played
    )


def metrics(harness: Any, turn: int = 1) -> tuple[Any, Any, Any]:
    event = next(e for e in harness.events_of("turn.metrics") if e.turn_id == turn)
    return event.speculative_started, event.speculative_used, event.wasted_tokens


async def time_to_answer(make_harness: Callable[..., Any], *, early: bool) -> float:
    harness = build(make_harness, early=early)
    try:
        await start(harness)
        await harness.speak_then_silence(20, 0)
        before = harness.clock.now_ns()
        await harness.run_until(lambda: harness.session.state == "speaking", max_steps=200)
        took = (harness.clock.now_ns() - before) / 1e6
        await answered(harness)
        assert heard(harness) == HOURS
        assert harness.llm.asked() == [ASKED]
        return float(took)
    finally:
        await harness.close()


async def test_the_answer_comes_sooner(make_harness: Callable[..., Any]) -> None:
    normal = await time_to_answer(make_harness, early=False)
    early = await time_to_answer(make_harness, early=True)
    assert normal - early >= FIRST_WORD_MS - 40


async def test_a_used_reply_is_reported(make_harness: Callable[..., Any]) -> None:
    harness = build(make_harness)
    try:
        await start(harness)
        await harness.speak_then_silence(20, 0)
        await answered(harness)
        assert metrics(harness) == (True, True, 0)
        assert metrics(harness, 0) == (False, False, 0)
        assert [m.role for m in harness.session.history.messages_for_llm()][-2:] == [
            "user",
            "assistant",
        ]
    finally:
        await harness.close()


async def test_off_leaves_everything_as_it_was(make_harness: Callable[..., Any]) -> None:
    harness = build(make_harness, early=False)
    try:
        await start(harness)
        await harness.speak_then_silence(20, 25)
        assert harness.llm.requests == []
        await answered(harness)
        assert metrics(harness) == (None, None, None)
        assert "speculative" not in harness.events_of("turn.metrics")[-1].model_dump_json()
    finally:
        await harness.close()


async def test_nothing_shows_before_the_turn_is_decided(make_harness: Callable[..., Any]) -> None:
    harness = build(make_harness, lambda _text, number: [[FIND, *say("")], say(HOURS)][number])
    try:
        await start(harness)
        before = harness.session.history.messages_for_llm()
        await harness.speak_then_silence(20, 28)
        assert harness.llm.finished == [0]
        assert harness.session.turns_committed == 0
        assert harness.events_of("tool.call") == []
        assert harness.session.history.messages_for_llm() == before
        assert harness.session.state == "listening"
        await answered(harness)
        assert [e.name for e in harness.events_of("tool.call")] == [FIND.name]
        assert heard(harness).endswith(HOURS)
        assert metrics(harness) == (True, True, 0)
    finally:
        await harness.close()


async def test_a_caller_who_goes_on_is_answered_once(make_harness: Callable[..., Any]) -> None:
    harness = build(
        make_harness,
        lambda text, _number: say(HOURS if text == ASKED else "I shouldn't say this at all."),
        partial="What are",
    )
    try:
        await start(harness)
        await harness.speak_then_silence(20, 26)  # a pause, long enough for the whole reply
        assert harness.llm.asked() == ["What are"]
        harness.asr.partial = ASKED
        await harness.speak_then_silence(20, 0)
        await answered(harness)
        assert harness.llm.asked() == ["What are", ASKED]
        assert [e.text for e in harness.events_of("agent.text") if e.turn_id == 1] == [HOURS]
        assert "What are" not in [m.content for m in harness.session.history.messages_for_llm()]
        started, used, wasted = metrics(harness)
        assert (started, used) == (True, True)
        assert wasted == 6  # the six words of the first reply
    finally:
        await harness.close()


@pytest.mark.parametrize(
    ("final", "used"),
    [("what are your opening hours", True), ("What are your opening ours?", False)],
)
async def test_only_the_same_words_count(
    make_harness: Callable[..., Any], final: str, used: bool
) -> None:
    harness = build(make_harness, finals=[final])
    try:
        await start(harness)
        await harness.speak_then_silence(20, 0)
        await answered(harness)
        assert harness.llm.asked() == ([ASKED] if used else [ASKED, final])
        assert heard(harness) == HOURS
        assert metrics(harness) == (True, used, 0 if used else 4)
        assert harness.session.history.messages_for_llm()[-2].content == final
    finally:
        await harness.close()


@pytest.mark.parametrize("partial", ["My father has chest pain", "Hello"])
async def test_an_emergency_never_waits_for_the_model(
    make_harness: Callable[..., Any], partial: str
) -> None:
    harness = build(make_harness, partial=partial, finals=["My father has chest pain"])
    try:
        await start(harness)
        await harness.speak_then_silence(20, 0)
        await harness.run_until(harness.task.done, max_steps=2000)
        assert heard(harness) == EMERGENCY_TEXT
        assert harness.llm.asked() == ([] if partial != "Hello" else ["Hello"])
    finally:
        await harness.close()


async def test_someone_who_keeps_pausing_does_not_keep_the_model_busy(
    make_harness: Callable[..., Any],
) -> None:
    harness = build(make_harness)
    try:
        await start(harness)
        for _ in range(8):
            await harness.speak_then_silence(10, 15)
        assert harness.session.turns_committed == 0
        assert len(harness.llm.requests) == EARLY_REPLIES_PER_TURN
        await answered(harness)
        assert len(harness.llm.requests) == EARLY_REPLIES_PER_TURN + 1
        assert heard(harness) == HOURS
    finally:
        await harness.close()


async def test_the_next_turn_starts_early_again(make_harness: Callable[..., Any]) -> None:
    harness = build(make_harness, finals=[ASKED, ASKED])
    try:
        await start(harness)
        for turn in (1, 2):
            await harness.speak_then_silence(20, 0)
            await answered(harness, turn)
            assert metrics(harness, turn) == (True, True, 0)
        assert len(harness.llm.requests) == 2
    finally:
        await harness.close()


async def test_an_early_reply_can_be_interrupted(make_harness: Callable[..., Any]) -> None:
    long = " ".join(f"We have a free place at {hour} on Tuesday." for hour in range(8))
    harness = build(
        make_harness, lambda _t, number: say(HOURS if number else long), finals=[ASKED, "Stop."]
    )
    try:
        await start(harness)
        await harness.speak_then_silence(20, 0)
        await harness.run_until(lambda: harness.session.state == "speaking", max_steps=200)
        harness.asr.partial = "Stop that please"
        await harness.speak_then_silence(45, 0)
        assert harness.session.bargeins_confirmed == 1
        await answered(harness, 2)
        assert heard(harness, 2) == HOURS
        assert heard(harness, 1) != long
    finally:
        await harness.close()


async def test_an_early_failure_is_said_out_loud(make_harness: Callable[..., Any]) -> None:
    harness = build(make_harness)
    harness.llm.fail_first = True
    try:
        await start(harness)
        await harness.speak_then_silence(20, 0)
        await answered(harness)
        assert heard(harness) == NO_REPLY_TEXT
    finally:
        await harness.close()


@pytest.mark.parametrize("goes_on", [False, True])
async def test_a_stuck_early_reply_holds_nothing_up(
    make_harness: Callable[..., Any], goes_on: bool
) -> None:
    harness = build(make_harness)
    harness.llm.hang = True
    try:
        await start(harness)
        await harness.speak_then_silence(20, 20)
        assert len(harness.llm.requests) == 1
        if goes_on:
            before = harness.clock.now_ns()
            await harness.speak_then_silence(20, 0)
            assert (harness.clock.now_ns() - before) / 1e6 <= 420
            assert harness.session.turns_committed == 0
        await harness.close()
        assert harness.teardown_ms < 2000
    finally:
        harness.llm.hang = False
        for _ in range(60):
            harness.clock.advance(100)
            await asyncio.sleep(0)


async def test_a_model_that_never_ends_has_to_wait() -> None:
    """Its words don't pile up, and it ends when it is dropped."""
    told: list[int] = []

    class Endless:
        name = "endless"

        async def stream(
            self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
        ) -> AsyncIterator[LLMEvent]:
            while True:
                told.append(1)
                yield TextDelta("and ")

    early = EarlyReply(Endless(), [], ASKED, [])
    for _ in range(3 * MAX_WAITING_EVENTS):
        await asyncio.sleep(0)
    assert len(told) == MAX_WAITING_EVENTS + 1
    waiting = asyncio.ensure_future(anext(early.events()))
    await waiting
    early.drop()
    early.drop()
    await asyncio.wait({early.task}, timeout=1)
    assert early.task.cancelled()


async def test_dropping_wakes_a_turn_that_waits_for_words(make_harness: Callable[..., Any]) -> None:
    harness = build(make_harness)
    harness.llm.hang = True
    early = EarlyReply(harness.llm, [], ASKED, [])

    async def read() -> list[LLMEvent]:
        return [event async for event in early.events()]

    waiting = asyncio.create_task(read())
    await asyncio.sleep(0)
    early.drop()
    assert await asyncio.wait_for(waiting, timeout=1) == []
    harness.llm.hang = False
    harness.clock.advance(1000)
    await asyncio.wait({early.task}, timeout=1)


async def test_an_old_partial_is_not_mistaken_for_the_new_turn(
    make_harness: Callable[..., Any],
) -> None:
    """It covers nothing the caller has just said, so the model must not start."""
    harness = build(make_harness)
    try:
        await start(harness)
        await harness.speak_then_silence(20, 0)
        session = harness.session
        session._drop_early()
        asked = len(harness.llm.requests)
        session._quiet_since_ns = harness.clock.now_ns()
        await session._on_asr_event(ASREvent("partial", "Old words", harness.clock.now_ns() - 1, 0))
        await harness.pump(0)
        assert len(harness.llm.requests) == asked
    finally:
        await harness.close()


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        ("Yes, please.", "yes please", True),
        ("It's fine", "its fine", False),
        ("À quelle heure ?", "à quelle heure", True),
        ("on Tuesday", "on Thursday", False),
        ("", "?", True),
    ],
)
def test_same_words(first: str, second: str, same: bool) -> None:
    assert same_words(first, second) is same
