"""A turn that failed or used a tool is always answered out loud."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import pytest

from duplex.agent.prompts import FILLER_TEXT, NO_REPLY_TEXT
from duplex.core.cancel import CancelToken
from duplex.core.clock import Clock
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolCallEvent, ToolSpec

FIND = ToolCallEvent(
    id="c1", name="find_slots", args_json='{"service": "initial_assessment", "day": "tuesday"}'
)


class FailingProvider:
    """Plays one script per request; an exception in a script is raised there."""

    name = "failing"

    def __init__(self, scripts: Sequence[Sequence[LLMEvent | Exception]]) -> None:
        self._scripts = list(scripts)
        self.requests: list[list[Message]] = []

    async def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        del tools
        script = self._scripts[min(len(self.requests), len(self._scripts) - 1)]
        self.requests.append(messages)
        for event in script:
            if cancel.is_set:
                return
            if isinstance(event, Exception):
                raise event
            yield event


def say(text: str) -> list[LLMEvent | Exception]:
    return [TextDelta(text), Done({}, "stop")]


def spoken(harness: Any, turn_id: int) -> list[str]:
    return [
        event.text
        for event in harness.events_of("agent.text")
        if event.turn_id == turn_id and event.played
    ]


async def answer(
    make_harness: Callable[..., Any], *scripts: Sequence[LLMEvent | Exception], turns: int = 1
) -> Any:
    """Run ``turns`` caller turns against ``scripts``, one script per request."""
    provider = FailingProvider(scripts)
    harness = make_harness(
        transcripts=["what is free on tuesday"] * turns,
        provider_wrapper=lambda _scripted, _clock: provider,
    )
    await harness.start()
    for turn in range(1, turns + 1):
        await harness.run_until(lambda: harness.session.state == "listening")
        await harness.speak_then_silence(3, 0)
        await harness.run_until(
            lambda turn=turn: (
                harness.session.turns_committed == turn and harness.session.state == "listening"
            )
        )
    await harness.close()
    return harness


FAILURE = RuntimeError("the model failed")


@pytest.mark.parametrize(
    ("scripts", "expected"),
    [
        pytest.param([[FIND], []], [FILLER_TEXT, NO_REPLY_TEXT], id="empty after a tool"),
        pytest.param([[FIND], [FAILURE]], [FILLER_TEXT, NO_REPLY_TEXT], id="error after a tool"),
        pytest.param([[FAILURE]], [NO_REPLY_TEXT], id="error straight away"),
        pytest.param(
            [[TextDelta("There is"), FAILURE]], [NO_REPLY_TEXT], id="error before a full sentence"
        ),
    ],
)
async def test_a_turn_without_an_answer_says_so(
    make_harness: Callable[..., Any],
    scripts: list[list[LLMEvent | Exception]],
    expected: list[str],
) -> None:
    harness = await answer(make_harness, *scripts)
    assert spoken(harness, 1) == expected


async def test_reaching_the_tool_limit_says_so(make_harness: Callable[..., Any]) -> None:
    harness = await answer(make_harness, [FIND])
    assert spoken(harness, 1)[-1] == NO_REPLY_TEXT
    assert spoken(harness, 1).count(NO_REPLY_TEXT) == 1


async def test_the_call_goes_on_after_a_failed_turn(make_harness: Callable[..., Any]) -> None:
    harness = await answer(make_harness, [FAILURE], say("Two o'clock is free."), turns=2)
    assert spoken(harness, 2) == ["Two o'clock is free."]
    history = harness.session.history.messages_for_llm()
    assert [message.content for message in history if message.role == "assistant"][1:] == [
        NO_REPLY_TEXT,
        "Two o'clock is free.",
    ]


async def test_an_answer_cut_short_by_an_error_gets_nothing_added(
    make_harness: Callable[..., Any],
) -> None:
    script: list[LLMEvent | Exception] = [TextDelta("Two o'clock on Tuesday is free. And"), FAILURE]
    harness = await answer(make_harness, script)
    assert spoken(harness, 1) == ["Two o'clock on Tuesday is free."]


async def test_hanging_up_without_a_word_adds_nothing(make_harness: Callable[..., Any]) -> None:
    provider = FailingProvider([[ToolCallEvent(id="c1", name="end_call", args_json="{}")]])
    harness = make_harness(transcripts=["bye"], provider_wrapper=lambda _scripted, _clock: provider)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(3, 0)
    await harness.run_until(lambda: bool(harness.events_of("session.end")))
    assert spoken(harness, 1) == []
    await harness.close()


async def test_an_interrupted_turn_does_not_apologise(make_harness: Callable[..., Any]) -> None:
    """The caller cut the filler off, so the turn is over and says nothing else."""
    harness = make_harness(
        transcripts=["what is free on tuesday", "never mind that"],
        provider_wrapper=lambda _scripted, clock: SlowSecondRequest(clock),
        tts_frame_delay_ms=5.0,
    )
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(3, 0)
    await harness.run_until(lambda: harness.session.state == "speaking")
    await harness.speak_then_silence(22, 0)
    await harness.run_until(lambda: harness.session.turns_committed == 2)
    assert harness.session.bargeins_confirmed == 1
    assert NO_REPLY_TEXT not in [event.text for event in harness.events_of("agent.text")]
    await harness.close()


class SlowSecondRequest(FailingProvider):
    """Calls a tool, then thinks for two seconds before it says nothing."""

    def __init__(self, clock: Clock) -> None:
        super().__init__([[FIND], []])
        self._clock = clock

    async def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        if self.requests:
            await self._clock.sleep(2.0)
        async for event in super().stream(messages, tools, cancel):
            yield event


class BrokenTools:
    """A tool backend that fails in a way no caller of it expects."""

    async def call(self, name: str, args: dict[str, object]) -> dict[str, object]:
        raise RuntimeError(f"{name} crashed")


async def test_a_crashed_tool_leaves_no_call_without_a_result(
    make_harness: Callable[..., Any],
) -> None:
    provider = FailingProvider([[FIND], say("Hello again.")])
    harness = make_harness(
        transcripts=["what is free on tuesday", "hello"],
        provider_wrapper=lambda _scripted, _clock: provider,
        tools=BrokenTools(),
    )
    await harness.start()
    for turn in (1, 2):
        await harness.run_until(lambda: harness.session.state == "listening")
        await harness.speak_then_silence(3, 0)
        await harness.run_until(lambda turn=turn: harness.session.turns_committed == turn)
    await harness.run_until(lambda: harness.session.state == "listening")
    assert spoken(harness, 1) == [FILLER_TEXT, NO_REPLY_TEXT]
    called = [call.id for message in provider.requests[-1] for call in message.tool_calls]
    answered = [message.tool_call_id for message in provider.requests[-1] if message.role == "tool"]
    assert called == answered == ["c1"]
    await harness.close()
