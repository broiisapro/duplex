"""A past or denied emergency gets one question back; only a plain no goes on."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from duplex.agent.prompts import fixed_texts
from duplex.agent.session import DANGER_ANSWER_MS
from duplex.core.types import Done, TextDelta

EN, FR = fixed_texts("en"), fixed_texts("fr")
DATA = Path(__file__).parents[1] / "tools" / "data"
PAST = "I had a stroke last year and my left hand is still pretty weak."
HELP = "Sorry to hear that. Shall I look for a time?"


def lines(name: str) -> list[str]:
    return (DATA / f"{name}.txt").read_text(encoding="utf-8").split("\n")[:-1]


async def call(make_harness: Callable[..., Any], said: Sequence[str]) -> Any:
    """Say each line and hear the answer. Stops when the call has ended."""
    harness = make_harness(
        transcripts=list(said), scripts=[[TextDelta(HELP), Done({}, "stop")]] * len(said)
    )
    await harness.start()
    await harness.run_until(lambda: harness.events_of("agent.text") != [])
    await harness.run_until(lambda: harness.session.state == "listening")
    for turn in range(1, len(said) + 1):
        await harness.speak_then_silence(20, 0)
        await harness.run_until(
            lambda turn=turn: (
                harness.session.turns_committed == turn and harness.session.state == "listening"
            ),
            max_steps=2000,
        )
    return harness


def heard(harness: Any) -> list[str]:
    """What the caller heard after the greeting."""
    return [event.text for event in harness.events_of("agent.text") if event.played][1:]


async def assert_it_ends_as_an_emergency(harness: Any, text: str = EN.emergency) -> None:
    await harness.run_until(harness.task.done, max_steps=1000)
    assert heard(harness)[-1] == text
    assert harness.llm.requests == []
    assert [event.kind for event in harness.events_of("guardrail")] == ["emergency"]
    assert [event.reason for event in harness.events_of("session.end")] == ["agent_end_call"]


@pytest.mark.parametrize("said", lines("over_emergencies"))
async def test_it_asks_before_it_ends_the_call(make_harness: Callable[..., Any], said: str) -> None:
    harness = await call(make_harness, [said])
    assert heard(harness) in ([EN.danger_question], [FR.danger_question])
    assert harness.llm.requests == []
    assert harness.events_of("guardrail") == []
    await harness.close()


@pytest.mark.parametrize("answer", lines("answers_nobody_in_danger"))
async def test_a_plain_no_goes_on(make_harness: Callable[..., Any], answer: str) -> None:
    harness = await call(make_harness, [PAST, answer])
    assert heard(harness)[0] == EN.danger_question
    assert " ".join(heard(harness)[1:]) == HELP
    asked = [message.content for message in harness.llm.requests[0][0]]
    assert asked[-3:] == [PAST, EN.danger_question, answer]
    await harness.close()


async def test_after_a_no_the_wait_is_over(make_harness: Callable[..., Any]) -> None:
    harness = await call(make_harness, [PAST, "No."])
    for _ in range(DANGER_ANSWER_MS // 20 + 50):
        harness.inject_silence()
        await harness.pump()
    assert harness.events_of("session.end") == []
    assert harness.events_of("guardrail") == []
    await harness.close()


@pytest.mark.parametrize("answer", ["", *lines("answers_unclear_or_danger")])
async def test_everything_else_is_an_emergency(
    make_harness: Callable[..., Any], answer: str
) -> None:
    harness = await call(make_harness, [PAST, answer])
    await assert_it_ends_as_an_emergency(harness)
    await harness.close()


async def test_silence_is_an_emergency(make_harness: Callable[..., Any]) -> None:
    harness = await call(make_harness, [PAST])
    before = harness.clock.now_ns()
    await harness.run_until(lambda: harness.session.state != "listening", max_steps=1000)
    waited_ms = (harness.clock.now_ns() - before) / 1e6
    assert DANGER_ANSWER_MS - 200 <= waited_ms <= DANGER_ANSWER_MS + 200
    await assert_it_ends_as_an_emergency(harness)
    indexes = [event.chunk_index for event in harness.events_of("agent.text")][1:]
    assert indexes == [0, 1]
    await harness.close()


async def test_a_late_answer_is_still_an_answer(make_harness: Callable[..., Any]) -> None:
    """The caller begins just before the wait ends, and speaks past it."""
    harness = await call(make_harness, [PAST])
    harness.asr._transcripts.append("No, everybody's fine.")
    for _ in range((DANGER_ANSWER_MS - 300) // 20):
        harness.inject_silence()
        await harness.pump()
    await harness.speak_then_silence(60, 0)
    await harness.run_until(lambda: len(heard(harness)) > 1, max_steps=1000)
    assert HELP.startswith(heard(harness)[1])
    assert harness.events_of("guardrail") == []
    await harness.close()


async def test_a_noise_as_the_wait_ends_only_starts_it_again(
    make_harness: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = await call(make_harness, [PAST])
    session = harness.session
    session._danger_task.cancel()  # the first wait has just ended
    with monkeypatch.context() as noise:
        noise.setattr(type(session._endpointer), "in_turn", property(lambda _self: True))
        await session._on_no_answer()
    assert heard(harness) == [EN.danger_question]
    await assert_it_ends_as_an_emergency(harness)
    await harness.close()


async def test_the_question_can_be_interrupted(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(transcripts=[PAST, "Yes, please hurry!"], tts_frame_delay_ms=5.0)
    await harness.start()
    await harness.run_until(lambda: harness.events_of("agent.text") != [])
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.session.state == "speaking")
    await harness.speak_then_silence(40, 0)
    await harness.run_until(harness.task.done, max_steps=2000)
    assert heard(harness)[-1] == EN.emergency
    await harness.close()


async def test_a_second_mention_is_asked_about_again(make_harness: Callable[..., Any]) -> None:
    harness = await call(make_harness, [PAST, "No.", PAST, "No."])
    assert heard(harness).count(EN.danger_question) == 2
    assert len(harness.llm.requests) == 2
    await harness.close()


async def test_a_present_emergency_gets_no_question(make_harness: Callable[..., Any]) -> None:
    harness = await call(make_harness, ["My father has chest pain."])
    assert heard(harness) == [EN.emergency]
    await assert_it_ends_as_an_emergency(harness)
    await harness.close()


async def test_hanging_up_while_the_question_is_open(make_harness: Callable[..., Any]) -> None:
    harness = await call(make_harness, [PAST])
    await harness.close()
    assert harness.session._danger_task is not None
    await harness.pump()
    assert harness.session._danger_task.done()
    assert heard(harness) == [EN.danger_question]
