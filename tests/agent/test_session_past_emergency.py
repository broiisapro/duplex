"""A past or denied emergency gets one question back; only a plain no goes on."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from duplex.agent.danger import didnt_understand
from duplex.agent.prompts import fixed_texts
from duplex.agent.session import DANGER_ANSWER_MS, only_a_french_emergency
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
    # "Elle ne répond pas" can only be French, whatever the call was in so far.
    only_french = only_a_french_emergency(answer)
    await assert_it_ends_as_an_emergency(harness, FR.emergency if only_french else EN.emergency)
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


async def speak_over_the_question(
    make_harness: Callable[..., Any], said: Sequence[str], frames: int, *, partials: bool = True
) -> Any:
    """The second line starts with the question; the others follow in silence."""
    harness = make_harness(
        transcripts=said, scripts=[[TextDelta(HELP), Done({}, "stop")]] * len(said)
    )
    if not partials:
        harness.asr._cadence_ns = 10**12
    await harness.start()
    await harness.run_until(lambda: harness.events_of("agent.text") != [])
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.session.state == "speaking")
    for turn in range(2, len(said) + 1):
        await harness.speak_then_silence(frames, 0)
        await harness.run_until(
            lambda turn=turn: (
                harness.session.turns_committed == turn and harness.session.state == "listening"
            ),
            max_steps=2000,
        )
    return harness


def spoken(harness: Any) -> list[str]:
    """What the agent began to say after the greeting."""
    return [event.text for event in harness.events_of("agent.text")][1:]


@pytest.mark.parametrize("yes", ["Yes, please hurry!", "Yeah", "yeah yeah", "Help!", "Oui"])
async def test_a_yes_over_the_question_counts_at_once(
    make_harness: Callable[..., Any], yes: str
) -> None:
    harness = await speak_over_the_question(make_harness, [PAST, yes], 22)
    assert harness.clock.now_ns() / 1e6 < DANGER_ANSWER_MS  # not only after the silence
    assert harness.session.false_pauses == 0  # the agent didn't go on over it
    assert EN.danger_question not in heard(harness)
    await assert_it_ends_as_an_emergency(harness)
    await harness.close()


async def test_a_yes_whose_words_come_late_counts_too(make_harness: Callable[..., Any]) -> None:
    """The recogniser has no words yet when the sound ends."""
    harness = await speak_over_the_question(make_harness, [PAST, "Yeah"], 10, partials=False)
    assert harness.session.false_pauses == 1
    await assert_it_ends_as_an_emergency(harness)
    await harness.close()


async def test_a_cough_over_the_question_changes_nothing(make_harness: Callable[..., Any]) -> None:
    harness = await speak_over_the_question(make_harness, [PAST], 0)
    harness.asr._transcripts.append("")
    await harness.speak_then_silence(10, 0)
    await harness.run_until(lambda: harness.session.state == "listening", max_steps=2000)
    assert heard(harness) == [EN.danger_question]
    assert harness.session.turns_committed == 1
    await harness.close()


@pytest.mark.parametrize(
    "more", ["and I need physio for my hand", "and that stroke was last year", "mm-hm", ""]
)
async def test_talking_on_over_the_question_brings_it_again(
    make_harness: Callable[..., Any], more: str
) -> None:
    harness = await speak_over_the_question(make_harness, [PAST, more, "No."], 40)
    assert spoken(harness)[:2] == [EN.danger_question] * 2
    assert heard(harness)[0] == EN.danger_question
    assert " ".join(heard(harness)[1:]) == HELP
    assert harness.events_of("guardrail") == []
    await harness.close()


async def test_an_emergency_over_the_question_counts_at_once(
    make_harness: Callable[..., Any],
) -> None:
    harness = await speak_over_the_question(make_harness, [PAST, "My chest hurts right now."], 40)
    assert spoken(harness) == [EN.danger_question, EN.emergency]
    await assert_it_ends_as_an_emergency(harness)
    await harness.close()


@pytest.mark.parametrize(
    "what",
    [
        "Sorry, what?",
        "Hello?",
        "Can you repeat that, please?",
        "I didn't catch that.",
        "Pardon ?",
        "Vous pouvez répéter ?",
        "J'ai pas compris.",
        "Allô ?",
        "Um.",
        "Hang on.",
        "Attendez.",
    ],
)
async def test_who_did_not_understand_is_asked_once_more(
    make_harness: Callable[..., Any], what: str
) -> None:
    harness = await call(make_harness, [PAST, what, "No."])
    assert heard(harness)[:2] == [EN.danger_question] * 2
    assert " ".join(heard(harness)[2:]) == HELP
    await harness.close()


@pytest.mark.parametrize(
    "answer", ["What? No.", "Sorry? Oh, no.", "Quoi ? Non.", "Pardon ? Non, non."]
)
async def test_a_no_after_asking_back_goes_on(
    make_harness: Callable[..., Any], answer: str
) -> None:
    harness = await call(make_harness, [PAST, answer])
    assert heard(harness)[0] == EN.danger_question
    assert " ".join(heard(harness)[1:]) == HELP
    await harness.close()


@pytest.mark.parametrize(
    "answer", ["What? Yes!", "Sorry? No, he's not breathing.", "Hello? Can you help me?"]
)
async def test_asking_back_hides_no_danger(make_harness: Callable[..., Any], answer: str) -> None:
    harness = await call(make_harness, [PAST, answer])
    await assert_it_ends_as_an_emergency(harness)
    await harness.close()


async def test_it_is_asked_twice_at_most(make_harness: Callable[..., Any]) -> None:
    harness = await call(make_harness, [PAST, "Sorry, what?", "Sorry, what?"])
    assert heard(harness) == [EN.danger_question, EN.danger_question, EN.emergency]
    await assert_it_ends_as_an_emergency(harness)
    await harness.close()


async def test_silence_after_the_second_question(make_harness: Callable[..., Any]) -> None:
    harness = await call(make_harness, [PAST, "Sorry, what?"])
    await assert_it_ends_as_an_emergency(harness)
    await harness.close()


def test_no_unclear_answer_counts_as_not_understood() -> None:
    answers = [*lines("answers_unclear_or_danger"), *lines("answers_nobody_in_danger")]
    assert [answer for answer in answers if didnt_understand(answer)] == []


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
