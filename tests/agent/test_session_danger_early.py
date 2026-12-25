"""Somebody is in danger, and the caller says so before the question about it is over."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from agent.test_session_past_emergency import EN, FR, HELP, PAST, heard
from duplex.agent.danger import is_no_answer_yet
from duplex.core.types import Done, TextDelta

PAST_FR = "J'ai eu un AVC l'an dernier et j'ai besoin de physio."


@pytest.mark.parametrize(
    "answer",
    [
        "My husband is in danger right now.",
        "Someone is in danger right now.",
        "I'm in danger.",
        "He's really in danger!",
        "They are in danger",
        "I don't know what to do, she's in danger.",
        "She's in danger of dying.",
        "Mon mari est en danger en ce moment.",
        "Je suis en danger.",
        "Ma mère est vraiment en danger !",
        "Elle est en danger de mort.",
    ],
)
def test_saying_that_somebody_is_in_danger_is_an_answer(answer: str) -> None:
    assert not is_no_answer_yet(answer, heard_it_all=False)


@pytest.mark.parametrize(
    "answer",
    [
        # The question itself, from the caller's loudspeaker.
        "is anyone in danger right",
        "Is anyone in danger right now?",
        "in danger right now",
        "est-ce que quelqu'un est en danger en ce",
        "Quelqu'un est en danger en ce moment",
        # The rest of the caller's own sentence.
        "and my knee still hurts.",
        "I was in danger back then.",
        "I don't think he's in danger.",
        "Nobody is in danger.",
        "He isn't in danger.",
        "I'm in danger of falling when I use the stairs.",
        "Mon mari n'est pas en danger.",
        "Je suis en danger de tomber dans les escaliers.",
    ],
)
def test_other_words_over_the_question_are_no_answer_yet(answer: str) -> None:
    assert is_no_answer_yet(answer, heard_it_all=False)


@pytest.mark.parametrize(
    "answer",
    [
        "is anyone in danger right",
        "Is anyone in danger right now?",
        "Est-ce que quelqu'un est en danger en ce",
        "Est-ce que quelqu'un est en danger en ce moment ?",
    ],
)
def test_the_question_itself_never_answers_it(answer: str) -> None:
    assert is_no_answer_yet(answer, heard_it_all=True)


@pytest.mark.parametrize(
    "answer", ["In danger.", "Right now.", "Is anyone there?", "Quelqu'un est en danger."]
)
def test_words_from_the_question_can_be_an_answer_once_it_was_heard(answer: str) -> None:
    assert not is_no_answer_yet(answer, heard_it_all=True)


async def early(
    make_harness: Callable[..., Any], first: str, answer: str, language: str = "en"
) -> Any:
    """Say ``answer`` when the agent has only just begun to ask."""
    harness = make_harness(
        transcripts=[first, answer, "No."],
        scripts=[[TextDelta(HELP), Done({}, "stop")]] * 2,
        tts_frame_delay_ms=5.0,
    )
    harness.asr._languages = [language] * 3
    await harness.start()
    await harness.run_until(lambda: harness.events_of("agent.text") != [])
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.session._danger_task is not None)
    await harness.run_until(lambda: harness.session.state == "speaking")
    await harness.speak_then_silence(20, 40)
    return harness


@pytest.mark.parametrize(
    ("first", "answer", "language"),
    [
        (PAST, "My husband is in danger right now.", "en"),
        (PAST_FR, "Mon mari est en danger en ce moment.", "fr"),
    ],
)
async def test_the_emergency_text_comes_at_once(
    make_harness: Callable[..., Any], first: str, answer: str, language: str
) -> None:
    harness = await early(make_harness, first, answer, language)
    texts = FR if language == "fr" else EN
    await harness.run_until(harness.task.done, max_steps=1000)
    assert heard(harness)[-1] == texts.emergency
    assert texts.danger_question not in heard(harness)  # cut off, and not asked again
    assert [event.kind for event in harness.events_of("guardrail")] == ["emergency"]


async def test_the_end_of_another_sentence_is_asked_about_again(
    make_harness: Callable[..., Any],
) -> None:
    harness = await early(make_harness, PAST, "and my knee still hurts.")
    await harness.run_until(lambda: heard(harness)[-1:] == [EN.danger_question])
    assert harness.events_of("guardrail") == []
    await harness.close()
