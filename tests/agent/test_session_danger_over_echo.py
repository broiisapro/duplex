"""Answers over "Is anyone in danger right now?" while the agent's echo gets through."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from agent.test_session_past_emergency import EN, FR, HELP, PAST, heard
from duplex.agent.config import SessionConfig
from duplex.core.types import Done, TextDelta

PAST_FR = "J'ai eu un AVC l'an dernier et j'ai besoin de physio."


async def over_the_question(
    make_harness: Callable[..., Any], first: str, answer: str, language: str
) -> Any:
    harness = make_harness(
        config=SessionConfig(today_iso="2026-10-20", session_id="test-session", server_aec=True),
        transcripts=[first, answer],
        scripts=[[TextDelta(HELP), Done({}, "stop")]] * 2,
        tts_frame_delay_ms=5.0,
    )
    harness.asr._languages = [language, language]
    await harness.start()
    await harness.run_until(lambda: harness.events_of("agent.text") != [])
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.session._danger_task is not None)
    await harness.run_until(lambda: harness.session.state == "speaking")
    harness.session._needs_words = True
    await harness.speak_then_silence(20, 40)
    return harness


@pytest.mark.parametrize(
    ("first", "answer", "language"),
    [
        (PAST, "Yes.", "en"),
        (PAST, "Help!", "en"),
        (PAST, "Mm-hm.", "en"),
        (PAST_FR, "Oui.", "fr"),
        (PAST_FR, "Mon mari est en danger en ce moment.", "fr"),
    ],
)
async def test_a_yes_counts_at_once(
    make_harness: Callable[..., Any], first: str, answer: str, language: str
) -> None:
    harness = await over_the_question(make_harness, first, answer, language)
    assert harness.session.turns_committed == 2
    await harness.run_until(harness.task.done, max_steps=1000)
    assert heard(harness)[-1] == (FR if language == "fr" else EN).emergency


async def test_a_no_goes_on(make_harness: Callable[..., Any]) -> None:
    harness = await over_the_question(make_harness, PAST, "No.", "en")
    await harness.run_until(lambda: " ".join(heard(harness)).endswith(HELP))
    assert harness.events_of("guardrail") == []
    await harness.close()


async def test_the_questions_own_echo_is_no_answer(make_harness: Callable[..., Any]) -> None:
    harness = await over_the_question(make_harness, PAST, "is anyone in danger right", "en")
    await harness.run_until(lambda: heard(harness) == [EN.danger_question])
    assert harness.session.turns_committed == 1
    assert harness.session._danger_task is not None
    await harness.close()
