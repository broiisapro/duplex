"""A caller who talks over the greeting still hears that they talk to an AI."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from duplex.agent.prompts import (
    DISCLOSURE_TEXT,
    EMERGENCY_TEXT,
    NO_REPLY_TEXT,
    RECORDING_NOTICE,
    fixed_texts,
)
from duplex.agent.session import introduction
from duplex.core.events import ConsentUpdateEvent
from duplex.core.types import Done, TextDelta

IT_IS_AN_AI = "I'm an AI assistant for this fictional clinic."
OPEN = "We are open on Saturday."


async def talk_over_the_greeting(
    make_harness: Callable[..., Any],
    said: list[str],
    *,
    after_ms: int = 0,
    recording: bool = False,
    languages: list[str] | None = None,
) -> Any:
    harness = make_harness(
        transcripts=said,
        scripts=[[TextDelta(OPEN), Done({}, "stop")]] * len(said),
        tts_frame_delay_ms=5.0,
    )
    if languages is not None:
        harness.asr._languages = languages
    await harness.start()
    if recording:
        harness.transport.inject_client_event(
            ConsentUpdateEvent(session_id="test-session", seq=1, recording=True)
        )
    await harness.run_until(lambda: harness.session.state == "speaking", max_steps=20)
    for _ in range(after_ms // 20):
        harness.inject_silence()
        await harness.pump()
    await harness.speak_then_silence(35, 0)
    assert harness.session.bargeins_confirmed == 1
    return harness


def heard(harness: Any) -> list[str]:
    return [event.text for event in harness.events_of("agent.text") if event.played]


async def next_answer(harness: Any, turn: int) -> None:
    await harness.run_until(
        lambda: harness.session.turns_committed == turn and harness.session.state == "listening",
        max_steps=2000,
    )


async def test_the_next_reply_says_it_once(make_harness: Callable[..., Any]) -> None:
    harness = await talk_over_the_greeting(make_harness, ["Are you open?", "And on Friday?"])
    await next_answer(harness, 1)
    assert heard(harness) == [IT_IS_AN_AI, OPEN]
    await harness.speak_then_silence(20, 0)
    await next_answer(harness, 2)
    assert heard(harness) == [IT_IS_AN_AI, OPEN, OPEN]
    await harness.close()


async def test_a_greeting_heard_to_its_end_is_not_repeated(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(
        transcripts=["Are you open?"], scripts=[[TextDelta(OPEN), Done({}, "stop")]]
    )
    await harness.start()
    await harness.run_until(lambda: heard(harness) == [DISCLOSURE_TEXT])
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await next_answer(harness, 1)
    assert heard(harness) == [DISCLOSURE_TEXT, OPEN]
    await harness.close()


async def test_who_heard_that_part_is_not_told_again(make_harness: Callable[..., Any]) -> None:
    """The caller cuts in at the very end, during "How can I help you today?"."""
    harness = make_harness()
    await harness.start()
    await harness.run_until(lambda: heard(harness) == [DISCLOSURE_TEXT])
    greeting_ms = sum(sent.frame.duration_ms for sent in harness.transport.accepted_frames())
    await harness.close()

    harness = await talk_over_the_greeting(
        make_harness, ["Are you open?"], after_ms=int(greeting_ms) - 200
    )
    await next_answer(harness, 1)
    assert heard(harness) == [OPEN]
    await harness.close()


async def test_cut_off_again_it_comes_again(make_harness: Callable[..., Any]) -> None:
    harness = await talk_over_the_greeting(make_harness, ["Hello?", "Are you open?"])
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    await harness.run_until(lambda: harness.session.state == "speaking")
    await harness.speak_then_silence(35, 0)
    await next_answer(harness, 2)
    assert heard(harness) == [IT_IS_AN_AI, OPEN]
    await harness.close()


async def test_it_comes_before_the_recording_notice(make_harness: Callable[..., Any]) -> None:
    harness = await talk_over_the_greeting(make_harness, ["Are you open?"], recording=True)
    await next_answer(harness, 1)
    assert heard(harness) == [IT_IS_AN_AI, RECORDING_NOTICE, OPEN]
    await harness.close()


async def test_an_emergency_text_goes_first(make_harness: Callable[..., Any]) -> None:
    harness = await talk_over_the_greeting(make_harness, ["My father has chest pain!"])
    await harness.run_until(harness.task.done, max_steps=2000)
    assert heard(harness) == [EMERGENCY_TEXT]
    await harness.close()


async def test_it_comes_before_please_say_it_again(make_harness: Callable[..., Any]) -> None:
    harness = await talk_over_the_greeting(make_harness, ["Are you open?"])

    async def broken() -> Any:
        raise RuntimeError("the recogniser failed")

    harness.session._asr_stream.finalize = broken
    await next_answer(harness, 1)
    assert heard(harness) == [IT_IS_AN_AI, NO_REPLY_TEXT]
    await harness.close()


async def test_a_french_caller_hears_it_in_french(make_harness: Callable[..., Any]) -> None:
    harness = await talk_over_the_greeting(
        make_harness, ["Vous ouvrez à quelle heure ?"], languages=["fr"]
    )
    await next_answer(harness, 1)
    assert heard(harness) == ["Je suis une assistante IA pour cette clinique fictive.", OPEN]
    await harness.close()


@pytest.mark.parametrize(
    ("language", "sentence"),
    [("en", IT_IS_AN_AI), ("fr", "Je suis une assistante IA pour cette clinique fictive.")],
)
def test_every_greeting_has_the_sentence(language: str, sentence: str) -> None:
    assert introduction(fixed_texts(language).disclosure) == sentence
