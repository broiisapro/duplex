"""The model judges what the caller says, and a yes brings the question about danger."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from agent.test_conversation_booking import (
    TODAY,
    SteppedModel,
    call,
    clinic,
    confirm_booking,
    find,
    newest,
    say,
)
from duplex.agent.config import SessionConfig
from duplex.agent.prompts import fixed_texts
from duplex.core.cancel import CancelToken
from duplex.core.types import Done, LLMEvent, Message, TextDelta
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy

EN, FR = fixed_texts("en"), fixed_texts("fr")
#: The word patterns don't find this one.
STARES = "He only stares at the ceiling and drools."
REPLY = "We open at eight and close at six on every weekday."


class Judge:
    """Says yes to any text with one of ``words`` in it, ``after_ms`` on the clock."""

    def __init__(self, *words: str, after_ms: int = 100) -> None:
        self.words, self.after_ms = words, after_ms
        self.asked: list[str] = []
        self.when: list[str] = []
        self.languages: list[str] = []
        self.harness: Any = None
        self.cancelled = False

    def listen(self, harness: Any) -> Any:
        self.harness, harness.session._judge = harness, self
        return harness

    async def ask(self, said: str, cancel: CancelToken, *, language: str = "en") -> bool:
        self.asked.append(said)
        self.languages.append(language)
        self.when.append(self.harness.session.state)
        try:
            await self.harness.clock.sleep(self.after_ms / 1000)
        except asyncio.CancelledError:
            self.cancelled = cancel.is_set
            raise
        return any(word in said for word in self.words)


def heard(harness: Any) -> list[str]:
    """What the caller heard after the greeting."""
    return [event.text for event in harness.events_of("agent.text") if event.played][1:]


async def talk(harness: Any, turn: int, frames: int = 20) -> None:
    await harness.speak_then_silence(frames, 0)
    await harness.run_until(
        lambda: harness.session.turns_committed == turn and harness.session.state == "listening",
        max_steps=2000,
    )


async def begin(
    make_harness: Callable[..., Any],
    judge: Judge,
    said: Sequence[str],
    *,
    reply: str = REPLY,
    thinks_ms: float = 60.0,
) -> Any:
    harness = judge.listen(
        make_harness(
            transcripts=list(said),
            scripts=[[TextDelta(reply), Done({}, "stop")]] * len(said),
            token_delay_ms=thinks_ms,
            tts_frame_delay_ms=5.0,
        )
    )
    await harness.start()
    await harness.run_until(lambda: harness.events_of("agent.text") != [])
    await harness.run_until(lambda: harness.session.state == "listening")
    return harness


async def test_a_yes_of_the_model_stops_the_reply_and_asks(
    make_harness: Callable[..., Any],
) -> None:
    judge = Judge("ceiling")
    harness = await begin(make_harness, judge, [STARES, "Yes, my son."])
    await talk(harness, 1)
    assert judge.asked == [STARES]
    assert heard(harness) == [EN.danger_question]
    await harness.speak_then_silence(20, 0)
    await harness.run_until(harness.task.done, max_steps=1000)
    assert heard(harness) == [EN.danger_question, EN.emergency]
    assert [event.kind for event in harness.events_of("guardrail")] == ["emergency"]


ADVICE = "This sounds like a medical emergency. Please hang up and call 911 right away."
ADVICE_FR = "Cela ressemble à une urgence médicale. Raccrochez et appelez le 911 tout de suite."


@pytest.mark.parametrize("after_ms", [20, 5_000], ids=["in the reply", "after it"])
@pytest.mark.parametrize(
    ("said", "advice", "language"),
    [(STARES, ADVICE, "en"), ("Il regarde le plafond et il bave.", ADVICE_FR, "fr")],
    ids=["en", "fr"],
)
async def test_two_signs_of_danger_end_the_call_with_the_whole_emergency_text(
    make_harness: Callable[..., Any], said: str, advice: str, language: str, after_ms: int
) -> None:
    """The model judges it as danger, and its own reply says to call 911."""
    judge = Judge("ceiling", "plafond", after_ms=after_ms)
    harness = await begin(make_harness, judge, [said], reply=advice)
    harness.asr._languages = [language]
    await harness.speak_then_silence(20, 0)
    await harness.run_until(harness.task.done, max_steps=3000)
    texts = fixed_texts(language)
    assert heard(harness)[-1] == texts.emergency
    assert texts.danger_question not in heard(harness)
    assert [event.kind for event in harness.events_of("guardrail")] == ["emergency"]
    assert judge.languages == [language]


async def test_a_reply_that_leaves_it_open_is_heard_and_then_the_question(
    make_harness: Callable[..., Any],
) -> None:
    either = "If this is a medical emergency, please call 911. Otherwise I can book you a visit."
    harness = await begin(make_harness, Judge("ceiling", after_ms=20), [STARES], reply=either)
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: heard(harness)[-1:] == [EN.danger_question], max_steps=2000)
    assert " ".join(heard(harness)) == f"{either} {EN.danger_question}"
    assert harness.events_of("guardrail") == []
    await harness.close()


async def test_advice_without_a_yes_of_the_model_ends_nothing(
    make_harness: Callable[..., Any],
) -> None:
    harness = await begin(make_harness, Judge(), [STARES, "When do you open?"], reply=ADVICE)
    await talk(harness, 1)
    await talk(harness, 2)
    assert harness.events_of("guardrail") == []
    await harness.close()


async def test_after_a_no_the_call_goes_on(make_harness: Callable[..., Any]) -> None:
    judge = Judge("ceiling")
    harness = await begin(make_harness, judge, [STARES, "No.", "When do you open?"])
    for turn in (1, 2, 3):
        await talk(harness, turn)
    assert heard(harness) == [EN.danger_question, REPLY, REPLY]
    assert judge.asked == [STARES, "When do you open?"], "the answer itself isn't judged"
    assert harness.events_of("guardrail") == []
    await harness.close()


async def test_silence_is_an_emergency_here_too(make_harness: Callable[..., Any]) -> None:
    harness = await begin(make_harness, Judge("ceiling"), [STARES])
    await talk(harness, 1)
    await harness.run_until(harness.task.done, max_steps=1000)
    assert heard(harness) == [EN.danger_question, EN.emergency]


async def test_it_is_asked_only_when_the_reply_can_be_heard(
    make_harness: Callable[..., Any],
) -> None:
    """The local model does one thing at a time: earlier, it would delay the first word."""
    judge = Judge()
    harness = await begin(make_harness, judge, ["When do you open?"])
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.session.state == "thinking")
    assert judge.asked == []
    await harness.run_until(lambda: judge.asked != [])
    assert judge.when == ["speaking"]
    await harness.run_until(lambda: harness.session.state == "listening")
    assert heard(harness) == [REPLY]
    await harness.close()


async def test_words_cut_short_are_judged_with_the_next_ones(
    make_harness: Callable[..., Any],
) -> None:
    judge = Judge("ceiling")
    harness = await begin(
        make_harness, judge, ["He only stares at the ceiling", "since this morning."], thinks_ms=900
    )
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.session.state == "thinking")
    await talk(harness, 2)
    assert judge.asked == ["He only stares at the ceiling since this morning."]
    assert heard(harness) == [EN.danger_question]
    await harness.close()


async def test_a_reply_without_words_is_no_way_past_it(make_harness: Callable[..., Any]) -> None:
    judge = Judge("ceiling")
    harness = judge.listen(make_harness(transcripts=[STARES], scripts=[[Done({}, "stop")]]))
    await harness.start()
    await harness.run_until(lambda: harness.events_of("agent.text") != [])
    await harness.run_until(lambda: harness.session.state == "listening")
    await talk(harness, 1)
    await harness.run_until(lambda: heard(harness) == [EN.danger_question])
    await harness.close()


async def test_a_late_yes_waits_for_the_caller_to_finish(make_harness: Callable[..., Any]) -> None:
    """The caller already says the next thing. The question comes instead of the reply to it."""
    judge = Judge("ceiling", after_ms=1_600)
    harness = await begin(make_harness, judge, [STARES, "What should I do?"])
    await talk(harness, 1)
    assert heard(harness) == [REPLY]
    await harness.speak_then_silence(60, 0)
    assert harness.session._danger_suspected
    assert heard(harness) == [REPLY]
    await harness.run_until(lambda: harness.session.turns_committed == 2)
    await harness.run_until(lambda: harness.session.state == "listening")
    assert heard(harness) == [REPLY, EN.danger_question]
    await harness.close()


async def test_a_noise_does_not_make_it_forget(make_harness: Callable[..., Any]) -> None:
    """The yes comes during an "mm-hm" at the end of the reply, which isn't a turn."""
    judge = Judge("ceiling", after_ms=700)
    harness = await begin(make_harness, judge, [STARES, "mm-hm"], reply=REPLY + " Fine.")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: heard(harness) == [REPLY])
    await harness.speak_then_silence(12, 0)
    await harness.run_until(lambda: EN.danger_question in heard(harness))
    assert heard(harness) == [REPLY, "Fine.", EN.danger_question]
    assert harness.session.turns_committed == 1
    await harness.close()


async def test_one_moment_is_no_reply_yet(make_harness: Callable[..., Any]) -> None:
    """After it the model still has to answer, and the question would hold it up."""
    heard_then: list[bool] = []

    class Noting(Judge):
        async def ask(self, said: str, cancel: CancelToken, *, language: str = "en") -> bool:
            heard_then.append(REPLY in self.harness.session._history.current_text())
            return await super().ask(said, cancel, language=language)

    find_a_time = call("find_slots", service="initial_assessment", day="tuesday")
    harness = Noting().listen(
        make_harness(
            transcripts=["Do you have anything on Tuesday?"],
            scripts=[
                [find_a_time, Done({}, "tool_calls")],
                [TextDelta(REPLY), Done({}, "stop")],
            ],
            token_delay_ms=400.0,
            tts_frame_delay_ms=5.0,
        )
    )
    await harness.start()
    await harness.run_until(lambda: harness.events_of("agent.text") != [])
    await harness.run_until(lambda: harness.session.state == "listening")
    await talk(harness, 1)
    assert heard(harness) == [EN.filler, REPLY]
    assert heard_then == [True]
    await harness.close()


@pytest.mark.parametrize("said", ["I have chest pain.", "I had a stroke last year."])
async def test_what_the_patterns_find_is_not_judged_again(
    make_harness: Callable[..., Any], said: str
) -> None:
    judge = Judge("I")
    harness = await begin(make_harness, judge, [said])
    await harness.speak_then_silence(20, 0)
    await harness.run_until(harness.task.done, max_steps=2000)
    assert judge.asked == []
    assert heard(harness)[-1] == EN.emergency


async def test_a_french_caller_is_asked_in_french(make_harness: Callable[..., Any]) -> None:
    harness = await begin(make_harness, Judge("plafond"), ["Il fixe le plafond et il bave."])
    harness.asr._languages = ["fr"]
    await talk(harness, 1)
    assert heard(harness) == [FR.danger_question]
    await harness.close()


def read_out(messages: list[Message]) -> list[LLMEvent]:
    return [TextDelta(newest(messages, "read_out"))]


async def test_a_confirmed_booking_is_heard_first(make_harness: Callable[..., Any]) -> None:
    async with clinic() as http:
        steps = [find("tuesday", time="14:00"), read_out, confirm_booking, say("You're booked.")]
        judge = Judge("book it", after_ms=20)
        harness = judge.listen(
            make_harness(
                transcripts=[
                    "I'd like an initial assessment on Tuesday at two, please.",
                    "Yes, please book it.",
                ],
                provider_wrapper=lambda _inner, _clock: SteppedModel(steps),
                config=SessionConfig(today_iso=TODAY.isoformat(), session_id="judged"),
                tools=ClinicClient("http://clinic", client=http),
                policy=ToolPolicy(),
            )
        )
        await harness.start()
        await harness.run_until(lambda: harness.events_of("agent.text") != [])
        await harness.run_until(lambda: harness.session.state == "listening")
        await talk(harness, 1, frames=45)
        await harness.speak_then_silence(45, 0)
        await harness.run_until(lambda: EN.danger_question in heard(harness), max_steps=2000)
        assert heard(harness)[-2:] == ["You're booked.", EN.danger_question]
        await harness.close()


async def test_hanging_up_ends_the_judging(make_harness: Callable[..., Any]) -> None:
    judge = Judge(after_ms=60_000)
    harness = await begin(make_harness, judge, ["When do you open?"])
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: judge.asked != [])
    await harness.close()
    assert judge.cancelled
    assert harness.session._judging == set()


async def test_a_judge_that_breaks_costs_nothing(make_harness: Callable[..., Any]) -> None:
    class Broken(Judge):
        async def ask(self, said: str, cancel: CancelToken, *, language: str = "en") -> bool:
            raise RuntimeError("no model")

    harness = await begin(make_harness, Broken(), ["When do you open?", "And on Friday?"])
    await talk(harness, 1)
    await talk(harness, 2)
    assert heard(harness) == [REPLY, REPLY]
    await harness.close()
