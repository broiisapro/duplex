"""The agent answers in the caller's language, and keeps to it."""

from __future__ import annotations

import copy
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from agent.test_conversation_booking import (
    TODAY,
    SteppedModel,
    clinic,
    confirm_booking,
    find,
    newest,
)
from duplex.agent.config import SessionConfig
from duplex.agent.ports import Multilingual
from duplex.agent.prompts import fixed_texts
from duplex.agent.session import introduction, only_a_french_emergency
from duplex.asr.language import language_of
from duplex.core.cancel import CancelToken
from duplex.core.events import ConsentUpdateEvent
from duplex.core.types import (
    ASREvent,
    AudioFrame,
    Done,
    LLMEvent,
    Message,
    TextDelta,
    ToolCallEvent,
    ToolSpec,
)
from duplex.testing.fakes import FakeASR, FakeASRStream, FakeToolBackend, FakeTTS
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import _EMERGENCY_PHRASES, ToolPolicy
from duplex.tts import voice_for

EN, FR = fixed_texts("en"), fixed_texts("fr")
ENGLISH_VOICE = "bf_emma"  # not the default, so a call that forgets the setting shows
FRENCH_VOICE = voice_for("fr")

#: What the caller says, and the language the recogniser reports for it.
type Line = tuple[str, str | None]


class Recogniser(FakeASR):
    """Finals carry a language."""

    def __init__(self, lines: Sequence[Line], clock: Any) -> None:
        super().__init__([text for text, _language in lines], clock=clock)
        self.languages = [language for _text, language in lines]

    def open(self, session_id: str) -> FakeASRStream:
        languages = self.languages

        class Stream(FakeASRStream):
            async def finalize(self) -> ASREvent:
                final = await super().finalize()
                return replace(final, language=languages[final.turn_id])

        return Stream(self, session_id)


class Voices(FakeTTS):
    """Remembers which voice said what."""

    def __init__(self, clock: Any) -> None:
        super().__init__(clock=clock)
        self.said: list[tuple[str, str]] = []

    def synthesize(self, text: str, voice: str, cancel: CancelToken) -> AsyncIterator[AudioFrame]:
        self.said.append((voice, text))
        assert voice in (ENGLISH_VOICE, FRENCH_VOICE)
        return super().synthesize(text, ENGLISH_VOICE, cancel)  # it knows no French one


class Model:
    """Plays one script per request and remembers the system prompts."""

    name = "model"

    def __init__(self, scripts: Sequence[Sequence[LLMEvent]]) -> None:
        self._scripts = list(scripts)
        self.requests: list[list[Message]] = []

    async def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        script = self._scripts[len(self.requests)]
        self.requests.append(messages)
        for event in script:
            yield event

    def in_french(self) -> list[bool]:
        return ["French" in messages[0].content for messages in self.requests]


def say(text: str) -> list[LLMEvent]:
    return [TextDelta(text), Done({}, "stop")]


async def talk(
    make_harness: Callable[..., Any],
    lines: Sequence[Line],
    scripts: Sequence[Sequence[LLMEvent]] | None = None,
    model: Any = None,
    today: str = "2026-10-20",
    **kwargs: Any,
) -> Any:
    model = model or Model(scripts or [say(f"Answer {n}.") for n in range(1, len(lines) + 1)])
    harness = make_harness(
        provider_wrapper=lambda _inner, _clock: model,
        config=SessionConfig(today_iso=today, session_id="language", voice=ENGLISH_VOICE),
        **kwargs,
    )
    harness.session._asr = Recogniser(lines, harness.clock)
    harness.session._tts = harness.tts = Voices(harness.clock)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    for turn in range(1, len(lines) + 1):
        await harness.speak_then_silence(20, 0)
        await harness.run_until(
            lambda turn=turn: (
                harness.session.turns_committed == turn
                and harness.session.state in ("listening", "ended")
            ),
            max_steps=2000,
        )
    heard = [event.text for event in harness.events_of("agent.text") if event.played]
    assert heard == [text for _voice, text in harness.tts.said]
    return harness


async def test_an_english_call_stays_as_it_was(make_harness: Callable[..., Any]) -> None:
    harness = await talk(make_harness, [("Are you open today?", "en"), ("Thanks.", None)])
    assert harness.tts.said == [
        (ENGLISH_VOICE, EN.disclosure),
        (ENGLISH_VOICE, "Answer 1."),
        (ENGLISH_VOICE, "Answer 2."),
    ]
    assert harness.llm.in_french() == [False, False]
    await harness.close()


async def test_a_french_caller_is_answered_in_french(make_harness: Callable[..., Any]) -> None:
    harness = await talk(make_harness, [("Êtes-vous ouverts aujourd'hui ?", "fr")])
    assert harness.tts.said == [
        (ENGLISH_VOICE, EN.disclosure),
        (FRENCH_VOICE, introduction(FR.disclosure)),
        (FRENCH_VOICE, "Answer 1."),
    ]
    assert harness.llm.in_french() == [True]
    await harness.close()


async def test_a_switch_in_the_middle_keeps_the_conversation(
    make_harness: Callable[..., Any],
) -> None:
    harness = await talk(
        make_harness,
        [("Hello there.", "en"), ("Parlez-vous français ?", "fr"), ("Let's do English.", "en")],
    )
    assert [voice for voice, _text in harness.tts.said[1:]] == [
        ENGLISH_VOICE,
        FRENCH_VOICE,  # says that it's an AI
        FRENCH_VOICE,
        ENGLISH_VOICE,
    ]
    assert harness.llm.in_french() == [False, True, False]
    assert [m.content for m in harness.llm.requests[-1][2:]] == [
        "Hello there.",
        "Answer 1.",
        "Parlez-vous français ?",
        "Answer 2.",
        "Let's do English.",
    ]
    await harness.close()


async def test_words_without_a_language_change_nothing(make_harness: Callable[..., Any]) -> None:
    harness = await talk(make_harness, [("Bonjour, vous êtes là ?", "fr"), ("OK.", None)])
    assert harness.tts.said[-1] == (FRENCH_VOICE, "Answer 2.")
    assert harness.llm.in_french() == [True, True]
    await harness.close()


@pytest.mark.parametrize(
    ("language", "voice"), [("fr-CA", FRENCH_VOICE), ("FR", FRENCH_VOICE), ("de", ENGLISH_VOICE)]
)
async def test_other_ways_to_write_it_and_other_languages(
    make_harness: Callable[..., Any], language: str, voice: str
) -> None:
    harness = await talk(make_harness, [("...", language)])
    assert harness.tts.said[-1] == (voice, "Answer 1.")
    await harness.close()


async def test_every_fixed_sentence_is_french_too(make_harness: Callable[..., Any]) -> None:
    look = ToolCallEvent(id="c1", name="find_slots", args_json='{"service": "x", "day": "monday"}')
    harness = await talk(
        make_harness,
        [("Avez-vous une place lundi ?", "fr"), ("Alors ?", "fr"), ("Réservez.", "fr")],
        [
            [look, Done({}, "tool_calls")],
            [Done({}, "stop")],  # nothing to say after the tool
            say("Votre rendez-vous est confirmé."),
            say("You're booked for Monday."),  # a claim nobody confirmed
        ],
        slow_tools=frozenset({look.name}),
        policy=ToolPolicy(),
    )
    said = [text for voice, text in harness.tts.said if voice == FRENCH_VOICE]
    assert said[:3] == [introduction(FR.disclosure), FR.filler, FR.no_reply]
    assert said[-1] == FR.unconfirmed_claim
    harness.transport.inject_client_event(
        ConsentUpdateEvent(session_id="language", seq=1, recording=True)
    )
    await harness.run_until(lambda: harness.tts.said[-1] == (FRENCH_VOICE, FR.recording_notice))
    english = {EN.filler, EN.no_reply, EN.unconfirmed_claim, EN.recording_notice}
    assert english.isdisjoint(text for _voice, text in harness.tts.said)
    # The filler is the session's own word; the model never sees it.
    assert FR.filler not in repr(harness.llm.requests[1:])
    await harness.close()


async def test_a_french_emergency_is_answered_in_french(make_harness: Callable[..., Any]) -> None:
    harness = await talk(make_harness, [("Mon père a une douleur à la poitrine.", "fr")])
    assert harness.tts.said[-1] == (FRENCH_VOICE, FR.emergency)
    assert harness.llm.requests == []
    await harness.run_until(harness.task.done)
    assert harness.events_of("session.end")[-1].reason == "agent_end_call"
    await harness.close()


@pytest.mark.parametrize(
    "cry",
    [
        "Au secours !",
        "Il respire plus !",
        "J'étouffe !",
        "Crise cardiaque !",
        "Je veux me suicider.",
    ],
)
async def test_a_french_cry_for_help_needs_no_language(
    make_harness: Callable[..., Any], cry: str
) -> None:
    """The recogniser can't name the language of so few words."""
    harness = await talk(make_harness, [(cry, None)])
    assert harness.tts.said[-1] == (FRENCH_VOICE, FR.emergency)
    await harness.close()


async def test_words_that_are_the_same_in_both_languages_change_nothing(
    make_harness: Callable[..., Any],
) -> None:
    for said, language, voice, text in (
        ("Overdose!", None, ENGLISH_VOICE, EN.emergency),
        ("J'étouffe !", "en", ENGLISH_VOICE, EN.emergency),  # the recogniser knows better
    ):
        harness = await talk(make_harness, [(said, language)])
        assert harness.tts.said[-1] == (voice, text)
        await harness.close()
    harness = await talk(make_harness, [("Bonjour, c'est urgent.", "fr"), ("Ambulance !", None)])
    assert harness.tts.said[-1] == (FRENCH_VOICE, FR.emergency)
    await harness.close()


def test_no_english_emergency_counts_as_only_french() -> None:
    data = Path(__file__).parents[1] / "tools" / "data" / "emergencies.txt"
    english = [*data.read_text(encoding="utf-8").splitlines(), *_EMERGENCY_PHRASES]
    wrong = [text for text in english if only_a_french_emergency(text)]
    assert [text for text in wrong if language_of(text) != "fr"] == []  # a few are French


async def test_a_french_hum_does_not_stop_the_agent(make_harness: Callable[..., Any]) -> None:
    long = " ".join(f"Nous avons une place mardi à {hour} heures." for hour in range(9, 17))
    harness = make_harness(transcripts=["Quand puis-je venir ?", "d'accord"], scripts=[say(long)])
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.session.state == "speaking")
    await harness.speak_then_silence(30, 0)
    await harness.run_until(lambda: harness.session.state == "listening", max_steps=2000)
    assert harness.session.bargeins_confirmed == 0
    assert harness.session.false_pauses == 1
    await harness.close()


class SharedClinic(FakeToolBackend):
    """One clinic connection for all calls. Answers in its own language."""

    def __init__(self) -> None:
        super().__init__()
        self.language = "en"
        self.answered: list[tuple[str, str]] = []

    def speaking(self, language: str) -> SharedClinic:
        view = copy.copy(self)
        view.language = language
        return view

    async def call(
        self, name: str, args: dict[str, Any], *, idempotency_key: str | None = None
    ) -> dict[str, Any]:
        self.answered.append((self.language, name))
        return {"ok": True}


async def test_one_french_caller_does_not_change_other_calls(
    make_harness: Callable[..., Any],
) -> None:
    look = ToolCallEvent(id="c1", name="get_services", args_json="{}")
    scripts: list[list[LLMEvent]] = [[look, Done({}, "tool_calls")], say("Voilà.")]
    clinic = SharedClinic()
    for line in (("Quels sont vos services ?", "fr"), ("What do you offer?", "en")):
        harness = await talk(make_harness, [line], scripts, tools=clinic)
        await harness.close()
    assert clinic.answered == [("fr", look.name), ("en", look.name)]


async def test_the_confirmation_rules_follow_the_language(make_harness: Callable[..., Any]) -> None:
    asked: list[str] = []

    class Rules(ToolPolicy):
        def speaking(self, language: str) -> Rules:
            asked.append(language)
            return copy.copy(self)

    lines: list[Line] = [("Bonjour.", "fr"), ("OK.", None), ("Oui.", "fr"), ("English.", "en")]
    harness = await talk(make_harness, lines, policy=Rules())
    assert asked == ["fr", "en"]
    await harness.close()


@pytest.mark.parametrize(
    "ask",
    [
        ("I'd like an initial assessment on Tuesday at two.", "en"),
        ("Je voudrais une première évaluation mardi à 14 h.", "fr"),
    ],
    ids=["asked in English", "asked in French"],
)
@pytest.mark.parametrize(("answer", "booked"), [("Oui, réservez.", True), ("Non.", False)])
async def test_a_booking_is_confirmed_in_french(
    make_harness: Callable[..., Any], ask: Line, answer: str, booked: bool
) -> None:
    """The real clinic and the real rules; only a clear yes books, in any mix."""

    def read_out(messages: list[Message]) -> list[LLMEvent]:
        return [TextDelta(newest(messages, "read_out"))]

    steps = [find("tuesday", time="14:00"), read_out, confirm_booking, read_out]
    async with clinic() as http:
        before = (await http.get("/admin/state")).json()["bookings"]
        shared = ClinicClient("http://clinic", client=http, today=TODAY)
        harness = await talk(
            make_harness,
            [ask, (answer, "fr")],
            model=SteppedModel(steps),
            today=TODAY.isoformat(),
            tools=shared,
            policy=ToolPolicy(),
        )
        after = (await http.get("/admin/state")).json()["bookings"]
        await harness.close()
    starts = [b["slot"]["start"][:16] for b in after if b not in before]
    assert starts == (["2026-11-03T14:00"] if booked else [])
    said = " ".join(text for voice, text in harness.tts.said if voice == FRENCH_VOICE)
    assert ("C'est réservé" in said) is booked
    if ask[1] == "fr":
        assert "le mardi 3 novembre à 14 heures" in said
        assert "Tuesday" not in said
    assert harness.session._tools is not shared
    assert not shared._french  # the next call still starts in English


def test_the_real_parts_can_change_their_language() -> None:
    assert isinstance(ToolPolicy(), Multilingual)
    assert isinstance(ClinicClient("http://clinic"), Multilingual)
