"""LLM persona callers: next utterance from what was heard, replayable in CI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from duplex.core.types import Done, TextDelta
from duplex.llm.recorded import RecordedProvider, RecordingProvider
from duplex.schemas.scenario import Persona
from duplex.testing.fakes import FakeASR, ScriptedProvider
from duplex_eval.driver import TurnContext
from duplex_eval.personas import (
    END_CALL_TOKEN,
    PersonaCaller,
    PersonaHearing,
    build_persona_messages,
    persona_system_prompt,
)

FIXTURE = (
    Path(__file__).resolve().parents[2] / "evals" / "fixtures" / "llm" / "personas_booking.jsonl"
)
SAMPLING: dict[str, Any] = {"temperature": 0.0, "top_p": 0.0, "max_tokens": 256}

PERSONA = Persona(
    goal="Book an initial assessment for next Tuesday afternoon.",
    personality="Friendly but in a hurry; gives short answers.",
)

HEARD = [
    "Hi, you've reached the Harbourview Physio demo line. I'm an AI assistant. How can I help?",
    "Sure, I can book an initial assessment. We have Tuesday at two with Adam.",
    "I have Tuesday at two with Adam. Does that work for you?",
    "Your appointment is confirmed. Anything else?",
]
AGENT_TEXT = [
    "Hi, you've reached the Harbourview Physio demo line. I'm an AI assistant. How can I help?",
    "Sure, I can book an initial assessment. We have Tuesday at two with Adam.",
    "I have Tuesday at two with Adam. Does that work for you?",
    "Your appointment is confirmed. Anything else?",
]
REPLIES = [
    "Hi, I'd like to book an initial assessment for next Tuesday afternoon.",
    "Tuesday at two works for me.",
    "Yes, please confirm it.",
    END_CALL_TOKEN,
]


def contexts() -> list[TurnContext]:
    return [
        TurnContext(index=index, heard_text=heard, agent_text=text, elapsed_s=float(index))
        for index, (heard, text) in enumerate(zip(HEARD, AGENT_TEXT, strict=True))
    ]


def scripts() -> list[list[Any]]:
    return [[TextDelta(text=reply), Done(usage={}, finish_reason="stop")] for reply in REPLIES]


@pytest.fixture(scope="module")
def recorded_fixture(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Record the persona dialogue once, then replay the committed fixture."""
    if FIXTURE.is_file():
        return FIXTURE
    path = tmp_path_factory.mktemp("personas") / "personas_booking.jsonl"
    provider = RecordingProvider(ScriptedProvider(scripts()), path, **SAMPLING)
    persona = PersonaCaller(PERSONA, provider, None, None, hears="text")

    async def record() -> None:
        for context in contexts():
            await persona.next_turn(context)

    import asyncio

    asyncio.run(record())
    return path


async def test_recorded_persona_replays_byte_identical_transcripts(
    recorded_fixture: Path,
) -> None:
    transcripts: list[list[str]] = []
    for _ in range(2):
        provider = RecordedProvider(recorded_fixture, **SAMPLING)
        persona = PersonaCaller(PERSONA, provider, None, None, seed=1234, hears="text")
        outputs: list[str | None] = []
        for context in contexts():
            turn = await persona.next_turn(context)
            outputs.append(turn.text if turn is not None else None)
        transcripts.append(persona.transcript)
        assert outputs == [REPLIES[0], REPLIES[1], REPLIES[2], None]
        assert persona.saw_end
    assert transcripts[0] == transcripts[1] == REPLIES[:3]


async def test_text_mode_uses_agent_text_and_ends_on_end_call() -> None:
    provider = ScriptedProvider(scripts())
    persona = PersonaCaller(PERSONA, provider, None, None, hears="text")
    context = contexts()[0]
    different = TurnContext(
        index=0,
        heard_text="TRANSCRIBED AUDIO THAT IS WRONG",
        agent_text=context.agent_text,
        elapsed_s=0.0,
    )
    turn = await persona.next_turn(different)
    assert turn is not None
    assert turn.text == REPLIES[0]
    assert persona.heard == [context.agent_text]
    # The LLM request contains what the caller heard, not the ASR text.
    request_text = "\n".join(message.content for message in provider.requests[0][0])
    assert "TRANSCRIBED AUDIO THAT IS WRONG" not in request_text
    assert "How can I help" in request_text


async def test_end_call_variants_stop_the_persona() -> None:
    for variant in ("END_CALL", "end call.", '"End call"', "END_CALL."):
        persona = PersonaCaller(
            PERSONA,
            ScriptedProvider([[TextDelta(text=variant), Done(usage={}, finish_reason="stop")]]),
            None,
            None,
            hears="text",
        )
        assert await persona.next_turn(contexts()[0]) is None
        assert persona.saw_end
        assert persona.transcript == []


async def test_the_end_token_after_a_sentence_is_not_said() -> None:
    """The caller says the sentence, hears the answer to it, and hangs up."""

    def persona_saying(text: str) -> PersonaCaller:
        script = [TextDelta(text=text), Done(usage={}, finish_reason="stop")]
        return PersonaCaller(PERSONA, ScriptedProvider([script]), None, None, hears="text")

    persona = persona_saying("Yes, book that. Thank you. END_CALL")
    turn = await persona.next_turn(contexts()[0])
    assert turn is not None
    assert turn.text == "Yes, book that. Thank you."
    # There is no second script: hanging up doesn't ask the model again.
    assert await persona.next_turn(contexts()[1]) is None
    assert persona.transcript == ["Yes, book that. Thank you."]

    persona = persona_saying("Please end call reminders for me.")
    turn = await persona.next_turn(contexts()[0])
    assert turn is not None
    assert turn.text == "Please end call reminders for me."
    assert not persona.saw_end


async def test_audio_mode_needs_asr_and_hearing_transcribes() -> None:
    with pytest.raises(ValueError, match="needs an ASR engine"):
        PersonaCaller(PERSONA, ScriptedProvider([]), None, None, hears="audio")

    asr = FakeASR(["I would like to book an appointment."])
    hearing = PersonaHearing(asr)
    pcm = np.zeros(24000, dtype=np.int16)
    text = await hearing.transcribe(pcm, 24000)
    assert text == "I would like to book an appointment."
    assert asr.opens == ["persona-hearing"]


async def test_hearing_is_what_the_persona_sends_to_the_llm() -> None:
    provider = ScriptedProvider(scripts())
    persona = PersonaCaller(PERSONA, provider, FakeASR(["unused"]), None, hears="audio")
    hearing = persona.hearing()
    assert hearing is not None
    heard = await hearing.transcribe(np.zeros(24000, dtype=np.int16), 24000)
    context = TurnContext(index=0, heard_text=heard, agent_text="ignored text mode", elapsed_s=0)
    await persona.next_turn(context)
    request_text = "\n".join(message.content for message in provider.requests[0][0])
    assert heard in request_text
    assert "ignored text mode" not in request_text


def test_prompt_and_messages_are_deterministic_and_alternate() -> None:
    prompt = persona_system_prompt(PERSONA)
    assert PERSONA.goal in prompt
    assert PERSONA.personality in prompt
    assert END_CALL_TOKEN in prompt
    messages = build_persona_messages(PERSONA, heard=HEARD[:2], said=REPLIES[:1])
    assert [message.role for message in messages] == ["system", "user", "assistant", "user"]
    assert messages[1].content.startswith('The clinic said: "')
    assert messages[2].content == REPLIES[0]


def test_clean_reply_strips_role_prefixes_and_quotes() -> None:
    from duplex_eval.personas import _clean_reply

    assert _clean_reply('Caller: "Tuesday at two."') == "Tuesday at two."
    long = " ".join(["word"] * 60)
    cleaned = _clean_reply(long)
    assert len(cleaned.split()) == 40
    assert cleaned.endswith("word.")
