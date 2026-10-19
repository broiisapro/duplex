"""Session-level guardrails: medical and off-domain turns reach the LLM with an event."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from duplex.core.types import Done, TextDelta


async def run_single_turn(make_harness: Callable[..., Any], transcript: str, reply: str) -> Any:
    harness = make_harness(transcripts=[transcript], scripts=[[TextDelta(reply), Done({}, "stop")]])
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(
        lambda: harness.session.turns_committed == 1 and harness.session.state == "listening",
        max_steps=800,
    )
    return harness


async def test_medical_questions_emit_a_guardrail_and_let_the_llm_answer(
    make_harness: Callable[..., Any],
) -> None:
    harness = await run_single_turn(
        make_harness,
        "should I take ibuprofen for my back pain",
        "I can't give medical advice, but I can book you with a practitioner.",
    )
    assert [event.kind for event in harness.events_of("guardrail")] == ["medical"]
    assert len(harness.llm.requests) == 1
    texts = [event.text for event in harness.events_of("agent.text")]
    assert "I can't give medical advice, but I can book you with a practitioner." in " ".join(texts)
    assert not harness.session._end_call_requested
    await harness.close()


async def test_off_domain_questions_emit_a_guardrail_and_let_the_llm_decline(
    make_harness: Callable[..., Any],
) -> None:
    harness = await run_single_turn(
        make_harness,
        "what's the weather like today",
        "I can only help with Harbourview Physio questions.",
    )
    assert [event.kind for event in harness.events_of("guardrail")] == ["off_domain"]
    assert len(harness.llm.requests) == 1
    await harness.close()


async def test_a_clinic_question_emits_no_guardrail(make_harness: Callable[..., Any]) -> None:
    harness = await run_single_turn(
        make_harness,
        "what are your opening hours",
        "We are open Monday to Friday.",
    )
    assert harness.events_of("guardrail") == []
    await harness.close()
