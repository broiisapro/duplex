"""The session's unconfirmed-claim guard (K35).

A scripted provider that announces a completed booking without calling
``confirm_booking`` must not be heard saying so: the chunk is replaced by the
clarification, a ``guardrail`` event is sent and the history stores what was
spoken. A confirm that really succeeded in the same turn, and a proposal or a
question, are never blocked.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from duplex.agent.claims import UNCONFIRMED_CLAIM_TEXT
from duplex.core.types import Done, TextDelta, ToolCallEvent
from duplex.testing.fakes import FakeToolBackend

CONFIRM_ARGS = json.dumps({"proposal_id": "prop_1"})


async def run_turn(harness: Any) -> None:
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(3, 20)
    await harness.run_until(
        lambda: harness.session.turns_committed == 1 and harness.session.state == "listening",
        max_steps=800,
    )


def guard_kinds(harness: Any) -> list[str]:
    return [event.kind for event in harness.events_of("guardrail")]


def agent_texts(harness: Any) -> list[str]:
    return [event.text for event in harness.events_of("agent.text")]


def history_text(harness: Any) -> str:
    return " ".join(
        message.content
        for message in harness.session.history.messages_for_llm()
        if message.role == "assistant"
    )


async def test_a_hallucinated_confirmation_is_replaced(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(
        transcripts=["book me in for tuesday"],
        scripts=[[TextDelta("You're all booked for Tuesday at two."), Done({}, "stop")]],
    )
    await run_turn(harness)

    texts = agent_texts(harness)
    assert "You're all booked for Tuesday at two." not in texts
    assert UNCONFIRMED_CLAIM_TEXT in texts
    assert "unconfirmed_claim" in guard_kinds(harness)
    assert harness.session.unconfirmed_claims_blocked == 1
    assert UNCONFIRMED_CLAIM_TEXT in history_text(harness)
    assert "You're all booked" not in history_text(harness)
    await harness.close()


async def test_a_confirm_that_succeeded_in_the_turn_unlocks_the_claim(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(
        transcripts=["book me in for tuesday"],
        scripts=[
            [
                ToolCallEvent(id="call-confirm", name="confirm_booking", args_json=CONFIRM_ARGS),
                Done({}, "tool_calls"),
            ],
            [TextDelta("You're all booked for Tuesday at two."), Done({}, "stop")],
        ],
        tools=FakeToolBackend({"confirm_booking": {"ok": True, "booking_id": "bk_1"}}),
    )
    await run_turn(harness)

    texts = agent_texts(harness)
    assert "You're all booked for Tuesday at two." in texts
    assert UNCONFIRMED_CLAIM_TEXT not in texts
    assert "unconfirmed_claim" not in guard_kinds(harness)
    assert harness.session.unconfirmed_claims_blocked == 0
    results = harness.events_of("tool.result")
    assert [event.name for event in results] == ["confirm_booking"]
    assert results[0].ok is True
    await harness.close()


async def test_a_proposal_and_a_readback_are_not_blocked(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(
        transcripts=["tuesday at two please"],
        scripts=[
            [
                TextDelta(
                    "Just to read that back: an Initial Assessment with Dana Whitfield "
                    "on Tuesday, October 20 at 2:00 PM. Shall I book it?"
                ),
                Done({}, "stop"),
            ]
        ],
    )
    await run_turn(harness)

    assert UNCONFIRMED_CLAIM_TEXT not in agent_texts(harness)
    assert "unconfirmed_claim" not in guard_kinds(harness)
    assert harness.session.unconfirmed_claims_blocked == 0
    await harness.close()


async def test_a_failed_confirm_does_not_unlock_the_claim(
    make_harness: Callable[..., Any],
) -> None:
    from duplex.core.types import ToolError

    harness = make_harness(
        transcripts=["book me in for tuesday"],
        scripts=[
            [
                ToolCallEvent(id="call-confirm", name="confirm_booking", args_json=CONFIRM_ARGS),
                Done({}, "tool_calls"),
            ],
            [TextDelta("Your appointment is confirmed for Tuesday."), Done({}, "stop")],
        ],
        tools=FakeToolBackend({"confirm_booking": ToolError("expired", "the proposal expired")}),
    )
    await run_turn(harness)

    assert "Your appointment is confirmed for Tuesday." not in agent_texts(harness)
    assert UNCONFIRMED_CLAIM_TEXT in agent_texts(harness)
    assert "unconfirmed_claim" in guard_kinds(harness)
    await harness.close()


async def test_the_guard_is_per_turn(
    make_harness: Callable[..., Any],
) -> None:
    """A confirm in the previous turn does not authorise the next turn's claim."""
    harness = make_harness(
        transcripts=["book me in", "thanks"],
        scripts=[
            [
                ToolCallEvent(id="call-confirm", name="confirm_booking", args_json=CONFIRM_ARGS),
                Done({}, "tool_calls"),
            ],
            [TextDelta("You're all booked."), Done({}, "stop")],
            [TextDelta("It's cancelled. Anything else?"), Done({}, "stop")],
        ],
        tools=FakeToolBackend({"confirm_booking": {"ok": True, "booking_id": "bk_1"}}),
    )
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(3, 20)
    await harness.run_until(
        lambda: harness.session.turns_committed == 1 and harness.session.state == "listening",
        max_steps=800,
    )
    await harness.speak_then_silence(3, 20)
    await harness.run_until(
        lambda: harness.session.turns_committed == 2 and harness.session.state == "listening",
        max_steps=800,
    )

    assert "You're all booked." in agent_texts(harness)  # turn 1 had the confirm
    assert "It's cancelled. Anything else?" not in agent_texts(harness)  # turn 2 did not
    assert UNCONFIRMED_CLAIM_TEXT in agent_texts(harness)
    assert guard_kinds(harness).count("unconfirmed_claim") == 1
    await harness.close()
