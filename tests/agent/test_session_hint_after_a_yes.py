"""After a yes to a read-back, the model is told to confirm.

A small model sometimes answers "Yes." to a yes and calls nothing, and then
nothing is booked. The real clinic and the real rules decide here.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import pytest

from agent.test_conversation_booking import (
    TODAY,
    Step,
    SteppedModel,
    clinic,
    confirm_booking,
    find,
    read_back,
    say,
)
from duplex.agent.config import SessionConfig
from duplex.agent.speculative import EarlyReply
from duplex.core.cancel import CancelToken
from duplex.core.types import LLMEvent, Message, TextDelta, ToolSpec
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy

ASK = "I need an initial assessment, next Wednesday at one o'clock please."
READ_BACK = [find("wednesday", time="13:00"), read_back("Shall I book it?")]
DONE = "You're all set for Wednesday at one."


class Model(SteppedModel):
    """Keeps every request it gets."""

    def __init__(self, steps: Sequence[Step]) -> None:
        super().__init__(steps)
        self.asked: list[list[Message]] = []

    def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        self.asked.append(list(messages))
        return super().stream(messages, tools, cancel)

    def hinted(self) -> list[bool]:
        """For each request, whether it ends with the hint."""
        return [asked[-1].role == "system" for asked in self.asked]


async def call(
    make_harness: Callable[..., Any],
    said: Sequence[str],
    steps: Sequence[Step],
    *,
    speculative: bool = False,
) -> tuple[Any, list[str]]:
    """Hold the conversation; return the harness and what was booked."""
    model = Model(steps)
    async with clinic() as http:
        before = (await http.get("/admin/state")).json()["bookings"]
        harness = make_harness(
            transcripts=said,
            provider_wrapper=lambda _inner, _clock: model,
            tools=ClinicClient("http://clinic", client=http),
            policy=ToolPolicy(),
            config=SessionConfig(
                today_iso=TODAY.isoformat(), session_id="hint", speculative=speculative
            ),
        )
        await harness.start()
        await harness.run_until(lambda: harness.events_of("agent.text") != [])
        await harness.run_until(lambda: harness.session.state == "listening")
        for turn in range(1, len(said) + 1):
            await harness.speak_then_silence(45, 0)
            await harness.run_until(
                lambda turn=turn: (
                    harness.session.turns_committed == turn and harness.session.state == "listening"
                ),
                max_steps=2000,
            )
        after = (await http.get("/admin/state")).json()["bookings"]
        await harness.close()
    return harness, [b["slot"]["start"][:16] for b in after if b not in before]


async def test_only_the_first_request_after_a_yes_has_it(make_harness: Callable[..., Any]) -> None:
    harness, booked = await call(
        make_harness, [ASK, "Yes, please."], [*READ_BACK, confirm_booking, say(DONE)]
    )
    assert harness.llm.hinted() == [False, False, True, False]
    hint = harness.llm.asked[2][-1].content
    assert "confirm_booking" in hint
    assert "prop_" in hint
    assert booked == ["2026-11-04T13:00"]
    # It's for this one request: neither the next one nor the history has it.
    assert hint not in repr(harness.llm.asked[3])
    assert hint not in repr(harness.session.history.messages_for_llm())


async def test_a_request_after_a_tool_call_has_none(make_harness: Callable[..., Any]) -> None:
    """The proposal is still open here, so only the rule about the first request decides."""
    harness, booked = await call(
        make_harness,
        [ASK, "Yes, please."],
        [*READ_BACK, find("wednesday", time="13:00"), say("One moment.")],
    )
    assert harness.llm.hinted() == [False, False, True, False]
    assert booked == []


async def test_a_model_that_needs_the_hint_books_with_it(make_harness: Callable[..., Any]) -> None:
    def forgetful(messages: list[Message]) -> list[LLMEvent]:
        told = messages[-1].role == "system"
        return confirm_booking(messages) if told else [TextDelta("Yes.")]

    _harness, booked = await call(
        make_harness, [ASK, "One o'clock would be perfect."], [*READ_BACK, forgetful, say(DONE)]
    )
    assert booked == ["2026-11-04T13:00"]


@pytest.mark.parametrize("answer", ["Hmm.", "No.", "Yes, but on Thursday.", "What does it cost?"])
async def test_anything_but_a_clear_yes_gets_none(
    make_harness: Callable[..., Any], answer: str
) -> None:
    harness, booked = await call(make_harness, [ASK, answer], [*READ_BACK, say("All right.")])
    assert harness.llm.hinted() == [False, False, False]
    assert booked == []


async def test_a_yes_to_nothing_gets_none(make_harness: Callable[..., Any]) -> None:
    harness, _booked = await call(make_harness, ["Yes, please."], [say("What can I do for you?")])
    assert harness.llm.hinted() == [False]


async def test_a_booked_appointment_is_not_asked_for_again(
    make_harness: Callable[..., Any],
) -> None:
    harness, booked = await call(
        make_harness,
        [ASK, "Yes, please.", "Yes, thank you."],
        [*READ_BACK, confirm_booking, say(DONE), say("You're welcome.")],
    )
    assert harness.llm.hinted() == [False, False, True, False, False]
    assert len(booked) == 1


async def test_an_early_reply_has_it_too(
    make_harness: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    used: list[str] = []
    events = EarlyReply.events

    def watched(early: EarlyReply) -> AsyncIterator[LLMEvent]:
        used.append(early.text)
        return events(early)

    monkeypatch.setattr(EarlyReply, "events", watched)
    harness, booked = await call(
        make_harness,
        [ASK, "Yes, please."],
        [*READ_BACK, confirm_booking, say(DONE)],
        speculative=True,
    )
    assert used == [ASK, "Yes, please."]
    assert harness.llm.hinted() == [False, False, True, False]
    assert booked == ["2026-11-04T13:00"]


async def test_an_early_reply_counts_only_with_the_same_hint() -> None:
    history = [Message(role="system", content="Be brief.")]
    yes = Message(role="user", content="Yes, please.")
    hint = Message(role="system", content="Confirm prop_1 now.")
    other = Message(role="system", content="Confirm prop_2 now.")
    early = EarlyReply(Model([say(DONE)]), history, "yes please", [], hint=[hint])
    assert early.answers([*history, yes, hint])
    assert not early.answers([*history, yes])
    assert not early.answers([*history, yes, other])
    assert not early.answers(history)
    early.task.cancel()
