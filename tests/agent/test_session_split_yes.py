"""A yes that the caller says in two parts, with a silent agent turn in between.

"Tuesday at two works." … "Yes, please." can arrive as two turns when the caller
pauses. The agent's turn in between is cut off before it makes a sound, or within
the first tenths of a second, so to the caller it never happened. The yes then still answers the read-back, but only
if everything said since then is, taken together, a clear yes to it.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from agent.test_conversation_booking import (
    BOOK_TUESDAY_AT_TWO,
    TODAY,
    Call,
    Step,
    SteppedModel,
    call,
    confirm_booking,
    find,
    newest,
    propose_at,
    results,
    say,
)
from clinic.app import create_app
from duplex.agent.config import SessionConfig
from duplex.core.cancel import CancelToken
from duplex.core.types import LLMEvent, Message, ToolSpec
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy

ASK = "I'd like an initial assessment next Tuesday at two o'clock."
YES = "Yes, please."
#: Most of "One moment" was heard.
FILLER_HEARD_MS = 400
UP_TO_THE_READ_BACK = BOOK_TUESDAY_AT_TWO[:3]
DONE = say("You're all set for Tuesday at two.")


def stuck(_messages: list[Message]) -> list[LLMEvent]:
    """A model that is still thinking when the caller goes on."""
    raise NotImplementedError


class SlowModel(SteppedModel):
    def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        if self.requests < len(self._steps) and self._steps[self.requests] is stuck:
            self.requests += 1
            return self._never()
        return super().stream(messages, tools, cancel)

    async def _never(self) -> AsyncIterator[LLMEvent]:
        await asyncio.Event().wait()
        yield  # type: ignore[misc]  # pragma: no cover - makes this a generator


async def split_answer(
    make_harness: Callable[..., Any],
    parts: Sequence[str],
    model: Sequence[Step],
    *,
    heard_ms: int = 0,
    wait: timedelta = timedelta(0),
) -> Call:
    """Read back Tuesday at two, then say ``parts`` without waiting for an answer.

    With ``heard_ms`` the agent has spoken for that long when the next part begins.
    It goes on for a little longer, until it notices the caller.
    """
    now = [datetime(2026, 11, 2, 14, tzinfo=UTC)]
    app = create_app(seed=1234, today=TODAY, admin=True, clock=lambda: now[0])
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://clinic"
    ) as http:
        before = {b["booking_id"] for b in (await http.get("/admin/state")).json()["bookings"]}
        harness = make_harness(
            transcripts=[ASK, *parts],
            provider_wrapper=lambda _inner, _clock: SlowModel(model),
            tools=ClinicClient("http://clinic", client=http),
            policy=ToolPolicy(),
            config=SessionConfig(today_iso=TODAY.isoformat(), session_id="split"),
        )
        session = harness.session
        try:
            await harness.start()
            await harness.run_until(lambda: session.state == "listening")
            await harness.speak_then_silence(20, 0)
            await harness.run_until(
                lambda: session.turns_committed == 1 and session.state == "listening",
                max_steps=2000,
            )
            now[0] += wait
            for turn, _part in enumerate(parts, start=2):
                await harness.speak_then_silence(35, 0)
                await harness.run_until(lambda turn=turn: session.turns_committed == turn)
                if turn == len(parts) + 1:
                    await harness.run_until(
                        lambda: session.turn_task is None or session.turn_task.done(),
                        max_steps=2000,
                    )
                elif heard_ms:
                    await harness.run_until(
                        lambda turn=turn: harness.playback.heard_ms(turn) >= heard_ms
                    )
                else:
                    assert session.state == "thinking"
            bookings = (await http.get("/admin/state")).json()["bookings"]
        finally:
            await harness.close()
    return Call(harness, bookings, before)


async def test_a_yes_in_two_parts_books(make_harness: Callable[..., Any]) -> None:
    done = await split_answer(
        make_harness,
        ["Tuesday at two works.", YES],
        [*UP_TO_THE_READ_BACK, stuck, confirm_booking, DONE],
    )
    assert done.held("booked") == ["2026-11-03T14:00"]
    assert done.guardrails == []


async def test_a_yes_in_three_parts_books(make_harness: Callable[..., Any]) -> None:
    done = await split_answer(
        make_harness,
        ["Tuesday at two.", "That works.", YES],
        [*UP_TO_THE_READ_BACK, stuck, stuck, confirm_booking, DONE],
    )
    assert done.held("booked") == ["2026-11-03T14:00"]


@pytest.mark.parametrize(
    "parts",
    [
        ["No, wait.", YES],
        ["No, wait.", "No problem, yes."],  # "no problem" is a yes on its own
        ["No.", "That works.", YES],
        ["Wednesday at two works.", YES],
        ["Tuesday at four thirty works.", YES],
        ["Tuesday at two works.", "Yes, Wednesday."],
        ["Maybe.", YES],
        ["Is that with Dana?", YES],  # a question that got no answer
    ],
    ids=lambda parts: " / ".join(parts),
)
async def test_the_parts_are_judged_as_one_answer(
    make_harness: Callable[..., Any], parts: list[str]
) -> None:
    waits = [stuck] * (len(parts) - 1)
    done = await split_answer(
        make_harness, parts, [*UP_TO_THE_READ_BACK, *waits, confirm_booking, say("One moment.")]
    )
    assert done.guardrails == ["blocked"]
    assert done.held("booked") == []


async def test_a_yes_after_the_filler_does_not_book(make_harness: Callable[..., Any]) -> None:
    """The caller heard "One moment": the yes may answer that."""
    done = await split_answer(
        make_harness,
        ["Tuesday at two works.", YES],
        [*UP_TO_THE_READ_BACK, find("tuesday"), stuck, confirm_booking, say("One moment.")],
        heard_ms=FILLER_HEARD_MS,
    )
    assert done.guardrails == ["blocked"]
    assert done.held("booked") == []


async def test_a_yes_over_the_agents_first_sound_books(make_harness: Callable[..., Any]) -> None:
    """The caller went on by themselves: nobody answers a tenth of a word."""
    done = await split_answer(
        make_harness,
        ["Tuesday at two works.", YES],
        [*UP_TO_THE_READ_BACK, say("Which one shall I book?"), confirm_booking, DONE],
        heard_ms=80,
    )
    assert done.held("booked") == ["2026-11-03T14:00"]
    assert done.guardrails == []


async def test_a_yes_to_words_that_were_heard_answers_those(
    make_harness: Callable[..., Any],
) -> None:
    done = await split_answer(
        make_harness,
        ["Tuesday at two works.", YES],
        [*UP_TO_THE_READ_BACK, say("Anything else today?"), confirm_booking, say("One moment.")],
        heard_ms=FILLER_HEARD_MS,
    )
    assert done.held("booked") == []
    assert done.guardrails == ["blocked"]


async def test_a_no_before_the_agents_first_sound_counts(make_harness: Callable[..., Any]) -> None:
    done = await split_answer(
        make_harness,
        ["No, not Tuesday.", YES],
        [*UP_TO_THE_READ_BACK, say("Which day?"), confirm_booking, say("One moment.")],
        heard_ms=80,
    )
    assert done.held("booked") == []
    assert done.guardrails == ["blocked"]


@pytest.mark.parametrize("heard_ms", [80, FILLER_HEARD_MS])
@pytest.mark.parametrize("which", ["the older proposal", "the newer proposal"])
async def test_a_newer_proposal_in_between_needs_its_own_read_back(
    make_harness: Callable[..., Any], which: str, heard_ms: int
) -> None:
    def confirm(messages: list[Message]) -> list[LLMEvent]:
        ids = [item["proposal_id"] for item in results(messages) if "proposal_id" in item]
        assert len(ids) == 2
        assert newest(messages, "proposal_id") == ids[0]
        chosen = ids[0] if which == "the newer proposal" else ids[1]
        return [call("confirm_booking", proposal_id=chosen)]

    done = await split_answer(
        make_harness,
        ["Tuesday at two works.", YES],
        [*UP_TO_THE_READ_BACK, propose_at("T14:00"), stuck, confirm, say("One moment.")],
        heard_ms=heard_ms,  # proposing is slow, so it always comes with the filler
    )
    assert done.guardrails == ["blocked"]
    assert done.held("booked") == []


async def test_an_expired_proposal_is_not_booked(make_harness: Callable[..., Any]) -> None:
    done = await split_answer(
        make_harness,
        ["Tuesday at two works.", YES],
        [*UP_TO_THE_READ_BACK, stuck, confirm_booking, say("One moment.")],
        wait=timedelta(minutes=6),
    )
    assert "confirm_booking" in done.tools
    assert done.held("booked") == []
