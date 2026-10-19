"""FR-1.16-FR-1.18 in the session: tools, the policy gate and guardrails."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from datetime import date
from typing import Any

import httpx

from clinic.app import create_app
from duplex.core.cancel import CancelToken
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolCallEvent, ToolSpec
from duplex.testing.fakes import FakeToolBackend
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy
from duplex.tools.registry import SLOW_TOOLS


class BookingFlowProvider:
    """A deterministic stand-in for the model's booking conversation.

    Each ``stream`` call is one LLM turn. The provider reads the tool results
    out of the message history (the way a real model would) so it can propose
    the slot the clinic returned and confirm the proposal id the session's own
    propose call produced.
    """

    name = "booking-flow"

    def __init__(self) -> None:
        self.calls: list[list[Message]] = []
        self.confirmed_booking_id: str | None = None

    def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        self.calls.append(list(messages))
        return self._events(len(self.calls), messages)

    async def _events(self, call_index: int, messages: list[Message]) -> AsyncIterator[LLMEvent]:
        if call_index == 1:
            yield ToolCallEvent(
                id="call-find",
                name="find_slots",
                args_json=json.dumps({"service": "initial_assessment", "day": "tuesday"}),
            )
            yield Done({}, "tool_calls")
        elif call_index == 2:
            slots = _last_tool_json(messages).get("slots", [])
            slot_id = slots[0]["id"]
            yield TextDelta("I have a Tuesday slot for you. Let me hold it.")
            yield ToolCallEvent(
                id="call-propose",
                name="propose_booking",
                args_json=json.dumps({"service": "initial_assessment", "slot_id": slot_id}),
            )
            yield Done({}, "tool_calls")
        elif call_index == 3:
            summary = _last_tool_json(messages)["summary"]
            yield TextDelta(f"Just to read that back: {summary}. Shall I book it?")
            yield Done({}, "stop")
        elif call_index == 4:
            proposal_id = _find_proposal_id(messages)
            yield ToolCallEvent(
                id="call-confirm",
                name="confirm_booking",
                args_json=json.dumps({"proposal_id": proposal_id}),
            )
            yield Done({}, "tool_calls")
        elif call_index == 5:
            self.confirmed_booking_id = _last_tool_json(messages).get("booking_id")
            yield TextDelta("You're all set. Anything else?")
            yield Done({}, "stop")
        else:
            yield Done({}, "stop")


def _last_tool_json(messages: list[Message]) -> dict[str, Any]:
    for message in reversed(messages):
        if message.role == "tool":
            try:
                parsed = json.loads(message.content)
            except ValueError:
                return {}
            return parsed if isinstance(parsed, dict) else {}
    return {}


def _find_proposal_id(messages: list[Message]) -> str:
    for message in reversed(messages):
        if message.role != "tool":
            continue
        try:
            parsed = json.loads(message.content)
        except ValueError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("proposal_id"), str):
            return str(parsed["proposal_id"])
    raise AssertionError("the proposal id never reached the history")


class SlowTool:
    """A slow tool backend that records how much audio played before the call."""

    def __init__(self, clock: Any, transport: Any) -> None:
        self._transport = transport
        self._clock = clock
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.frames_before_call = 0

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, args))
        await self._clock.sleep(0.06)
        self.frames_before_call = len(self._transport.accepted_frames())
        await self._clock.sleep(0.44)
        return {"answer": "We are open Monday to Friday."}


async def test_propose_readback_yes_confirm_books_a_slot(
    make_harness: Callable[..., Any],
) -> None:
    app = create_app(seed=1234, today=date(2026, 10, 20))
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://clinic")
    client = ClinicClient("http://clinic", client=http)
    harness = make_harness(
        transcripts=[
            "I'd like an initial assessment on Tuesday afternoon.",
            "Yes, please book it.",
        ],
        scripts=[],
        provider_wrapper=lambda inner, clock: BookingFlowProvider(),
        tools=client,
        policy=ToolPolicy(),
    )
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")

    await harness.speak_then_silence(20, 0)
    await harness.run_until(
        lambda: harness.session.turns_committed == 1 and harness.session.state == "listening",
        max_steps=2000,
    )
    await harness.speak_then_silence(20, 0)
    await harness.run_until(
        lambda: harness.session.turns_committed == 2 and harness.session.state == "listening",
        max_steps=2000,
    )

    flow = harness.llm
    assert isinstance(flow, BookingFlowProvider)
    assert flow.confirmed_booking_id is not None
    booking = await http.get(f"/bookings/{flow.confirmed_booking_id}")
    assert booking.status_code == 200
    assert booking.json()["service"]["id"] == "initial_assessment"
    guards = harness.events_of("guardrail")
    assert guards == []
    calls = harness.events_of("tool.call")
    assert [event.name for event in calls] == [
        "find_slots",
        "propose_booking",
        "confirm_booking",
    ]
    assert all(event.args_masked for event in calls)
    await harness.close()
    await http.aclose()


async def test_an_immediate_confirm_is_blocked_by_the_policy(
    make_harness: Callable[..., Any],
) -> None:
    from duplex.tools.policy import ToolPolicy

    scripts = [
        [
            ToolCallEvent(
                id="call-x",
                name="confirm_booking",
                args_json=json.dumps({"proposal_id": "prop_missing"}),
            ),
            Done({}, "tool_calls"),
        ],
        [TextDelta("I could not confirm that; let us book it first."), Done({}, "stop")],
    ]
    harness = make_harness(transcripts=["book me in"], scripts=scripts, policy=ToolPolicy())
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(
        lambda: harness.session.turns_committed == 1 and harness.session.state == "listening",
        max_steps=800,
    )

    guards = harness.events_of("guardrail")
    assert [event.kind for event in guards] == ["blocked"]
    assert harness.tools.calls == []  # the blocked call never reached the backend
    assert len(harness.llm.requests) == 2  # the LLM continued after the tool error
    assert any(
        "prop_missing" in message.content for message in harness.session.history.messages_for_llm()
    )
    await harness.close()


async def test_filler_is_spoken_before_a_slow_tool(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(
        transcripts=["what are your hours"],
        scripts=[
            [
                ToolCallEvent(
                    id="call-faq", name="clinic_faq", args_json=json.dumps({"q": "hours"})
                ),
                Done({}, "tool_calls"),
            ],
            [TextDelta("We are open Monday to Friday."), Done({}, "stop")],
        ],
        tools_factory=SlowTool,
        policy=ToolPolicy(),
        slow_tools=SLOW_TOOLS,
    )
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(
        lambda: harness.session.turns_committed == 1 and harness.session.state == "listening",
        max_steps=800,
    )
    slow = harness.tools
    assert isinstance(slow, SlowTool)
    assert slow.frames_before_call > 0  # filler audio was already playing
    texts = [event.text for event in harness.events_of("agent.text")]
    assert "One moment, let me check." in texts
    assert texts.index("One moment, let me check.") < len(texts) - 1
    results = harness.events_of("tool.result")
    assert [event.ok for event in results] == [True]
    await harness.close()


async def test_tool_args_are_masked_in_events(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(
        transcripts=["my number is 613 555 0142"],
        scripts=[
            [
                ToolCallEvent(
                    id="call-pii",
                    name="propose_booking",
                    args_json=json.dumps(
                        {
                            "service": "initial_assessment",
                            "slot_id": "slot_dana_20261020_1400",
                            "phone": "613-555-0142",
                        }
                    ),
                ),
                Done({}, "tool_calls"),
            ],
            [TextDelta("Thanks, I have that."), Done({}, "stop")],
        ],
        tools=FakeToolBackend(
            {"propose_booking": {"proposal_id": "prop_1", "summary": "a booking"}}
        ),
        policy=ToolPolicy(),
    )
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(
        lambda: harness.session.turns_committed == 1 and harness.session.state == "listening",
        max_steps=800,
    )
    calls = harness.events_of("tool.call")
    masked = calls[0].args_masked
    assert masked["phone"] == "***-***-0142"
    assert masked["slot_id"] == "slot_dana_20261020_1400"  # an id, not a phone
    assert masked["service"] == "initial_assessment"
    await harness.close()


async def test_emergency_speaks_the_script_and_ends_without_the_llm(
    make_harness: Callable[..., Any],
) -> None:
    from duplex.agent.prompts import EMERGENCY_TEXT

    harness = make_harness(transcripts=["I'm having chest pain right now."], scripts=[])
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.task.done(), max_steps=1200)

    assert harness.llm.requests == []
    guards = harness.events_of("guardrail")
    assert [event.kind for event in guards] == ["emergency"]
    texts = [event.text for event in harness.events_of("agent.text")]
    assert EMERGENCY_TEXT in texts
    ends = harness.events_of("session.end")
    assert [event.reason for event in ends] == ["agent_end_call"]


async def test_end_call_finishes_the_utterance_and_ends_the_session(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(
        transcripts=["that's all, thanks"],
        scripts=[
            [
                TextDelta("You're welcome. Goodbye."),
                ToolCallEvent(id="call-end", name="end_call", args_json="{}"),
                Done({}, "tool_calls"),
            ]
        ],
    )
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(lambda: harness.task.done(), max_steps=1200)

    texts = [event.text for event in harness.events_of("agent.text")]
    assert "You're welcome. Goodbye." in texts
    assert all(event.played for event in harness.events_of("agent.text"))
    ends = harness.events_of("session.end")
    assert [event.reason for event in ends] == ["agent_end_call"]
    results = harness.events_of("tool.result")
    assert [event.name for event in results] == ["end_call"]
    assert not harness.session._end_call_requested or harness.task.done()


async def test_a_tool_error_is_reported_and_the_llm_continues(
    make_harness: Callable[..., Any],
) -> None:
    from duplex.core.types import ToolError
    from duplex.testing.fakes import FakeToolBackend

    tools = FakeToolBackend({"clinic_faq": ToolError("faq_unavailable", "try later")})
    harness = make_harness(
        transcripts=["what are your hours"],
        scripts=[
            [
                ToolCallEvent(id="call-1", name="clinic_faq", args_json=json.dumps({"q": "hours"})),
                Done({}, "tool_calls"),
            ],
            [TextDelta("I could not look that up right now."), Done({}, "stop")],
        ],
        tools=tools,
    )
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    await harness.run_until(
        lambda: harness.session.turns_committed == 1 and harness.session.state == "listening",
        max_steps=800,
    )
    results = harness.events_of("tool.result")
    assert [event.ok for event in results] == [False]
    assert len(harness.llm.requests) == 2
    await harness.close()


async def test_slow_tools_default_is_everything_but_end_call() -> None:
    assert "end_call" not in SLOW_TOOLS
    assert {"find_slots", "propose_booking", "confirm_booking"} <= SLOW_TOOLS
