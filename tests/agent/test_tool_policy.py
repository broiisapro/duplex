"""PRD section 12 named test: the confirmation gate (FR-1.17).

A ``ScriptedProvider`` drives the exact tool calls a session would execute
against a live in-process clinic; the policy is consulted between the call and
the backend, exactly as the session core does. A booking without an explicitly
heard read-back and a clear yes must be impossible.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import httpx

from clinic.app import create_app
from duplex.core.cancel import CancelToken
from duplex.core.types import Done, ToolCallEvent
from duplex.testing.fakes import ScriptedProvider
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import PolicyDecision, ToolPolicy, TurnContext
from duplex.tools.registry import tool_specs

SUMMARY_1 = "an Initial Assessment with Dana Whitfield on Tuesday, October 20 at 2:00 PM"


def _tool_call(name: str, args: dict[str, Any]) -> ToolCallEvent:
    return ToolCallEvent(id=f"c_{name}", name=name, args_json=json.dumps(args))


async def _run_tools(
    calls: list[ToolCallEvent],
    ctx: TurnContext,
    policy: ToolPolicy,
    client: ClinicClient,
) -> tuple[list[PolicyDecision], list[dict[str, Any]]]:
    """Stream scripted tool calls through the policy and the clinic, like a session."""
    provider = ScriptedProvider([[*calls, Done(usage={}, finish_reason="stop")]])
    blocked: list[PolicyDecision] = []
    results: list[dict[str, Any]] = []
    async for event in provider.stream([], tool_specs(), CancelToken()):
        if not isinstance(event, ToolCallEvent):
            continue
        args = json.loads(event.args_json)
        decision = policy.check(event.name, args, ctx)
        if not decision.allowed:
            blocked.append(decision)
            continue
        result = await client.call(event.name, args)
        policy.observe(event.name, args, result)
        results.append(result)
    return blocked, results


async def _booking_count(http: httpx.AsyncClient) -> int:
    state = (await http.get("/admin/state")).json()
    return int(state["counts"]["bookings"])


async def test_confirm_requires_readback_and_affirmative() -> None:
    app = create_app(seed=1234, today=date(2026, 10, 18), admin=True)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://clinic.test") as http:
        client = ClinicClient("http://clinic.test", client=http)
        policy = ToolPolicy()
        baseline = await _booking_count(http)

        slots = (await client.call("find_slots", {"service": "follow_up", "day": "tuesday"}))[
            "slots"
        ]
        assert slots
        slot_id = slots[0]["id"]

        # A real proposal, exactly as the LLM would request it.
        _, proposals = await _run_tools(
            [_tool_call("propose_booking", {"service": "follow_up", "slot_id": slot_id})],
            TurnContext(previous_agent_text_played="", last_user_text="I'll take it"),
            policy,
            client,
        )
        proposal_id = proposals[0]["proposal_id"]
        summary = proposals[0]["summary"]
        assert summary

        # 1. The LLM tries to confirm immediately, before the caller heard anything.
        blocked, results = await _run_tools(
            [_tool_call("confirm_booking", {"proposal_id": proposal_id})],
            TurnContext(previous_agent_text_played="", last_user_text="yes, book it"),
            policy,
            client,
        )
        assert [decision.code for decision in blocked] == ["no_readback"]
        assert results == []
        assert await _booking_count(http) == baseline

        # 2. The read-back was heard, but the caller did not clearly say yes.
        blocked, results = await _run_tools(
            [_tool_call("confirm_booking", {"proposal_id": proposal_id})],
            TurnContext(
                previous_agent_text_played=f"Just to confirm: {summary}. Shall I book it?",
                last_user_text="maybe, I think so",
            ),
            policy,
            client,
        )
        assert [decision.code for decision in blocked] == ["not_affirmative"]
        assert results == []
        assert await _booking_count(http) == baseline

        # 3. An unknown proposal id cannot be confirmed even with a clear yes.
        blocked, results = await _run_tools(
            [_tool_call("confirm_booking", {"proposal_id": "prop_not_ours"})],
            TurnContext(
                previous_agent_text_played=f"Just to confirm: {summary}. Shall I book it?",
                last_user_text="yes, book it",
            ),
            policy,
            client,
        )
        assert [decision.code for decision in blocked] == ["no_proposal"]
        assert results == []
        assert await _booking_count(http) == baseline

        # 4. Read-back heard and a clear yes: the booking exists afterwards.
        blocked, results = await _run_tools(
            [_tool_call("confirm_booking", {"proposal_id": proposal_id})],
            TurnContext(
                previous_agent_text_played=f"Just to confirm: {summary}. Shall I book it?",
                last_user_text="yes, book it",
            ),
            policy,
            client,
        )
        assert blocked == []
        booking_id = results[0]["booking_id"]
        booking = await client.call("get_booking", {"booking_id": booking_id})
        assert booking["status"] == "booked"
        assert await _booking_count(http) == baseline + 1

        # 5. The same gate guards cancellations.
        blocked, results = await _run_tools(
            [
                _tool_call(
                    "confirm_cancellation", {"booking_id": booking_id, "proposal_id": proposal_id}
                )
            ],
            TurnContext(previous_agent_text_played="", last_user_text="yes"),
            policy,
            client,
        )
        assert [decision.code for decision in blocked] == ["no_proposal"]


async def test_cancellation_needs_its_own_readback_and_yes() -> None:
    app = create_app(seed=1234, today=date(2026, 10, 18), admin=True)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://clinic.test") as http:
        client = ClinicClient("http://clinic.test", client=http)
        policy = ToolPolicy()

        slots = (await client.call("find_slots", {"service": "follow_up", "day": "tuesday"}))[
            "slots"
        ]
        _, proposals = await _run_tools(
            [_tool_call("propose_booking", {"service": "follow_up", "slot_id": slots[0]["id"]})],
            TurnContext("", "book it"),
            policy,
            client,
        )
        booking_id = (
            await client.call("confirm_booking", {"proposal_id": proposals[0]["proposal_id"]})
        )["booking_id"]

        _, cancel_proposals = await _run_tools(
            [_tool_call("propose_cancellation", {"booking_id": booking_id})],
            TurnContext("", "I need to cancel"),
            policy,
            client,
        )
        summary = cancel_proposals[0]["summary"]

        blocked, results = await _run_tools(
            [
                _tool_call(
                    "confirm_cancellation",
                    {
                        "booking_id": booking_id,
                        "proposal_id": cancel_proposals[0]["proposal_id"],
                    },
                )
            ],
            TurnContext(previous_agent_text_played="", last_user_text="yes, cancel it"),
            policy,
            client,
        )
        assert [decision.code for decision in blocked] == ["no_readback"]
        assert results == []

        blocked, results = await _run_tools(
            [
                _tool_call(
                    "confirm_cancellation",
                    {
                        "booking_id": booking_id,
                        "proposal_id": cancel_proposals[0]["proposal_id"],
                    },
                )
            ],
            TurnContext(
                previous_agent_text_played=f"Just to confirm, shall I {summary}?",
                last_user_text="yes, go ahead",
            ),
            policy,
            client,
        )
        assert blocked == []
        booking = await client.call("get_booking", {"booking_id": booking_id})
        assert booking["status"] == "cancelled"
