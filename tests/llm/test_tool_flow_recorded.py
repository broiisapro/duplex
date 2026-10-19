"""The recorded end-to-end booking conversation (issue #65; PRD FR-1.7/1.17).

``evals/fixtures/llm/booking_basic.jsonl`` is a real multi-turn booking
recorded from the local model with ``DUPLEX_LLM_RECORD=1``, the real system
prompt, the real tool registry and an in-process clinic. The replay test runs
in CI; the recorder test is ``mlx``-marked and opt-in through
``DUPLEX_RECORD_BOOKING_FIXTURE=1`` so the fixture can be regenerated on an
Apple Silicon machine.
"""

from __future__ import annotations

import itertools
import json
import os
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch
from zoneinfo import ZoneInfo

import httpx
import pytest

from clinic.app import create_app
from duplex.agent.prompts import system_prompt
from duplex.core.cancel import CancelToken
from duplex.core.protocols import LLMProvider
from duplex.core.types import Message, TextDelta, ToolCall, ToolCallEvent, ToolError
from duplex.llm.factory import DEFAULT_SAMPLING
from duplex.llm.mlx_local import MLXLocalProvider
from duplex.llm.recorded import RecordedProvider, RecordingProvider
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy, TurnContext
from duplex.tools.registry import tool_specs

SEED = 1234
TODAY = date(2026, 10, 18)  # a Sunday; the booking lands on Tuesday the 20th
BASE = "http://clinic.test"
FIXTURE = Path(__file__).resolve().parents[2] / "evals" / "fixtures" / "llm" / "booking_basic.jsonl"

CALLER_TURNS: tuple[str, ...] = (
    "Hi, I'd like to book an initial assessment on Tuesday, please.",
    "That works for me. Yes, please book it.",
    "Yes, go ahead and confirm it.",
    "Thanks, that's everything. Goodbye.",
)
MAX_ROUNDS_PER_TURN = 5

#: The booking flow must replay byte-for-byte, so the clinic's random id source
#: and wall clock are replaced with deterministic stand-ins in both the
#: recorder and the replayer.
FROZEN_NOW = datetime(2026, 10, 18, 12, 0, tzinfo=ZoneInfo("America/Toronto"))


class _DeterministicUuid4:
    def __init__(self) -> None:
        self._counter = itertools.count(1)

    def __call__(self) -> uuid.UUID:
        return uuid.UUID(int=next(self._counter))


def _frozen_clock() -> datetime:
    return FROZEN_NOW


async def _stream(provider: LLMProvider, messages: list[Message]) -> list[object]:
    return [event async for event in provider.stream(messages, tool_specs(), CancelToken())]


async def _drive_booking(provider: LLMProvider) -> list[dict[str, Any]]:
    """Run the scripted caller against ``provider``; return the new bookings."""
    app = create_app(seed=SEED, today=TODAY, admin=True, clock=_frozen_clock)
    transport = httpx.ASGITransport(app=app)
    with patch("clinic.store.uuid4", new=_DeterministicUuid4()):
        return await _drive_with_app(provider, transport)


async def _drive_with_app(
    provider: LLMProvider,
    transport: httpx.ASGITransport,
) -> list[dict[str, Any]]:
    async with httpx.AsyncClient(transport=transport, base_url=BASE) as http:
        baseline = {
            booking["booking_id"] for booking in (await http.get("/admin/state")).json()["bookings"]
        }
        client = ClinicClient(BASE, client=http)
        policy = ToolPolicy()
        messages: list[Message] = [Message(role="system", content=system_prompt(TODAY.isoformat()))]
        last_agent_text = ""
        for caller_line in CALLER_TURNS:
            messages.append(Message(role="user", content=caller_line))
            spoken = ""
            for _ in range(MAX_ROUNDS_PER_TURN):
                events = await _stream(provider, messages)
                text = "".join(event.text for event in events if isinstance(event, TextDelta))
                spoken += text
                tool_events = [event for event in events if isinstance(event, ToolCallEvent)]
                if not tool_events:
                    messages.append(Message(role="assistant", content=text))
                    break
                messages.append(
                    Message(
                        role="assistant",
                        content=text,
                        tool_calls=tuple(
                            ToolCall(id=event.id, name=event.name, args_json=event.args_json)
                            for event in tool_events
                        ),
                    )
                )
                for call in tool_events:
                    args: dict[str, Any] = json.loads(call.args_json)
                    ctx = TurnContext(
                        previous_agent_text_played=last_agent_text,
                        last_user_text=caller_line,
                    )
                    decision = policy.check(call.name, args, ctx)
                    if decision.allowed:
                        try:
                            result = await client.call(call.name, args)
                        except ToolError as exc:
                            result = {"error": {"code": exc.code, "message": exc.message}}
                        else:
                            policy.observe(call.name, args, result)
                    else:
                        result = {"error": {"code": "blocked", "message": decision.message or ""}}
                    messages.append(
                        Message(
                            role="tool",
                            content=json.dumps(result),
                            tool_call_id=call.id,
                        )
                    )
            last_agent_text = spoken or last_agent_text
        state = (await http.get("/admin/state")).json()
        return [booking for booking in state["bookings"] if booking["booking_id"] not in baseline]


def _assert_booking_exists(created: list[dict[str, Any]]) -> None:
    matches = [
        booking
        for booking in created
        if booking["service"]["id"] == "initial_assessment"
        and booking["status"] == "booked"
        and booking["slot"]["start"].startswith("2026-10-20")
    ]
    assert matches, f"the conversation created no booking: {created!r}"


async def test_recorded_booking_flow_closes_the_booking() -> None:
    provider = RecordedProvider(FIXTURE, **DEFAULT_SAMPLING)
    created = await _drive_booking(provider)
    _assert_booking_exists(created)


@pytest.mark.mlx
async def test_record_booking_fixture_live() -> None:
    if os.environ.get("DUPLEX_RECORD_BOOKING_FIXTURE") != "1":
        pytest.skip("set DUPLEX_RECORD_BOOKING_FIXTURE=1 to (re)record the committed fixture")
    FIXTURE.unlink(missing_ok=True)
    inner = MLXLocalProvider(**DEFAULT_SAMPLING)
    recorder = RecordingProvider(inner, FIXTURE, **DEFAULT_SAMPLING)
    created = await _drive_booking(recorder)
    _assert_booking_exists(created)
    recorded = [line for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line]
    assert recorded, "nothing was recorded"
    for line in recorded:
        payload = json.loads(line)
        assert set(payload) == {"events", "request_hash"}
    print(f"recorded {len(recorded)} interactions into {FIXTURE}")
