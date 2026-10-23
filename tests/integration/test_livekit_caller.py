"""LiveKit caller integration: one scenario against a running fake-engine agent.

Run on an idle machine after ``make infra-up`` and with the agent server up
(``duplex serve --engines fake``). The test is skipped unless the server's
``/api/session`` answers, so the ordinary unit run never needs LiveKit.
"""

from __future__ import annotations

import os

import pytest

from duplex.core.config import Settings
from duplex.schemas.scenario import Scenario
from duplex_eval.caller import CallerError, LiveKitCaller, request_session
from duplex_eval.synth import FakeCallerSynth

pytestmark = pytest.mark.livekit


def agent_url() -> str:
    configured = os.environ.get("DUPLEX_AGENT_URL")
    if configured:
        return configured
    return f"http://127.0.0.1:{Settings.from_env().ports.agent}"


async def _server_is_up() -> bool:
    try:
        await request_session(agent_url(), timeout_s=2.0)
    except CallerError:
        return False
    return True


async def test_livekit_caller_produces_a_well_formed_record() -> None:
    if not await _server_is_up():
        pytest.skip("no agent server on /api/session (run `duplex serve --engines fake`)")

    scenario = Scenario.model_validate(
        {
            "id": "livekit_caller_smoke",
            "family": "faq",
            "caller_voice": "am_adam",
            "max_turns": 3,
            "turns": [
                {"say": "Hello, what are your opening hours on Saturday?"},
            ],
        }
    )
    caller = LiveKitCaller(agent_url())
    record = await caller.run(
        scenario,
        FakeCallerSynth(),
        timeout_s=20.0,
    )

    assert record.scenario_id == "livekit_caller_smoke"
    assert record.session_id
    assert record.caller_voice == "am_adam"
    assert record.ended_reason
    assert record.frames, "the agent's opening disclosure should reach the caller"
    assert all(frame.sample_rate == 24000 for frame in record.frames)
    assert record.utterances
    assert record.utterances[0].kind == "turn"
    # A record that failed to call would carry the reason in errors; a timeout
    # after the disclosure is a scenario outcome, not a malformed record.
    assert not [error for error in record.errors if "not reachable" in error]
