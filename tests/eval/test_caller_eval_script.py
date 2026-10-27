"""The fake-engine eval script the caller hands to ``POST /api/session``."""

from __future__ import annotations

import json

import httpx
import pytest

from duplex.schemas.scenario import Scenario
from duplex_eval.caller import (
    CallerError,
    EvalScript,
    eval_script_for,
    request_session,
    scenario_asr_turns,
)


def _scenario() -> Scenario:
    return Scenario.model_validate(
        {
            "id": "eval_script_mix",
            "family": "interruption",
            "caller_voice": "am_adam",
            "max_turns": 8,
            "turns": [
                {"say": "I'd like an assessment next Tuesday.", "after_agent_silence_ms": 500},
                {"say": "Actually make it Wednesday.", "interrupt_after_agent_audio_ms": 900},
                {"say": "mm-hm", "backchannel_at_agent_audio_ms": 500},
                {"say": "", "noise": "pink@-30dB"},
                {"say": "Wednesday at one, yes please.", "after_agent_silence_ms": 400},
            ],
        }
    )


def test_scenario_asr_turns_keeps_committed_turns_only() -> None:
    assert scenario_asr_turns(_scenario()) == [
        "I'd like an assessment next Tuesday.",
        "Actually make it Wednesday.",
        "Wednesday at one, yes please.",
    ]


def test_eval_script_payload_round_trips_the_interface_shape() -> None:
    script = eval_script_for(_scenario(), llm_fixtures_dir="evals/fixtures/llm/ci")
    assert isinstance(script, EvalScript)
    assert script.scenario_id == "eval_script_mix"
    assert script.as_payload() == {
        "scenario_id": "eval_script_mix",
        "asr_turns": [
            "I'd like an assessment next Tuesday.",
            "Actually make it Wednesday.",
            "Wednesday at one, yes please.",
        ],
        "llm_fixtures_dir": "evals/fixtures/llm/ci",
    }
    assert eval_script_for(_scenario()).as_payload()["llm_fixtures_dir"] is None


async def test_request_session_sends_the_eval_object() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "session_id": "s1",
                "room": "duplex-s1",
                "token": "tok",
                "livekit_url": "ws://127.0.0.1:7880",
            },
        )

    script = eval_script_for(_scenario(), llm_fixtures_dir="evals/fixtures/llm/ci")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        offer = await request_session(
            "http://127.0.0.1:8080", client=client, voice="am_adam", eval_script=script
        )

    assert offer.session_id == "s1"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["voice"] == "am_adam"
    assert body["eval"]["scenario_id"] == "eval_script_mix"
    assert body["eval"]["asr_turns"][1] == "Actually make it Wednesday."
    assert body["eval"]["llm_fixtures_dir"] == "evals/fixtures/llm/ci"


async def test_request_session_without_a_script_sends_the_plain_body() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "session_id": "s1",
                "room": "duplex-s1",
                "token": "tok",
                "livekit_url": "ws://127.0.0.1:7880",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await request_session("http://127.0.0.1:8080", client=client)

    assert seen["body"] == {}


async def test_a_real_engine_server_rejection_is_readable() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "eval_scripts_require_fake_engines"})

    script = eval_script_for(_scenario())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(CallerError, match="eval_scripts_require_fake_engines"):
            await request_session("http://127.0.0.1:8080", client=client, eval_script=script)


async def test_capacity_is_reported_as_capacity() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "capacity"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(CallerError, match="at capacity"):
            await request_session("http://127.0.0.1:8080", client=client)
