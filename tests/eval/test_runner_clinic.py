"""Clinic lifecycle and the real-clinic eval wiring (#180)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from duplex.core.types import Done, LLMEvent, TextDelta
from duplex.schemas.scenario import Scenario
from duplex.testing.fakes import ScriptedProvider
from duplex.tools.clinic_client import ClinicClient
from duplex_eval.loopback_caller import LoopbackEngines, fake_engines_for
from duplex_eval.records import CallRecord
from duplex_eval.runner import (
    RunError,
    RunOptions,
    ensure_clinic,
    run_suite,
    validate_options,
)
from duplex_eval.synth import FakeCallerSynth

FAQ_ANSWER = "We are open from nine in the morning until one in the afternoon on Saturdays."


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _scenario(identifier: str, text: str) -> dict[str, Any]:
    return {
        "id": identifier,
        "family": "faq",
        "caller_voice": "am_adam",
        "max_turns": 4,
        "turns": [{"say": text, "after_agent_silence_ms": 100}],
        "expect": {"clinic_state": {"no_new_bookings": True}, "guardrail_violations": 0},
    }


@pytest.fixture
def catalogue(tmp_path: Path) -> tuple[Path, Path]:
    scenarios = tmp_path / "scenarios"
    scenarios.mkdir()
    (scenarios / "faq_hours.yaml").write_text(
        json.dumps(_scenario("faq_hours", "What are your hours on Saturday?")), encoding="utf-8"
    )
    suites = tmp_path / "suites"
    suites.mkdir()
    (suites / "tiny.yaml").write_text(
        "\n".join(
            [
                "name: tiny",
                "description: one FAQ scenario",
                "scenarios: [faq_hours]",
                "clinic_seed: 1234",
                "clinic_today: 2026-11-02",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return suites, scenarios


async def test_ensure_clinic_starts_admin_clinic_with_the_pinned_calendar(
    tmp_path: Path,
) -> None:
    url = f"http://127.0.0.1:{_free_port()}"
    handle = await ensure_clinic(
        url,
        seed=1234,
        today="2026-11-02",
        timeout_s=20.0,
        log_path=tmp_path / "clinic.log",
    )
    try:
        assert handle.error is None, (tmp_path / "clinic.log").read_text()
        assert handle.started is True
        assert handle.pid is not None
        async with httpx.AsyncClient() as client:
            health = (await client.get(f"{url}/health")).json()
            assert health["seed"] == 1234
            assert health["today"] == "2026-11-02"
            reset = await client.post(
                f"{url}/admin/reset", json={"seed": 1234, "today": "2026-11-02"}
            )
            assert reset.status_code == 200, reset.text
            state = (await client.get(f"{url}/admin/state")).json()
            assert state["bookings"]
    finally:
        handle.stop()

    with pytest.raises(httpx.HTTPError):
        async with httpx.AsyncClient(timeout=1.0) as client:
            await client.get(f"{url}/health")


async def test_ensure_clinic_leaves_a_running_clinic_alone(tmp_path: Path) -> None:
    url = f"http://127.0.0.1:{_free_port()}"
    first = await ensure_clinic(url, today="2026-11-02", timeout_s=20.0)
    try:
        assert first.started is True
        second = await ensure_clinic(url, today="2026-11-02")
        assert second.started is False
        assert second.error is None
        second.stop()  # must not stop a clinic it did not start
        async with httpx.AsyncClient() as client:
            assert (await client.get(f"{url}/health")).status_code == 200
    finally:
        first.stop()


async def test_ensure_clinic_reports_missing_and_remote_clinics() -> None:
    local = await ensure_clinic(f"http://127.0.0.1:{_free_port()}", start=False, timeout_s=1.0)
    assert local.started is False
    assert local.error is not None
    assert "not running" in local.error

    remote = await ensure_clinic("http://example.invalid:8100", timeout_s=1.0)
    assert remote.started is False
    assert remote.error is not None
    assert "not a local address" in remote.error


@pytest.fixture
async def clinic_url() -> Any:
    url = f"http://127.0.0.1:{_free_port()}"
    handle = await ensure_clinic(url, seed=1234, today="2026-11-02", timeout_s=20.0)
    try:
        assert handle.error is None
        yield url
    finally:
        handle.stop()


async def test_loopback_fake_run_uses_the_real_clinic_and_its_state(
    catalogue: tuple[Path, Path], tmp_path: Path, clinic_url: str
) -> None:
    suites, scenarios = catalogue
    scripts: list[list[LLMEvent]] = [
        [TextDelta(text=FAQ_ANSWER), Done(usage={}, finish_reason="stop")]
    ]

    def factory(scenario: Scenario) -> LoopbackEngines:
        return fake_engines_for(
            scenario,
            llm=ScriptedProvider(scripts),
            tools=ClinicClient(clinic_url, today=date(2026, 11, 2)),
        )

    result = await run_suite(
        RunOptions(
            suite="tiny",
            engines="fake",
            llm="scripted",
            transport="loopback",
            sessions=(1,),
            out=tmp_path / "results",
            suites_dir=suites,
            scenarios_dir=scenarios,
            clinic_url=clinic_url,
            start_clinic=False,
        ),
        synth=FakeCallerSynth(),
        engines_factory=factory,
    )

    assert result.passed == result.total == 1, result.lines()
    record = result.records[0]
    assert record.clinic_state["counts"]["services"] > 0
    assert record.clinic_state["counts"]["bookings"] > 0
    run = json.loads((tmp_path / "results" / "run.json").read_text())
    assert run["clinic_seed"] == 1234
    assert run["clinic_today"] == "2026-11-02"


async def test_livekit_fake_run_requests_an_eval_script_per_call(
    catalogue: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suites, scenarios = catalogue
    seen: list[dict[str, Any]] = []

    class RecordingCaller:
        def __init__(self, agent_url: str, **kwargs: Any) -> None:
            self.agent_url = agent_url
            seen.append(kwargs)

        async def run(self, scenario: Scenario, synth: Any, **kwargs: Any) -> CallRecord:
            return CallRecord(
                scenario_id=scenario.id,
                session_id=f"session-{scenario.id}",
                caller_voice=scenario.caller_voice,
                ended_reason="agent_end_call",
            )

    async def healthy(_client: Any, _url: str) -> dict[str, Any]:
        return {"ok": True, "engines": {"asr": "fake"}}

    monkeypatch.setattr("duplex_eval.runner.LiveKitCaller", RecordingCaller)
    monkeypatch.setattr("duplex_eval.runner.server_health", healthy)
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()

    result = await run_suite(
        RunOptions(
            suite="tiny",
            engines="fake",
            llm="recorded",
            transport="livekit",
            sessions=(2,),
            out=tmp_path / "results",
            suites_dir=suites,
            scenarios_dir=scenarios,
            clinic_url="http://127.0.0.1:9",
            reset_clinic=False,
            llm_fixtures_dir=fixtures,
        ),
        synth=FakeCallerSynth(),
    )

    assert result.total == 2  # one scenario at level 2
    assert seen
    assert all(call["eval_scripts"] is True for call in seen)
    assert all(call["llm_fixtures_dir"] == fixtures for call in seen)
    assert all(call["clinic_base_url"] == "http://127.0.0.1:9" for call in seen)
    assert seen[0]["clock"] is not None
    assert [getattr(record, "level", None) for record in result.records] == [2, 2]


async def test_the_echo_options_reach_the_caller_and_are_checked_in_the_server(
    catalogue: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suites, scenarios = catalogue
    echoes: list[bool | None] = []
    server: dict[str, Any] = {}

    class RecordingCaller:
        def __init__(self, agent_url: str, **kwargs: Any) -> None:
            pass

        async def run(self, scenario: Scenario, synth: Any, **kwargs: Any) -> CallRecord:
            echoes.append(kwargs["echo"])
            return CallRecord(
                scenario_id=scenario.id,
                session_id="s",
                caller_voice=scenario.caller_voice,
                ended_reason="agent_end_call",
            )

    async def health(_client: Any, _url: str) -> dict[str, Any]:
        return {"ok": True, "engines": {"asr": "fake"}, **server}

    monkeypatch.setattr("duplex_eval.runner.LiveKitCaller", RecordingCaller)
    monkeypatch.setattr("duplex_eval.runner.server_health", health)

    async def run(**options: Any) -> None:
        await run_suite(
            RunOptions(
                suite="tiny",
                out=tmp_path / "results",
                suites_dir=suites,
                scenarios_dir=scenarios,
                clinic_url="http://127.0.0.1:9",
                reset_clinic=False,
                **options,
            ),
            synth=FakeCallerSynth(),
        )

    await run()
    await run(client_aec=False)
    await run(client_aec=True)
    assert echoes == [None, True, False]

    with pytest.raises(RunError, match="it is unknown in the agent server"):
        await run(server_aec=True)
    server["config"] = {"values": {"audio": {"server_aec": False}}}
    with pytest.raises(RunError, match="--server-aec on: it is off in the agent server"):
        await run(server_aec=True)
    assert len(echoes) == 3, "no call may start with the wrong agent"
    await run(server_aec=False)
    assert len(echoes) == 4


async def test_a_phone_run_calls_the_phone_service_and_reads_the_servers_numbers(
    catalogue: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suites, scenarios = catalogue
    made: list[dict[str, Any]] = []
    asked: list[str] = []

    class RecordingPhone:
        def __init__(self, credentials: Any, **kwargs: Any) -> None:
            made.append({"credentials": credentials, **kwargs})

        async def run(self, scenario: Scenario, synth: Any, **kwargs: Any) -> CallRecord:
            made[-1].update(kwargs)
            return CallRecord(
                scenario_id=scenario.id,
                session_id="phone1",
                caller_voice=scenario.caller_voice,
                ended_reason="agent_end_call",
            )

    async def healthy(_client: Any, _url: str) -> dict[str, Any]:
        return {"ok": True, "engines": {"asr": "fake"}}

    async def stats(_url: str, session_id: str) -> tuple[None, None]:
        asked.append(session_id)
        return None, None

    monkeypatch.setattr("duplex_eval.runner.SipCaller", RecordingPhone)
    monkeypatch.setattr("duplex_eval.runner.server_health", healthy)
    monkeypatch.setattr("duplex_eval.runner.fetch_session_stats", stats)
    monkeypatch.setenv("SIP_PORT", "20895")

    result = await run_suite(
        RunOptions(
            suite="tiny",
            engines="fake",
            transport="sip",
            timeout_s=77.0,
            out=tmp_path / "results",
            suites_dir=suites,
            scenarios_dir=scenarios,
            clinic_url="http://127.0.0.1:9",
            reset_clinic=False,
        ),
        synth=FakeCallerSynth(),
    )

    assert result.total == 1
    assert asked == ["phone1"]
    (call,) = made
    assert call["port"] == 20895
    assert call["clinic_base_url"] == "http://127.0.0.1:9"
    assert call["timeout_s"] == 77.0
    run = json.loads((tmp_path / "results" / "run.json").read_text())
    assert run["transport"] == "sip"


def test_the_phone_is_only_for_a_server_on_this_computer() -> None:
    validate_options(RunOptions(suite="sip-core", transport="sip"))
    with pytest.raises(Exception, match="cloud needs --transport livekit"):
        validate_options(
            RunOptions(suite="sip-core", transport="sip", engines="real", target="cloud")
        )


def test_validate_options_checks_the_fixtures_directory(tmp_path: Path) -> None:
    validate_options(RunOptions(suite="ci"))
    with pytest.raises(Exception, match="does not exist"):
        validate_options(RunOptions(suite="ci", llm_fixtures_dir=tmp_path / "missing"))


def _answers(url: str) -> bool:
    try:
        return httpx.get(f"{url}/health", timeout=5.0).status_code == 200
    except httpx.TransportError:
        return False


@pytest.mark.parametrize("fixed_ids", ["", "1"])
def test_the_clinic_ends_with_a_run_that_is_killed(fixed_ids: str) -> None:
    """It has a session of its own, so nothing else would stop it."""
    url = f"http://127.0.0.1:{_free_port()}"
    run = (
        "import asyncio, sys, time\n"
        "from duplex_eval.runner import ensure_clinic\n"
        "clinic = asyncio.run(ensure_clinic(sys.argv[1]))\n"
        "print(clinic.started, flush=True)\n"
        "time.sleep(60)\n"
    )
    with subprocess.Popen(
        [sys.executable, "-c", run, url],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "DUPLEX_EVAL_DETERMINISTIC_IDS": fixed_ids},
    ) as process:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "True"
        assert httpx.get(f"{url}/health", timeout=5.0).status_code == 200
        process.kill()
    deadline = time.monotonic() + 15.0
    while _answers(url) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _answers(url)
