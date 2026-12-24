"""Test calls through the hosted demo, against a fake Worker.

The fake keeps the same limits as the real one: three calls per address and
day, two at once, and a place that is free again only a while after the caller
has left the room. Time passes only when somebody waits.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
import typer
from typer.testing import CliRunner

from duplex.schemas.scenario import Scenario
from duplex_eval.caller import SessionOffer
from duplex_eval.cli.ratelimit import ratelimit_probe_command
from duplex_eval.cloud import CloudError, HostedDemo, probe_daily_limit
from duplex_eval.records import CallRecord
from duplex_eval.runner import RunError, RunOptions, run_suite, validate_options
from duplex_eval.synth import FakeCallerSynth

SECRET = "only-for-tests"
WORKER = "https://worker.test"


@dataclass
class FakeWorker:
    """The Worker's answers, and a clock that only waiting moves."""

    live: bool = True
    calls_per_day: int | None = 3
    at_once: int = 2
    refuses: str | None = None
    used_today: int = 0
    now: float = 0.0
    #: When each taken place is free again; None while the caller is in the room.
    places: dict[str, float | None] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)

    async def sleep(self, seconds: float) -> None:
        self.now += seconds

    async def join_and_leave(self, offer: SessionOffer) -> None:
        self.places[offer.session_id] = self.now + 30.0

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/status":
            beat = 12 if self.live else 4000
            return httpx.Response(200, json={"live": self.live, "last_heartbeat_s": beat})
        assert (request.method, request.url.path) == ("POST", "/session")
        if request.headers.get("x-duplex-test-bypass") != SECRET:
            return httpx.Response(403, json={"error": "turnstile"})
        if self.refuses is not None:
            return httpx.Response(429, json={"error": self.refuses})
        suite = request.headers.get("x-duplex-test-run") == "suite"
        if not suite and self.calls_per_day is not None and self.used_today >= self.calls_per_day:
            return httpx.Response(429, json={"error": "ip_daily"})
        taken = [end for end in self.places.values() if end is None or end > self.now]
        if len(taken) >= self.at_once:
            return httpx.Response(429, json={"error": "capacity"})
        name = f"c{len(self.places) + 1}"
        self.places[name] = None
        self.used_today += not suite
        return httpx.Response(
            200,
            json={
                "session_id": name,
                "room": f"pub-{name}",
                "token": "a-token",
                "livekit_url": "wss://livekit.test",
                "expires_at": "2027-01-15T12:05:00.000Z",
            },
        )

    def demo(self, *, url: str = WORKER, secret: str = SECRET) -> HostedDemo:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.answer))
        return HostedDemo(url, secret, client=client, sleep=self.sleep, now=lambda: self.now)


# --- asking for a call ------------------------------------------------------


async def test_a_suite_call_skips_the_human_check_and_the_daily_limit() -> None:
    worker = FakeWorker(used_today=3)
    offer = await worker.demo().ask(suite=True)
    assert offer == SessionOffer("c1", "pub-c1", "a-token", "wss://livekit.test")
    assert worker.requests[0].headers["x-duplex-test-run"] == "suite"


async def test_the_probe_keeps_the_daily_limit() -> None:
    worker = FakeWorker()
    await worker.demo().ask(suite=False)
    assert "x-duplex-test-run" not in worker.requests[0].headers


async def test_a_suite_waits_for_a_free_place() -> None:
    worker = FakeWorker()
    demo = worker.demo()
    for _ in range(2):
        await worker.join_and_leave(await demo.ask(suite=True))
    assert (await demo.ask(suite=True)).session_id == "c3"
    assert 30 <= worker.now <= 40


async def test_a_place_that_never_gets_free_is_an_error() -> None:
    worker = FakeWorker(refuses="capacity")
    with pytest.raises(CloudError, match="two calls at once") as refused:
        await worker.demo().ask(suite=True)
    assert refused.value.reason == "capacity"
    assert 60 <= worker.now <= 180


@pytest.mark.parametrize("reason", ["monthly", "ip_daily"])
async def test_other_limits_are_not_waited_for(reason: str) -> None:
    worker = FakeWorker(refuses=reason)
    with pytest.raises(CloudError) as refused:
        await worker.demo().ask(suite=True)
    assert refused.value.reason == reason
    assert worker.now == 0
    assert len(worker.requests) == 1


async def test_a_wrong_secret_is_named_but_never_shown() -> None:
    demo = FakeWorker().demo(secret="wrong-one")
    with pytest.raises(CloudError, match="TEST_BYPASS_SECRET") as refused:
        await demo.ask(suite=True)
    assert "wrong-one" not in str(refused.value)
    assert "wrong-one" not in repr(demo)


def test_the_secret_only_travels_encrypted() -> None:
    with pytest.raises(CloudError, match="https"):
        HostedDemo("http://worker.test", SECRET)
    HostedDemo("http://127.0.0.1:8787", SECRET)  # `wrangler dev` on this computer


def test_missing_settings_are_named() -> None:
    with pytest.raises(CloudError, match="DUPLEX_WORKER_URL and TEST_BYPASS_SECRET"):
        HostedDemo.from_env({})
    with pytest.raises(CloudError, match="TEST_BYPASS_SECRET") as missing:
        HostedDemo.from_env({"DUPLEX_WORKER_URL": WORKER})
    assert "DUPLEX_WORKER_URL" not in str(missing.value)


async def test_an_answer_that_is_no_room_is_an_error() -> None:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, text="<html>"))
    )
    with pytest.raises(CloudError, match="malformed"):
        await HostedDemo(WORKER, SECRET, client=client).ask(suite=True)


# --- the probe --------------------------------------------------------------


async def _probe(worker: FakeWorker) -> tuple[bool, list[str]]:
    said: list[str] = []
    passed = await probe_daily_limit(worker.demo(), worker.join_and_leave, said.append)
    return passed, said


async def test_the_fourth_call_of_the_day_is_refused() -> None:
    worker = FakeWorker()
    passed, said = await _probe(worker)
    assert passed
    assert said[-1] == "4th session from same IP → 429 OK"
    # Every place was given back; three were used.
    assert len(worker.places) == 3
    assert all(end is not None for end in worker.places.values())


async def test_a_worker_without_the_limit_fails_the_probe() -> None:
    worker = FakeWorker(calls_per_day=None)
    passed, said = await _probe(worker)
    assert not passed
    assert said[-1].startswith("4th session from same IP → 200")
    # The call it should not have got is given back as well.
    assert all(end is not None for end in worker.places.values())


async def test_a_limit_that_comes_too_early_fails_the_probe() -> None:
    passed, said = await _probe(FakeWorker(used_today=1))
    assert not passed
    assert "3rd session" in said[-1]
    assert "earlier today" in said[-1]


async def test_another_refusal_says_nothing_about_the_daily_limit() -> None:
    with pytest.raises(CloudError) as refused:
        await _probe(FakeWorker(refuses="monthly"))
    assert refused.value.reason == "monthly"


def _app() -> typer.Typer:
    app = typer.Typer()
    app.command()(ratelimit_probe_command)
    return app


def test_the_probe_command_names_missing_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DUPLEX_WORKER_URL", raising=False)
    monkeypatch.delenv("TEST_BYPASS_SECRET", raising=False)
    result = CliRunner().invoke(_app(), [])
    assert result.exit_code == 2
    assert "DUPLEX_WORKER_URL" in result.stderr


def test_the_probe_only_knows_the_cloud() -> None:
    result = CliRunner().invoke(_app(), ["--target", "local"])
    assert result.exit_code == 2


def test_ratelimit_probe_imports_nothing_heavy() -> None:
    code = (
        "import sys, duplex_eval.cli.ratelimit\n"
        "heavy = {'numpy', 'mlx', 'mlx_lm', 'livekit', 'onnxruntime'} & set(sys.modules)\n"
        "assert not heavy, heavy\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


# --- a suite against the hosted demo ----------------------------------------


@pytest.fixture
def hosted(monkeypatch: pytest.MonkeyPatch) -> FakeWorker:
    """Run suites against a fake Worker, with callers that only join and leave."""
    worker = FakeWorker()

    class JoiningCaller:
        def __init__(self, agent_url: str, **kwargs: Any) -> None:
            self.ask = kwargs["ask"]
            assert kwargs["eval_scripts"] is False

        async def run(self, scenario: Scenario, synth: Any, **kwargs: Any) -> CallRecord:
            offer = await self.ask()
            await worker.join_and_leave(offer)
            return CallRecord(
                scenario_id=scenario.id,
                session_id=offer.session_id,
                caller_voice=scenario.caller_voice,
                ended_reason="agent_end_call",
            )

    async def no_local_server(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the hosted demo has no local agent server to ask")

    monkeypatch.setattr("duplex_eval.runner.LiveKitCaller", JoiningCaller)
    monkeypatch.setattr("duplex_eval.runner.server_health", no_local_server)
    monkeypatch.setattr("duplex_eval.runner.fetch_session_stats", no_local_server)
    monkeypatch.setattr("duplex_eval.runner.HostedDemo.from_env", lambda: worker.demo())
    return worker


def _cloud_options(out: Path, **changes: Any) -> RunOptions:
    values: dict[str, Any] = {
        "suite": "smoke",
        "engines": "real",
        "target": "cloud",
        "out": out,
        "reset_clinic": False,
    }
    return RunOptions(**(values | changes))


async def test_a_suite_runs_through_the_hosted_demo(hosted: FakeWorker, tmp_path: Path) -> None:
    result = await run_suite(_cloud_options(tmp_path / "cloud"), synth=FakeCallerSynth())
    assert result.total == 4
    assert [record.session_id for record in result.records] == ["c1", "c2", "c3", "c4"]
    assert hosted.used_today == 0  # a suite is more than one day's calls
    assert json.loads((tmp_path / "cloud" / "run.json").read_text())["target"] == "cloud"


async def test_a_suite_does_not_start_while_the_demo_is_offline(
    hosted: FakeWorker, tmp_path: Path
) -> None:
    hosted.live = False
    with pytest.raises(RunError, match="offline"):
        await run_suite(_cloud_options(tmp_path / "off"), synth=FakeCallerSynth())
    assert not hosted.places


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"engines": "fake"}, "--engines real"),
        ({"transport": "loopback"}, "--transport livekit"),
        ({"sessions": (1, 4)}, "at most 2"),
        ({"target": "moon"}, "--target must be"),
    ],
)
def test_impossible_cloud_runs_are_refused(
    changes: dict[str, Any], message: str, tmp_path: Path
) -> None:
    with pytest.raises(RunError, match=message):
        validate_options(_cloud_options(tmp_path, **changes))
