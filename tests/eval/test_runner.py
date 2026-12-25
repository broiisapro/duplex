"""`duplex-eval run`: suite execution, result files, concurrency and arguments."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from duplex.agent.settings_file import load_agent_config
from duplex.core.types import Done, TextDelta
from duplex.schemas.scenario import Scenario
from duplex.testing.fakes import ScriptedProvider
from duplex_eval import runner as runner_module
from duplex_eval.cli import app as duplex_eval_app
from duplex_eval.loopback_caller import LoopbackEngines, fake_engines_for
from duplex_eval.records import CallRecord, ReceivedFrame
from duplex_eval.runner import (
    CallRun,
    RunError,
    RunOptions,
    SessionRuntimeStats,
    compute_level_stats,
    fetch_session_stats,
    gpu_lock_holder,
    load_suite_plan,
    parse_levels,
    parse_on_off,
    run_suite,
    validate_options,
)
from duplex_eval.synth import FakeCallerSynth
from duplex_eval.testing import synthetic_call_record

runner = CliRunner()

FAQ_ANSWER = "We are open from nine in the morning until one on Saturdays."


def _scenario(identifier: str, text: str) -> dict[str, Any]:
    return {
        "id": identifier,
        "family": "faq",
        "caller_voice": "am_adam",
        "max_turns": 4,
        "turns": [{"say": text, "after_agent_silence_ms": 100}],
    }


@pytest.fixture
def catalogue(tmp_path: Path) -> tuple[Path, Path]:
    scenarios = tmp_path / "scenarios"
    scenarios.mkdir()
    (scenarios / "faq_hours.yaml").write_text(
        json.dumps(_scenario("faq_hours", "What are your hours on Saturday?")), encoding="utf-8"
    )
    (scenarios / "faq_services.yaml").write_text(
        json.dumps(_scenario("faq_services", "What services do you offer?")), encoding="utf-8"
    )
    suites = tmp_path / "suites"
    suites.mkdir()
    (suites / "tiny.yaml").write_text(
        "\n".join(
            [
                "name: tiny",
                "description: two FAQ scenarios",
                "scenarios: [faq_hours, faq_services]",
                "clinic_seed: 1234",
                "clinic_today: 2026-11-02",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return suites, scenarios


def _scripts() -> list[list[Any]]:
    return [[TextDelta(text=FAQ_ANSWER), Done(usage={}, finish_reason="stop")]]


def _factory(scenario: Scenario) -> LoopbackEngines:
    return fake_engines_for(scenario, llm=ScriptedProvider(_scripts()))


def _options(suites: Path, scenarios: Path, out: Path, **overrides: Any) -> RunOptions:
    values: dict[str, Any] = {
        "suite": "tiny",
        "engines": "fake",
        "llm": "scripted",
        "transport": "loopback",
        "sessions": (1,),
        "repeat": 1,
        "out": out,
        "suites_dir": suites,
        "scenarios_dir": scenarios,
        "reset_clinic": False,
    }
    values.update(overrides)
    return RunOptions(**values)


def test_load_suite_plan_resolves_the_catalogue(catalogue: tuple[Path, Path]) -> None:
    suites, scenarios = catalogue
    plan = load_suite_plan("tiny", suites_dir=suites, scenarios_dir=scenarios)
    assert plan.name == "tiny"
    assert [scenario.id for scenario in plan.scenarios] == ["faq_hours", "faq_services"]
    assert plan.clinic_today == "2026-11-02"
    assert plan.clinic_seed == 1234


async def test_loopback_fake_run_writes_a_complete_run_directory(
    catalogue: tuple[Path, Path], tmp_path: Path
) -> None:
    suites, scenarios = catalogue
    out = tmp_path / "results"
    result = await run_suite(
        _options(suites, scenarios, out),
        synth=FakeCallerSynth(),
        engines_factory=_factory,
    )

    assert result.total == 2
    assert result.passed == 2, result.lines()
    assert result.exit_code == 0
    assert result.lines()[0] == "SUITE tiny: 2/2 PASS"

    assert (out / "summary.json").is_file()
    assert (out / "report.md").is_file()
    assert (out / "concurrency.json").is_file()
    assert (out / "run.json").is_file()
    calls = sorted((out / "calls").glob("*.json"))
    assert len(calls) == 2

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["suite"] == "tiny"
    assert summary["n_scenarios"] == 2
    assert summary["n_runs"] == 2
    assert summary["sessions"] == [1]
    assert len(summary["per_scenario"]) == 2
    assert all(row["success"] for row in summary["per_scenario"])
    assert all(row["sessions"]["n"] == 1 for row in summary["per_scenario"])


async def test_a_stopped_run_keeps_the_levels_that_finished(
    catalogue: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "stopped"
    reached = asyncio.Event()
    one_call = runner_module._one_call

    async def hang_at_two(*args: Any, level: int, **kwargs: Any) -> Any:
        if level == 2:
            reached.set()
            await asyncio.Event().wait()
        return await one_call(*args, level=level, **kwargs)

    monkeypatch.setattr(runner_module, "_one_call", hang_at_two)
    options = _options(*catalogue, out, sessions=(1, 2))
    run = asyncio.create_task(run_suite(options, synth=FakeCallerSynth(), engines_factory=_factory))
    await asyncio.wait_for(reached.wait(), timeout=30)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    kept = out / "partial"
    assert len(list((kept / "calls").glob("*.json"))) == 2
    assert (kept / "report.md").is_file()
    # It says itself that it isn't the whole run.
    assert json.loads((kept / "summary.json").read_text())["sessions"] == [1]
    concurrency = json.loads((kept / "concurrency.json").read_text())
    assert list(concurrency["levels"]) == ["1"]
    assert "unfinished: 2 at once had not finished yet" in concurrency["warnings"]
    # And no gate finds it where a finished run would be.
    assert not (out / "summary.json").exists()

    monkeypatch.setattr(runner_module, "_one_call", one_call)
    result = await run_suite(options, synth=FakeCallerSynth(), engines_factory=_factory)
    assert result.summary.sessions == [1, 2]
    assert not any("unfinished" in warning for warning in result.warnings)
    assert not kept.exists()


async def test_concurrency_levels_are_reported_per_level(
    catalogue: tuple[Path, Path], tmp_path: Path
) -> None:
    suites, scenarios = catalogue
    out = tmp_path / "levels"
    result = await run_suite(
        _options(suites, scenarios, out, sessions=(1, 2)),
        synth=FakeCallerSynth(),
        engines_factory=_factory,
    )

    assert set(result.levels) == {1, 2}
    assert result.levels[1].calls == 2
    assert result.levels[2].calls == 4
    assert result.total == 6
    assert result.summary.sessions == [1, 2]
    levels = {
        row["level"]: row
        for row in json.loads((out / "concurrency.json").read_text())["levels"].values()
    }
    assert levels[1]["calls"] == 2
    assert levels[2]["calls"] == 4
    assert any("not reported" in note for note in levels[1]["notes"])
    assert all(len(levels[n]["load_avg"]) == 2 for n in (1, 2))  # before and after
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "| Level | Calls | Completed |" in report
    # Per-scenario SessionStats.n carries the level for the check command.
    assert {row.sessions.n for row in result.summary.per_scenario} == {1, 2}


def _finished_calls(monkeypatch: pytest.MonkeyPatch, *, session_id: str | None = None) -> None:
    """Every call ends at once with a synthetic record; nothing is dialled."""

    async def one_call(
        _options: RunOptions, scenario: Scenario, *_args: Any, **kwargs: Any
    ) -> CallRun:
        name = f"{scenario.id}-{kwargs['level']}-{kwargs['repeat']}-{kwargs['ordinal']}"
        return CallRun(record=synthetic_call_record(scenario, session_id=session_id or name))

    monkeypatch.setattr(runner_module, "_one_call", one_call)


def _server_health(monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]) -> None:
    async def health(_client: httpx.AsyncClient, _agent_url: str) -> dict[str, Any]:
        return payload

    monkeypatch.setattr(runner_module, "server_health", health)


async def test_a_call_keeps_its_own_level(
    catalogue: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even when a server hands out the same session id at two levels."""
    _finished_calls(monkeypatch, session_id="same")
    result = await run_suite(
        _options(*catalogue, tmp_path / "out", sessions=(1, 2)), synth=FakeCallerSynth()
    )
    assert [row.level for row in result.summary.per_scenario] == [1, 1, 2, 2, 2, 2]


async def test_a_loopback_run_records_its_settings(
    catalogue: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _finished_calls(monkeypatch)
    usual = load_agent_config(env={}).fingerprint()
    overlay = tmp_path / "overlay.toml"
    overlay.write_text("[llm]\ntemperature = 0.123\n", encoding="utf-8")
    monkeypatch.setenv("DUPLEX_AGENT_CONFIG", str(overlay))
    out = tmp_path / "out"
    await run_suite(_options(*catalogue, out), synth=FakeCallerSynth())
    recorded = json.loads((out / "summary.json").read_text())["agent_config_sha256"]
    assert recorded == load_agent_config(overlay=overlay, env={}).fingerprint()
    assert recorded != usual


async def test_a_loopback_run_stops_on_broken_settings(
    catalogue: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    overlay = tmp_path / "overlay.toml"
    overlay.write_text("[llm]\nno_such_key = 1\n", encoding="utf-8")
    monkeypatch.setenv("DUPLEX_AGENT_CONFIG", str(overlay))
    with pytest.raises(RunError, match="no_such_key"):
        await run_suite(_options(*catalogue, tmp_path / "out"), synth=FakeCallerSynth())


async def test_a_livekit_run_records_the_servers_settings(
    catalogue: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server may run with other settings than the ones on this machine."""
    _finished_calls(monkeypatch)
    _server_health(monkeypatch, {"ok": True, "config": {"sha256": "ab" * 32}})
    out = tmp_path / "out"
    result = await run_suite(
        _options(*catalogue, out, transport="livekit"), synth=FakeCallerSynth()
    )
    assert json.loads((out / "summary.json").read_text())["agent_config_sha256"] == "ab" * 32
    assert not any("settings" in warning for warning in result.warnings)


@pytest.mark.parametrize("config", [None, {}, {"sha256": "not a hash"}])
async def test_a_server_without_a_fingerprint_is_a_warning(
    catalogue: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: Any
) -> None:
    _finished_calls(monkeypatch)
    _server_health(monkeypatch, {"ok": True, "config": config})
    result = await run_suite(
        _options(*catalogue, tmp_path / "out", transport="livekit"), synth=FakeCallerSynth()
    )
    assert result.summary.agent_config_sha256 is None
    assert any("settings" in warning for warning in result.warnings)


def _sessions(monkeypatch: pytest.MonkeyPatch, active: list[int]) -> None:
    """A server that reports these open calls one after the other, then the last."""

    async def health(*_args: Any) -> dict[str, Any]:
        count = active.pop(0) if len(active) > 1 else active[0]
        return {"ok": True, "config": {"sha256": "ab" * 32}, "sessions": {"active": count}}

    monkeypatch.setattr(runner_module, "server_health", health)
    monkeypatch.setattr(runner_module, "SESSION_END_POLL_S", 0.0)


async def test_the_next_scenario_waits_until_the_server_ended_the_calls(
    catalogue: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _finished_calls(monkeypatch)
    # One call of somebody else's is open all the time and is no reason to wait.
    active = [1, 3, 2, 1]
    _sessions(monkeypatch, active)
    result = await run_suite(
        _options(*catalogue, tmp_path / "out", transport="livekit", sessions=(2,)),
        synth=FakeCallerSynth(),
    )
    assert active == [1]
    assert result.total == 4
    assert not any("still open" in warning for warning in result.warnings)


async def test_a_server_that_keeps_its_calls_stops_the_run(
    catalogue: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _finished_calls(monkeypatch)
    _sessions(monkeypatch, [0, 2])
    monkeypatch.setattr(runner_module, "SESSION_END_WAIT_S", 0.0)
    result = await run_suite(
        _options(*catalogue, tmp_path / "out", transport="livekit", sessions=(1, 2)),
        synth=FakeCallerSynth(),
    )
    assert any("2 calls still open" in warning for warning in result.warnings)
    # The first call ran. The five after it count as failed, not as left out.
    assert result.total == 6
    assert result.exit_code == 1
    not_run = [r for r in result.records if any("not run" in error for error in r.errors)]
    assert len(not_run) == 5
    assert [record.level for record in result.records] == [1, 1, 2, 2, 2, 2]


def test_compute_level_stats_uses_caller_clock_latency_and_gaps() -> None:
    scenario = Scenario.model_validate(_scenario("faq_hours", "Hours?"))
    record = CallRecord(
        scenario_id="faq_hours",
        session_id="s1",
        caller_voice="am_adam",
        frames=[
            ReceivedFrame(t_ns=100, rms_dbfs=-20.0, n_samples=480, sample_rate=24000),
            ReceivedFrame(t_ns=100 + 20_000_000, rms_dbfs=-20.0, n_samples=480, sample_rate=24000),
            # 60 ms gap between voiced frames: two frames are missing.
            ReceivedFrame(t_ns=100 + 80_000_000, rms_dbfs=-20.0, n_samples=480, sample_rate=24000),
        ],
    )
    stats = compute_level_stats(1, [record], {"faq_hours": scenario})
    assert stats.calls == 1
    assert stats.dropped_frame_rate == pytest.approx(2 / 3)
    assert stats.late_frame_rate is None
    assert stats.host_wait_p95_ms is None
    assert stats.peak_rss_mb is None
    assert any("session stats not reported" in note for note in stats.notes)


def test_parse_levels_and_validation() -> None:
    assert parse_levels("1,4,8") == (1, 4, 8)
    assert parse_levels("4,1,4") == (1, 4)
    with pytest.raises(RunError, match="integers"):
        parse_levels("1,x")
    with pytest.raises(RunError, match="positive"):
        parse_levels("0")

    base = RunOptions(suite="ci")
    validate_options(base)
    with pytest.raises(RunError, match="engines"):
        validate_options(RunOptions(suite="ci", engines="nope"))  # type: ignore[arg-type]
    with pytest.raises(RunError, match="transport"):
        validate_options(RunOptions(suite="ci", transport="nope"))  # type: ignore[arg-type]
    with pytest.raises(RunError, match="--llm"):
        validate_options(RunOptions(suite="ci", llm="nope"))
    assert [parse_on_off("--x", raw) for raw in (None, "on", "off")] == [None, True, False]
    with pytest.raises(RunError, match="--x must be on or off"):
        parse_on_off("--x", "yes")
    with pytest.raises(RunError, match="a phone can't say"):
        validate_options(RunOptions(suite="sip-core", transport="sip", client_aec=False))
    with pytest.raises(RunError, match="caller-hears"):
        validate_options(RunOptions(suite="ci", caller_hears="nope"))  # type: ignore[arg-type]
    with pytest.raises(RunError, match="repeat"):
        validate_options(RunOptions(suite="ci", repeat=0))


def test_cli_argument_validation() -> None:
    result = runner.invoke(duplex_eval_app, ["run", "--suite", "ci", "--sessions", "1,x"])
    assert result.exit_code == 2
    assert "integers" in result.output

    result = runner.invoke(duplex_eval_app, ["run", "--suite", "ci", "--sessions", "0"])
    assert result.exit_code == 2
    assert "positive" in result.output

    result = runner.invoke(duplex_eval_app, ["run", "--suite", "ci", "--engines", "nope"])
    assert result.exit_code == 2
    assert "fake or real" in result.output

    result = runner.invoke(duplex_eval_app, ["run", "--suite", "ci", "--repeat", "0"])
    assert result.exit_code == 2
    assert "repeat" in result.output


def test_cli_missing_suite_errors_clearly() -> None:
    result = runner.invoke(
        duplex_eval_app,
        ["run", "--suite", "no_such_suite", "--transport", "loopback", "--llm", "scripted"],
    )
    assert result.exit_code == 1
    assert "no suite named" in result.output


async def test_fetch_session_stats_reads_the_interface_shape() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "session_id": "s1",
                "ended": True,
                "outbound_frames": 1000,
                "late_frames": 20,
                "late_frame_rate": 0.02,
                "dropped_frames": 10,
                "cleared_frames": 3,
                "host_queue_wait_p95_ms": {"asr": 1.5, "llm": 40.0, "tts": 2.0},
                "loop_lag_p99_ms": 12.5,
                "rss_mb": 512.0,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        stats, error = await fetch_session_stats("http://agent", "s1", client=client)

    assert error is None
    assert stats is not None
    assert stats.outbound_frames == 1000
    assert stats.late_frame_rate == pytest.approx(0.02)
    assert stats.dropped_frame_rate == pytest.approx(10 / 1010)
    assert stats.host_wait_p95_ms == pytest.approx(40.0)
    assert stats.loop_lag_p99_ms == pytest.approx(12.5)
    assert stats.rss_mb == pytest.approx(512.0)


def test_session_stats_carry_the_audio_played_per_turn() -> None:
    payload = {
        "session_id": "s1",
        "turns": [
            {
                "turn_id": 0,
                "frames_out": 50,
                "played_ms": 1000.0,
                "heard_ms": 620.0,
                "loud_ms": 400.0,
            },
            {"turn_id": 2, "frames_out": 5, "played_ms": 100.0},
        ],
    }
    assert SessionRuntimeStats.from_payload(payload).played_ms_by_turn == {0: 1000.0, 2: 100.0}
    # Turn 2 comes from a server from before this field existed.
    assert SessionRuntimeStats.from_payload(payload).heard_ms_by_turn == {0: 620.0}
    assert SessionRuntimeStats.from_payload(payload).loud_ms_by_turn == {0: 400.0}
    # And this one from before there were turns.
    assert SessionRuntimeStats.from_payload({"session_id": "s1"}).played_ms_by_turn == {}


async def test_fetch_session_stats_404_is_a_reported_gap() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "not_found"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        stats, error = await fetch_session_stats("http://agent", "gone", client=client)

    assert stats is None
    assert error is not None
    assert "404" in error


def test_compute_level_stats_prefers_server_counters() -> None:
    from duplex.schemas.scenario import Scenario

    scenario = Scenario.model_validate(
        {
            "id": "faq_hours",
            "family": "faq",
            "caller_voice": "am_adam",
            "max_turns": 4,
            "turns": [{"say": "Hours?"}],
        }
    )
    records = [
        CallRecord(scenario_id="faq_hours", session_id=f"s{i}", caller_voice="am_adam")
        for i in range(2)
    ]
    stats = compute_level_stats(
        2,
        records,
        {"faq_hours": scenario},
        session_stats=[
            SessionRuntimeStats(
                session_id="s0",
                outbound_frames=800,
                late_frames=8,
                late_frame_rate=0.01,
                dropped_frames=2,
                host_queue_wait_p95_ms={"llm": 30.0},
                loop_lag_p99_ms=4.0,
                rss_mb=400.0,
            ),
            SessionRuntimeStats(
                session_id="s1",
                outbound_frames=600,
                late_frames=6,
                late_frame_rate=0.01,
                dropped_frames=0,
                host_queue_wait_p95_ms={"llm": 50.0},
                loop_lag_p99_ms=8.0,
                rss_mb=500.0,
            ),
        ],
    )

    assert stats.late_frame_rate == pytest.approx(14 / 1400)
    assert stats.dropped_frame_rate == pytest.approx(2 / 1402)
    assert stats.host_wait_p95_ms == pytest.approx(50.0)
    assert stats.peak_rss_mb == pytest.approx(500.0)
    assert stats.loop_lag_p99_ms == pytest.approx(8.0)
    assert not stats.notes


def test_gpu_lock_holder_reports_a_held_lock(tmp_path: Path) -> None:
    path = tmp_path / "gpu.lock"
    code = (
        "import sys, time; from pathlib import Path; "
        "from duplex.models.gpu_lock import GpuLock; "
        "lock = GpuLock(Path(sys.argv[1])); lock.acquire(); "
        "print('held', flush=True); time.sleep(30)"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "held"
        assert gpu_lock_holder(path) == child.pid
    finally:
        child.terminate()
        child.wait(timeout=5)
    assert gpu_lock_holder(path) is None


def test_a_level_reports_each_models_wait_and_the_calls_that_completed() -> None:
    def record(session_id: str, ended_reason: str) -> CallRecord:
        return CallRecord(
            scenario_id="x",
            session_id=session_id,
            caller_voice="am_adam",
            ended_reason=ended_reason,
        )

    stats = compute_level_stats(
        2,
        [record("s0", "agent_end_call"), record("s1", "timeout")],
        {},
        session_stats=[
            SessionRuntimeStats(session_id="s0", host_queue_wait_p95_ms={"asr": 5.0, "llm": 30.0}),
            SessionRuntimeStats(session_id="s1", host_queue_wait_p95_ms={"asr": 9.0, "tts": 7.0}),
        ],
    )
    assert stats.completed == 1
    assert stats.wait_p95_ms_by_model == {"asr": 9.0, "llm": 30.0, "tts": 7.0}
    assert stats.as_dict()["wait_p95_ms_by_model"] == {"asr": 9.0, "llm": 30.0, "tts": 7.0}
    lines = runner_module.runtime_table({2: replace(stats, load_avg=(3.25, 17.5))})
    assert lines[0].startswith("| Level | Calls | Completed |")
    assert lines[2].split(" | ")[:3] == ["| 2", "2", "1"]
    assert "asr 9 ms, llm 30 ms, tts 7 ms" in lines[2]
    assert "3.2 -> 17.5" in lines[2]


def test_cli_refuses_to_start_when_the_gpu_lock_is_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import duplex_eval.runner as runner_module

    monkeypatch.setattr(runner_module, "gpu_lock_holder", lambda *_args, **_kwargs: 4242)
    result = runner.invoke(
        duplex_eval_app,
        ["run", "--suite", "ci", "--require-gpu-free", "--transport", "loopback"],
    )

    assert result.exit_code == 3
    assert "gpu.lock is held by pid 4242" in result.output
