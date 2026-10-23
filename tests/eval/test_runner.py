"""`duplex-eval run`: suite execution, result files, concurrency and arguments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from duplex.core.types import Done, TextDelta
from duplex.schemas.scenario import Scenario
from duplex.testing.fakes import ScriptedProvider
from duplex_eval.cli import app as duplex_eval_app
from duplex_eval.loopback_caller import LoopbackEngines, fake_engines_for
from duplex_eval.records import CallRecord, ReceivedFrame
from duplex_eval.runner import (
    RunError,
    RunOptions,
    compute_level_stats,
    load_suite_plan,
    parse_levels,
    run_suite,
    validate_options,
)
from duplex_eval.synth import FakeCallerSynth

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
    # Per-scenario SessionStats.n carries the level for the check command.
    assert {row.sessions.n for row in result.summary.per_scenario} == {1, 2}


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
    assert any("late_frame_rate" in note for note in stats.notes)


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
