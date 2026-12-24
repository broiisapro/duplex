"""``duplex-eval compare``: one column per results folder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from duplex.schemas.eval_summary import EvalSummary
from duplex_eval.cli import app

runner = CliRunner()


def _result(scenario_id: str) -> dict[str, Any]:
    return {"scenario_id": scenario_id, "family": "faq", "success": True}


def _folder(tmp_path: Path, name: str, **changes: Any) -> str:
    data: dict[str, Any] = {
        "run_id": name,
        "git_sha": "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
        "engines": {"asr": "parakeet", "llm": "mlx", "tts": "kokoro"},
        "suite": "full",
        "n_scenarios": 2,
        "n_runs": 2,
        "load_avg": [2.5, 2.0, 1.5],
        "metrics": {"v2v_ms": {"p50": 800.0, "p95": 1200.0, "n": 40}, "task_success_rate": 0.75},
        "per_scenario": [_result("faq_hours"), _result("faq_parking")],
    }
    data.update(changes)
    directory = tmp_path / name
    directory.mkdir(parents=True)
    summary = EvalSummary.model_validate(data)
    (directory / "summary.json").write_text(summary.model_dump_json(), encoding="utf-8")
    return str(directory)


def _rows(output: str) -> dict[str, list[str]]:
    """The table as ``first cell -> the other cells``."""
    cells = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in output.splitlines()
        if line.startswith("| ")
    ]
    return {row[0]: row[1:] for row in cells}


def test_two_folders_give_two_columns(tmp_path: Path) -> None:
    ours = _folder(tmp_path, "ours")
    other = _folder(
        tmp_path,
        "other",
        engines={"asr": "parakeet", "llm": "openai_compat", "tts": "kokoro"},
        metrics={"v2v_ms": {"p50": 950.0, "p95": 1800.0, "n": 40}, "task_success_rate": 0.5},
    )

    result = runner.invoke(app, ["compare", ours, other])

    assert result.exit_code == 0, result.output
    rows = _rows(result.output)
    assert rows[""] == ["ours", "other"]
    assert rows["Language model"] == ["mlx", "openai_compat"]
    assert rows["Commit"] == ["a1b2c3d", "a1b2c3d"]
    assert rows["Load average at start"] == ["2.50 / 2.00 / 1.50"] * 2
    assert rows["Voice-to-voice p50"] == ["800.0 ms", "950.0 ms"]
    assert rows["Task success"] == ["75.0%", "50.0%"]
    assert "like for like" not in result.output


def test_four_folders_give_four_columns_in_the_order_given(tmp_path: Path) -> None:
    names = ["base", "early", "moshi", "agents"]
    folders = [_folder(tmp_path, name) for name in names]

    result = runner.invoke(app, ["compare", *folders])

    assert result.exit_code == 0, result.output
    rows = _rows(result.output)
    assert rows[""] == names
    assert {len(cells) for cells in rows.values()} == {4}


def test_a_metric_one_run_did_not_measure_is_a_dash(tmp_path: Path) -> None:
    measured = _folder(tmp_path, "measured")
    unmeasured = _folder(tmp_path, "unmeasured", metrics={}, load_avg=[])

    result = runner.invoke(app, ["compare", measured, unmeasured])

    assert result.exit_code == 0, result.output
    rows = _rows(result.output)
    assert rows["Voice-to-voice p50"] == ["800.0 ms", "—"]
    assert rows["Task success"] == ["75.0%", "—"]
    assert rows["Load average at start"][1] == "—"


def test_runs_that_are_not_like_for_like_say_so(tmp_path: Path) -> None:
    full = _folder(tmp_path, "full")
    partial = _folder(
        tmp_path,
        "partial",
        sessions=[4],
        n_scenarios=1,
        n_runs=1,
        per_scenario=[_result("faq_hours")],
    )

    result = runner.invoke(app, ["compare", full, partial])

    assert result.exit_code == 0, result.output
    assert "did not play the same calls" in result.output
    assert "different numbers of calls at once" in result.output


def test_folders_with_the_same_name_are_told_apart(tmp_path: Path) -> None:
    first = _folder(tmp_path / "monday", "run")
    second = _folder(tmp_path / "tuesday", "run")

    result = runner.invoke(app, ["compare", first, second])

    assert _rows(result.output)[""] == [first, second]


def test_every_folder_that_cannot_be_read_is_named(tmp_path: Path) -> None:
    good = _folder(tmp_path, "good")
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "summary.json").write_text("{}", encoding="utf-8")

    result = runner.invoke(
        app, ["compare", good, str(tmp_path / "missing"), str(tmp_path / "broken")]
    )

    assert result.exit_code == 1
    assert f"compare: no summary.json in {tmp_path / 'missing'}" in result.stderr
    assert "is not a run summary" in result.stderr
    assert "|" not in result.stdout


def test_one_folder_is_not_a_comparison(tmp_path: Path) -> None:
    result = runner.invoke(app, ["compare", _folder(tmp_path, "alone")])

    assert result.exit_code == 1
    assert "two or more" in result.stderr


def test_a_phone_run_and_a_webrtc_run_give_rows_for_both(tmp_path: Path) -> None:
    engines = {"asr": "parakeet", "llm": "mlx", "tts": "kokoro"}
    webrtc = _folder(tmp_path, "webrtc", suite="sip-core", engines=engines)
    phone = _folder(
        tmp_path,
        "sip",
        suite="sip-core",
        engines={**engines, "transport": "sip"},
        metrics={
            "v2v_ms": {"p50": 900.0, "p95": 1400.0, "n": 40},
            "caller_wer": 0.2,
            "task_success_rate": 0.75,
        },
    )

    result = runner.invoke(app, ["compare", webrtc, phone])

    assert result.exit_code == 0, result.output
    rows = _rows(result.output)
    assert rows["Transport"] == ["livekit", "sip"]
    assert rows["Voice-to-voice p95"] == ["1200.0 ms", "1400.0 ms"]
    assert rows["Caller WER"] == ["—", "20.0%"]
    assert "like for like" not in result.output
