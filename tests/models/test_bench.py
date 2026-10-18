"""``duplex models bench``: parsing, statistics, lock discipline (no MLX)."""

from __future__ import annotations

import re

import pytest
from typer.testing import CliRunner

from duplex.cli import app as duplex_app
from duplex.models import bench

runner = CliRunner()
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def plain(text: str) -> str:
    """Help output without ANSI colour: Rich forces colour when CI=true is set."""
    return _ANSI_RE.sub("", text)


def test_parse_engines_trims_and_lowercases() -> None:
    assert bench.parse_engines(" Kokoro , parakeet ,qwen ") == ["kokoro", "parakeet", "qwen"]
    assert bench.parse_engines("") == []


def test_parse_engines_rejects_unknown_names() -> None:
    with pytest.raises(bench.BenchError, match="unknown engines: whisper"):
        bench.parse_engines("kokoro,whisper")


def test_median_p95_uses_nearest_rank() -> None:
    median, p95 = bench.median_p95([10.0, 20.0, 30.0, 40.0, 100.0])
    assert median == 30.0
    assert p95 == 100.0
    median, p95 = bench.median_p95([5.0])
    assert (median, p95) == (5.0, 5.0)
    with pytest.raises(bench.BenchError):
        bench.median_p95([])


class RecordingLock:
    """Stand-in for GpuLock that records how often it was entered."""

    entered = 0

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def __enter__(self) -> RecordingLock:
        type(self).entered += 1
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_qwen_only_run_skips_without_taking_the_gpu_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bench, "qwen_provider_class", lambda: None)
    monkeypatch.setattr(bench, "GpuLock", RecordingLock)
    RecordingLock.entered = 0
    lines: list[str] = []
    code = bench.run_bench("qwen", runs=3, out=lines.append)
    assert code == 0
    assert RecordingLock.entered == 0
    assert any("qwen: skipped" in line for line in lines)
    assert any("load_avg" in line for line in lines)


def test_engine_runs_happen_under_the_gpu_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bench, "parse_engines", lambda value: ["kokoro"])

    async def fake_kokoro(runs: int) -> str:
        return f"kokoro: fake (n={runs})"

    monkeypatch.setattr(bench, "bench_kokoro", fake_kokoro)
    monkeypatch.setattr(bench, "GpuLock", RecordingLock)
    RecordingLock.entered = 0
    lines: list[str] = []
    bench.run_bench("kokoro", runs=2, out=lines.append)
    assert RecordingLock.entered == 1
    assert "kokoro: fake (n=2)" in lines


def test_run_bench_rejects_non_positive_runs() -> None:
    with pytest.raises(bench.BenchError, match="runs"):
        bench.run_bench("kokoro", runs=0)


def test_bench_cli_is_registered_and_fails_cleanly() -> None:
    result = runner.invoke(duplex_app, ["models", "bench", "--help"])
    assert result.exit_code == 0, result.output
    assert "--engines" in plain(result.output)
    assert "--runs" in plain(result.output)

    result = runner.invoke(duplex_app, ["models", "bench", "--engines", "nope"])
    assert result.exit_code == 1
    assert "models: FAIL" in plain(result.stderr)
