"""``duplex-eval soak``: call after call on one server, watching what grows.

The server is a fake with counters of its own, and every call takes 20 seconds
on a clock that only these calls move, so a half-hour soak takes no time.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from duplex_eval.cli.soak import soak_command
from duplex_eval.metrics import measure_call
from duplex_eval.records import CallRecord
from duplex_eval.soak import (
    CallOutcome,
    Sample,
    SoakError,
    SoakResult,
    judge_call,
    run_soak,
    write_soak,
)


@dataclass
class FakeServer:
    """A server that grows by a fixed amount with every call."""

    memory_mb: float = 0.0
    files: float = 0.0
    tasks: float = 0.0
    late: float = 0.0
    #: Every n-th call never ends.
    keeps_every: int = 0
    #: Every n-th call breaks.
    breaks_every: int = 0
    seconds: float = 0.0
    calls: int = 0
    active: int = 0
    samples_with_open_calls: int = 0
    down_after: int | None = None
    noise: list[int] = field(default_factory=lambda: [0, 1, 0, 2, 1, 0, 1])

    def now_ns(self) -> int:
        return round(self.seconds * 1e9)

    async def sleep(self, seconds: float) -> None:
        self.seconds += seconds

    async def call(self, index: int) -> CallOutcome:
        assert index == self.calls
        self.calls += 1
        self.seconds += 20.0
        if self.keeps_every and self.calls % self.keeps_every == 0:
            self.active += 1
        broken = bool(self.breaks_every and self.calls % self.breaks_every == 0)
        return CallOutcome(
            error="CallerError: no room" if broken else None,
            late_frames=round(self.late * self.calls),
            outbound_frames=1000,
        )

    async def health(self) -> dict[str, Any] | None:
        if self.down_after is not None and self.calls >= self.down_after:
            return None
        warm = min(self.calls, 5)
        jitter = self.noise[self.calls % len(self.noise)]
        return {
            "sessions": {"active": self.active},
            "runtime": {
                # The peak: it rises a little at first and then stays.
                "rss_mb": 300.0 + 4.0 * warm + self.memory_mb * self.calls,
                "open_files": 15 + 5 * warm + jitter + int(self.files * self.calls),
                "tasks": 8 + jitter + int(self.tasks * self.calls),
                "loop_lag_p99_ms": 2.0,
            },
        }


async def soak(server: FakeServer, minutes: float = 30.0) -> SoakResult:
    return await run_soak(minutes, call=server.call, health=server.health, clock=server)


async def test_a_healthy_server_passes_and_is_sampled_every_minute() -> None:
    server = FakeServer()
    result = await soak(server)
    assert result.leaks == []
    assert result.exit_code == 0
    assert result.calls == server.calls >= 90
    assert 28 <= len(result.samples) <= 31
    # The first sample waits until the warm-up calls are done.
    assert result.samples[0].calls == 5
    gaps = [b.minute - a.minute for a, b in zip(result.samples, result.samples[1:], strict=False)]
    assert all(0.99 < gap < 1.5 for gap in gaps)


@pytest.mark.parametrize(
    ("leak", "name"),
    [
        ({"memory_mb": 1.0}, "memory"),
        ({"files": 1.0}, "open files"),
        ({"files": 0.1}, "open files"),
        ({"tasks": 1.0}, "tasks"),
        ({"late": 1.0}, "late frames"),
    ],
)
async def test_a_planted_leak_is_caught_and_named(leak: dict[str, Any], name: str) -> None:
    result = await soak(FakeServer(**leak))
    assert [trend.name for trend in result.leaks] == [name]
    assert result.exit_code == 1
    assert any(line.startswith(f"LEAK {name}:") for line in result.lines())


def _files(kept_per_round: int, phase: int = 0) -> SoakResult:
    """Three files a call, closed together once in 12 calls, but for some that are kept.

    This is what the server did in the first half-hour soak, with three kept.
    """
    samples = []
    for minute in range(3, 30):
        calls = minute * 2
        files = 30 + 3 * ((calls + phase) % 12) + kept_per_round * ((calls + phase) // 12)
        samples.append(Sample(float(minute), calls, 230.0, files, 4, 0.0))
    return SoakResult(minutes=30, calls=60, samples=samples)


@pytest.mark.parametrize("phase", range(12))
def test_files_that_are_closed_late_are_no_leak(phase: int) -> None:
    result = _files(kept_per_round=0, phase=phase)
    assert result.leaks == []
    assert result.trends[1].rise == 0


@pytest.mark.parametrize("phase", range(12))
def test_files_that_are_kept_show_between_those_closed_late(phase: int) -> None:
    assert [leak.name for leak in _files(kept_per_round=3, phase=phase).leaks] == ["open files"]


def test_one_step_up_that_stays_is_no_leak() -> None:
    samples = [
        Sample(float(minute), minute * 2, 230.0 if minute < 14 else 290.0, 40, 4, 0.0)
        for minute in range(3, 30)
    ]
    assert SoakResult(minutes=30, calls=60, samples=samples).leaks == []


async def test_a_call_that_never_ends_is_a_leak() -> None:
    result = await soak(FakeServer(keeps_every=40))
    assert result.open_calls == 1
    assert result.exit_code == 1
    # It stops there: what is still open would hide in every later sample.
    assert result.calls == 40
    assert any("1 call still open" in line for line in result.lines())


async def test_a_broken_call_fails_the_soak() -> None:
    result = await soak(FakeServer(breaks_every=30))
    assert result.leaks == []
    assert len(result.errors) == result.calls // 30
    assert result.exit_code == 1
    assert any("no room" in line for line in result.lines())


def _record(ended: str, *errors: str) -> CallRecord:
    return CallRecord(
        scenario_id="faq_hours",
        session_id="s1",
        caller_voice="fake",
        ended_reason=ended,
        errors=list(errors),
    )


def test_a_call_is_judged_by_its_end_and_its_numbers() -> None:
    good = judge_call(_record("completed"), frames=(3, 900))
    assert good == CallOutcome(late_frames=3, outbound_frames=900)
    cut = judge_call(_record("timeout", "no answer"), frames=(3, 900))
    assert cut.error == "faq_hours: timeout: no answer"
    assert cut.late_frames == 3


@pytest.mark.parametrize("ended", ["session_error", "transport_error", "crashed"])
def test_a_call_is_broken_when_the_scoring_says_so(ended: str) -> None:
    assert measure_call(_record(ended)).session_leak
    assert judge_call(_record(ended), frames=(0, 900)).error == f"faq_hours: {ended}"


def test_a_call_whose_numbers_are_missing_is_broken_not_on_time() -> None:
    lost = judge_call(_record("completed"), frames=None, why="HTTP 404")
    assert lost.error == "faq_hours: no numbers from the server: HTTP 404"


async def test_a_server_that_goes_away_stops_the_soak() -> None:
    with pytest.raises(SoakError, match="after 12 calls"):
        await soak(FakeServer(down_after=12))


async def test_a_soak_too_short_to_judge_does_not_start() -> None:
    server = FakeServer()
    with pytest.raises(SoakError, match="at least"):
        await soak(server, minutes=5)
    assert server.calls == 0


async def test_the_numbers_are_written_down(tmp_path: Path) -> None:
    result = await soak(FakeServer(files=1.0))
    data = json.loads(write_soak(result, tmp_path / "soak").read_text(encoding="utf-8"))
    assert data["calls"] == result.calls
    assert data["leaks"] == ["open files"]
    assert len(data["samples"]) == len(result.samples)
    assert data["trends"]["open files"]["rise"] > data["trends"]["open files"]["limit"]


def test_soak_without_a_server_says_how_to_start_one() -> None:
    app = typer.Typer()
    app.command()(soak_command)
    result = CliRunner().invoke(app, ["--minutes", "10", "--agent-url", "http://127.0.0.1:1"])
    assert result.exit_code == 2
    assert "duplex serve" in result.stderr


def test_soak_imports_nothing_heavy() -> None:
    code = (
        "import sys, duplex_eval.cli.soak\n"
        "heavy = {'numpy', 'mlx', 'mlx_lm', 'livekit', 'onnxruntime'} & set(sys.modules)\n"
        "assert not heavy, heavy\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
