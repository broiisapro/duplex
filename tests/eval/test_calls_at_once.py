"""``make eval-concurrency``: when it starts, when it stops, and its table."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import signal
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
GB = 1024**3


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "calls_at_once", ROOT / "scripts" / "calls_at_once.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = _load()


class QuietMachine:
    """A computer on which nothing else runs, unless a test says so."""

    def __init__(self, load: float = 1.5, holder: int | None = None) -> None:
        self.load, self.holder = load, holder
        self.running = False

    def load_average(self) -> tuple[float, float, float]:
        return (self.load, self.load, self.load)

    def gpu_lock_holder(self) -> int | None:
        return self.holder

    def problems(self) -> list[str]:
        return []

    def commit(self) -> str:
        return "abc123"

    @contextlib.contextmanager
    def services(self, log_dir: Path) -> Iterator[str | None]:
        self.running = True
        try:
            yield "settings"
        finally:
            self.running = False

    def run(self, argv: Sequence[str], stdout: Path, stderr: Path) -> int:
        raise AssertionError("not used")


#: Stands in for ``duplex-eval``: finishes one level, then either the rest or nothing.
FAKE_EVAL = """
import json, pathlib, sys, time
if sys.argv[2] == "check":
    print("THRESHOLDS: PASS"); sys.exit(0)
stuck = sys.argv[1] == "stuck"
out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1])
level = {"calls": 8, "completed": 8, "late_frame_rate": 0.0012, "v2v_p50_ms": 700.4,
         "v2v_p95_ms": 900, "wait_p95_ms_by_model": {"asr": 5, "llm": 40, "tts": 12}}
part = out / "partial"; part.mkdir()
(part / "concurrency.json").write_text(json.dumps({"levels": {"1": level}}))
try:
    time.sleep(60 if stuck else 0.3)
except KeyboardInterrupt:
    (out / "hung-up").touch(); sys.exit(130)
done = {"1": level, "4": {**level, "calls": 32, "completed": 31, "late_frame_rate": None}}
(out / "concurrency.json").write_text(json.dumps({"levels": done}))
(out / "summary.json").write_text("{}")
"""


@pytest.fixture
def evals(tmp_path: Path) -> list[str]:
    path = tmp_path / "fake_eval.py"
    path.write_text(FAKE_EVAL, encoding="utf-8")
    return [sys.executable, str(path)]


@pytest.mark.parametrize(
    ("load", "holder", "free_gb", "reason"),
    [
        (4.5, None, 20, "the load is 4.5"),
        (1.0, 77, 20, "another program uses the models"),
        (1.0, None, 11, "11.0 GB of memory is available"),
    ],
)
def test_a_busy_computer_is_left_alone(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    load: float,
    holder: int | None,
    free_gb: int,
    reason: str,
) -> None:
    out = tmp_path / "out"
    code = script.run(out, ["1"], QuietMachine(load, holder), available=lambda: free_gb * GB)
    assert code == 3
    assert reason in capsys.readouterr().out
    assert not out.exists()


def test_results_of_another_run_are_not_touched(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text("{}")
    code = script.run(tmp_path, ["1"], QuietMachine(), available=lambda: 20 * GB)
    assert code == 3
    assert [path.name for path in tmp_path.iterdir()] == ["summary.json"]


def test_the_table_has_calls_waits_and_the_computer(tmp_path: Path, evals: list[str]) -> None:
    out, machine = tmp_path / "out", QuietMachine(2.5)
    code = script.run(
        out,
        ["1", "4"],
        machine,
        available=lambda: 14 * GB,
        agent_memory=lambda: 5 * GB,
        evals=[*evals, "well"],
        every_s=0.1,
    )
    assert code == 0
    assert not machine.running
    page = (out / "table.md").read_text("utf-8")
    assert "8 of 8 | 0.12 % | 700 ms / 900 ms | 5 ms / 40 ms / 12 ms" in page
    assert "31 of 32 | — |" in page
    assert "| 5.0 GB | 14.0 GB | 2.5 |" in page
    assert "THRESHOLDS: PASS" in page


@pytest.fixture(params=["in front", "in the background"])
def started(request: pytest.FixtureRequest) -> Iterator[None]:
    """A shell script starts a command with ``&`` so that it ignores Ctrl-C."""
    ignores = request.param == "in the background"
    before = signal.signal(signal.SIGINT, signal.SIG_IGN if ignores else signal.default_int_handler)
    yield
    # Asking for a stop must not change how the command itself takes a Ctrl-C.
    kept = signal.signal(signal.SIGINT, before)
    assert (kept == signal.SIG_IGN) == ignores


@pytest.mark.usefixtures("started")
def test_short_memory_stops_the_calls_and_keeps_what_is_finished(
    tmp_path: Path, evals: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "STOP_TIMEOUT_S", 5.0)
    out, machine = tmp_path / "out", QuietMachine()

    def available() -> int:
        # Short from the moment the first level is done.
        return GB if (out / "partial" / "concurrency.json").exists() else 14 * GB

    code = script.run(
        out,
        ["1", "4"],
        machine,
        available=available,
        agent_memory=lambda: None,
        evals=[*evals, "stuck"],
        every_s=0.1,
    )
    assert code == 4
    assert not machine.running
    assert (out / "hung-up").exists(), "the calls must be able to hang up"
    page = (out / "table.md").read_text("utf-8")
    assert "8 of 8" in page
    assert "| 4 | not finished |" in page
    assert "Stopped: less than 2 GB" in page


def test_one_low_reading_does_not_stop_the_calls(tmp_path: Path) -> None:
    import subprocess

    readings: Iterator[int] = iter([1, 14, 1, 14])

    def read() -> Any:
        return script.Reading(0.0, None, 1.0, next(readings, 14) * GB, None)

    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1)"]) as process:
        seen, no_memory = script.watch(process, tmp_path, ["1"], read, every_s=0.1)
    assert not no_memory
    assert process.returncode == 0
    lines = (tmp_path / "machine.jsonl").read_text("utf-8").splitlines()
    assert len(lines) == len(seen)
    assert json.loads(lines[0])["level"] == "1"


def test_available_memory_counts_what_macos_can_drop_at_once() -> None:
    text = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                     7561.
Pages inactive:                               411094.
Pages speculative:                              2764.
Pages purgeable:                                  10.
File-backed pages:                            200000.
"""
    assert script.available_memory(text) == (7561 + 2764 + 10 + 200000) * 16384


@pytest.mark.skipif(sys.platform != "darwin", reason="reads macOS's own counters")
def test_this_mac_answers() -> None:
    import os

    assert script.read_available() > 0
    memory = script.process_memory(os.getpid())
    assert memory is not None
    assert 10 * 1024**2 < memory < 10 * GB
