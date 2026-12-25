"""1, 4 and 8 calls at once with the real engines: ``make eval-concurrency``.

The figures only mean something on a quiet computer, and a computer that runs
out of memory halfway spoils them for everyone who uses it. So this command

* doesn't start while the load is high, memory is short, another program uses
  the models, or a server already runs on its ports;
* looks at load and memory every few seconds and stops the calls when memory
  runs short. The levels finished by then are kept in ``partial/``;
* writes ``table.md``: calls, late frames, waiting time per model, memory and
  load, for every finished level.

Exits with 0 when every limit in ``phase1-concurrency.toml`` is met, 1 when one
is missed, 3 when it doesn't start and 4 when it stopped for lack of memory.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import IO, Any, Final

from duplex.config_ports import port_base_from_env, resolve_ports
from duplex_eval.official import Machine, ServiceError, SystemMachine

ROOT: Final = Path(__file__).resolve().parents[1]
LIMITS: Final = ROOT / "evals" / "thresholds" / "phase1-concurrency.toml"

EXIT_PASS: Final = 0
EXIT_MISSED: Final = 1
EXIT_REFUSED: Final = 3
EXIT_NO_MEMORY: Final = 4

GB: Final = 1024**3
#: An idle Mac is at 1 to 3. Above this, something else is working too.
MAX_LOAD: Final = 4.0
#: The three models and eight calls, with room to spare.
MIN_AVAILABLE: Final = 12 * GB
#: Below this the calls are stopped, before the Mac starts to swap.
STOP_BELOW: Final = 2 * GB
#: So many readings in a row must be too low; one can be a moment's peak.
LOW_READINGS: Final = 2
READ_EVERY_S: Final = 5.0
STOP_TIMEOUT_S: Final = 60.0

TITLE: Final = "Calls at once, real engines"
CALLS: Final = ("--suite", "concurrency", "--llm", "mlx")


@dataclass(frozen=True)
class Reading:
    """The computer at one moment of the run."""

    at_s: float
    level: str | None
    load: float
    available: int
    agent_memory: int | None


# --- what the computer says --------------------------------------------------


def available_memory(vm_stat: str) -> int:
    """Memory a program could get right now without anything being swapped out.

    That is what is free and what macOS can drop at once: pages it only keeps
    because they may be needed again and that are also on the disk.
    """
    size = re.search(r"page size of (\d+) bytes", vm_stat)
    if size is None:
        raise ValueError("vm_stat printed no page size")
    pages = 0
    for name in ("Pages free", "Pages speculative", "Pages purgeable", "File-backed pages"):
        count = re.search(rf"^{name}:\s+(\d+)", vm_stat, re.MULTILINE)
        if count is None:
            raise ValueError(f"vm_stat printed no line '{name}'")
        pages += int(count.group(1))
    return pages * int(size.group(1))


def process_memory(pid: int) -> int | None:
    """What Activity Monitor shows for a process, the models on the GPU included."""

    class _Usage(ctypes.Structure):
        _fields_ = (
            ("uuid", ctypes.c_uint8 * 16),
            ("times", ctypes.c_uint64 * 7),
            ("phys_footprint", ctypes.c_uint64),
            ("start_and_exit", ctypes.c_uint64 * 2),
        )

    usage = _Usage()
    library = ctypes.CDLL("/usr/lib/libproc.dylib")
    if library.proc_pid_rusage(pid, 0, ctypes.byref(usage)) != 0:
        return None
    return int(usage.phys_footprint)


def _output(*command: str) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=False).stdout


def read_available() -> int:
    return available_memory(_output("vm_stat"))


def read_agent_memory() -> int | None:
    port = resolve_ports(port_base_from_env()).agent
    pids = _output("lsof", "-nP", f"-tiTCP:{port}", "-sTCP:LISTEN").split()
    return process_memory(int(pids[0])) if pids else None


# --- the run -----------------------------------------------------------------


def refusals(machine: Machine, available: int, out: Path) -> list[str]:
    """Why the run shouldn't start now."""
    reasons: list[str] = []
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        reasons.append(f"{out} is not an empty folder; choose another one with OUT=<folder>")
    reasons.extend(machine.problems())
    holder = machine.gpu_lock_holder()
    if holder is not None:
        reasons.append(f"another program uses the models (pid {holder})")
    load = machine.load_average()[0]
    if load > MAX_LOAD:
        reasons.append(f"the load is {load:.1f}, above {MAX_LOAD:g}")
    if available < MIN_AVAILABLE:
        reasons.append(
            f"{available / GB:.1f} GB of memory is available, less than {MIN_AVAILABLE / GB:g} GB"
        )
    return reasons


def _finished(out: Path) -> dict[str, Any]:
    """The levels finished so far, from the results or the unfinished ones."""
    for path in (out / "concurrency.json", out / "partial" / "concurrency.json"):
        with contextlib.suppress(OSError, ValueError):
            levels: dict[str, Any] = json.loads(path.read_text("utf-8"))["levels"]
            return levels
    return {}


@contextlib.contextmanager
def hears_interrupt() -> Iterator[None]:
    """What is started in here can be stopped with SIGINT.

    A script that starts a command with ``&`` makes it ignore SIGINT, so that a
    Ctrl-C reaches only what runs in front. Everything the command starts would
    ignore it too, also when it comes from ``_stop``.
    """
    before = signal.getsignal(signal.SIGINT)
    if before is not signal.SIG_IGN:
        yield
        return
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, before)


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Stop the calls as Ctrl-C would, so that they hang up first."""
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def watch(
    process: subprocess.Popen[bytes],
    out: Path,
    sessions: Sequence[str],
    read: Callable[[], Reading],
    *,
    every_s: float = READ_EVERY_S,
) -> tuple[list[Reading], bool]:
    """Read the computer until the calls end; ``True`` if memory ended them."""
    readings: list[Reading] = []
    low = 0
    with (out / "machine.jsonl").open("w", encoding="utf-8") as log:
        while True:
            done = _finished(out)
            level = next((level for level in sessions if level not in done), None)
            reading = replace(read(), level=level)
            readings.append(reading)
            log.write(json.dumps(asdict(reading)) + "\n")
            log.flush()
            low = low + 1 if reading.available < STOP_BELOW else 0
            if low >= LOW_READINGS and process.poll() is None:
                _stop(process)
                return readings, True
            try:
                process.wait(timeout=every_s)
            except subprocess.TimeoutExpired:
                continue
            return readings, False


def _figure(value: float | None, unit: str, scale: float = 1.0, digits: int = 0) -> str:
    return "—" if value is None else f"{value * scale:.{digits}f}{unit}"


def table(
    levels: Mapping[str, Any], readings: Sequence[Reading], sessions: Sequence[str]
) -> list[str]:
    """One row per level; a level that didn't finish says so."""
    lines = [
        "| Calls at once | Completed | Late frames | Answer, half / 95 % within "
        "| Wait for speech recognition / language model / voice (95 %) "
        "| Agent's memory, most | Memory available, least | Load, highest |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for level in sessions:
        seen = [reading for reading in readings if reading.level == level]
        used = [reading.agent_memory for reading in seen if reading.agent_memory is not None]
        computer = [
            _figure(max(used, default=None), " GB", 1 / GB, 1),
            _figure(min((r.available for r in seen), default=None), " GB", 1 / GB, 1),
            _figure(max((r.load for r in seen), default=None), "", digits=1),
        ]
        row = levels.get(level)
        if row is None:
            cells = ["not finished", "—", "—", "—"]
        else:
            waits = row.get("wait_p95_ms_by_model") or {}
            cells = [
                f"{row['completed']} of {row['calls']}",
                _figure(row.get("late_frame_rate"), " %", 100, 2),
                f"{_figure(row.get('v2v_p50_ms'), ' ms')} / {_figure(row.get('v2v_p95_ms'), ' ms')}",
                " / ".join(_figure(waits.get(model), " ms") for model in ("asr", "llm", "tts")),
            ]
        lines.append(f"| {' | '.join([level, *cells, *computer])} |")
    return lines


def run(
    out: Path,
    sessions: Sequence[str],
    machine: Machine,
    *,
    title: str = TITLE,
    calls: Sequence[str] = CALLS,
    limits: Path | None = LIMITS,
    available: Callable[[], int] = read_available,
    agent_memory: Callable[[], int | None] = read_agent_memory,
    evals: Sequence[str] = (str(Path(sys.executable).parent / "duplex-eval"),),
    every_s: float = READ_EVERY_S,
) -> int:
    """Check, call, watch, and write the table; returns the exit status.

    ``calls`` are the options of ``duplex-eval run`` that say what is called.
    Without ``limits`` nothing is judged, and a complete run is a pass.
    """
    reasons = refusals(machine, available(), out)
    if reasons:
        for reason in reasons:
            print(f"not starting: {reason}")
        return EXIT_REFUSED

    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    load_before = machine.load_average()
    started = time.monotonic()

    def read() -> Reading:
        now = round(time.monotonic() - started, 1)
        return Reading(now, None, machine.load_average()[0], available(), agent_memory())

    command = [
        *evals,
        *("run", *calls, "--engines", "real"),
        *("--transport", "livekit", "--sessions", ",".join(sessions), "--seed", "1234"),
        *("--out", str(out)),
    ]

    def start(log: IO[bytes]) -> subprocess.Popen[bytes]:
        with hears_interrupt():
            return subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)

    try:
        with (
            machine.services(logs) as settings,
            (logs / "run.log").open("wb") as log,
            start(log) as process,
        ):
            try:
                with contextlib.suppress(FileNotFoundError):
                    # Keeps the Mac awake for as long as the calls run.
                    subprocess.Popen(["caffeinate", "-i", "-w", str(process.pid)])
                readings, no_memory = watch(process, out, sessions, read, every_s=every_s)
            finally:
                _stop(process)
    except ServiceError as error:
        print(f"the run broke off: {error}")
        return EXIT_MISSED

    lines = [
        f"# {title}",
        "",
        f"- Commit: `{machine.commit()}`",
        f"- Agent settings: `{settings or 'not recorded'}`",
        f"- Load before the start: {' / '.join(f'{load:.2f}' for load in load_before)} "
        "(1, 5, 15 min)",
        "",
        *table(_finished(out), readings, sessions),
        "",
    ]
    if no_memory:
        lines += [
            f"**Stopped: less than {STOP_BELOW / GB:g} GB of memory was available.** "
            "The finished levels are in `partial/`.",
            "",
        ]
        code = EXIT_NO_MEMORY
    elif not (out / "summary.json").is_file():
        lines += [f"**The run broke off (exit {process.returncode}); see `logs/run.log`.**", ""]
        code = EXIT_MISSED
    elif limits is None:
        code = EXIT_PASS
    else:
        judged = subprocess.run(
            [*evals, "check", str(out / "summary.json"), "--thresholds", str(limits)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        lines += ["```", judged.stdout.strip() or judged.stderr.strip(), "```", ""]
        code = EXIT_PASS if judged.returncode == 0 else EXIT_MISSED
    text = "\n".join(lines)
    (out / "table.md").write_text(text, encoding="utf-8")
    print(text)
    return code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="1, 4 and 8 calls at once with the real engines")
    parser.add_argument("--out", type=Path, default=ROOT / "evals" / "results" / "p1-conc")
    parser.add_argument("--sessions", default="1,4,8")
    arguments = parser.parse_args(argv)
    # The benchmark clips of the official run aren't needed here.
    machine = SystemMachine(dataset_problem=lambda: None)
    return run(arguments.out.resolve(), arguments.sessions.split(","), machine)


if __name__ == "__main__":
    sys.exit(main())
