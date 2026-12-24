"""Every published number from one run: ``duplex-eval official``.

The run is a fixed list of ``duplex-eval`` commands (:func:`plan_steps`), each
in its own process against a clinic and a real-engine agent that this module
starts and stops.  It ends with one page, ``OFFICIAL.md``, that says PASS or
FAIL for every limit and records what the numbers were measured on: commit,
agent settings and load averages.  A missed limit is written down as missed and
the remaining steps still run.

The numbers are only worth publishing from a quiet machine, so the run refuses
to start while another process holds the GPU lock or the load is high.
Everything that touches the machine goes through :class:`Machine`.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Any, Final, Protocol

from duplex.config_ports import Ports, port_base_from_env, resolve_ports

__all__ = [
    "EXIT_FAIL",
    "EXIT_PASS",
    "EXIT_REFUSED",
    "MAX_LOAD",
    "PAGE_NAME",
    "Machine",
    "ServiceError",
    "Step",
    "SystemMachine",
    "describe_plan",
    "plan_steps",
    "run_official",
]

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
PAGE_NAME: Final = "OFFICIAL.md"

EXIT_PASS: Final = 0
EXIT_FAIL: Final = 1
EXIT_REFUSED: Final = 3

#: Above this one-minute load average the machine is not quiet enough.
MAX_LOAD: Final = 2.0

_SEED: Final = "1234"
_ASR_CLIPS: Final = 200
_DATASET: Final = "librispeech-test-clean"
#: The calendar the scenarios are written against (as ``make eval-full`` sets it).
_CLINIC_TODAY: Final = "2026-11-02"

#: Lines of a step's output that are its result.
_RESULT_PREFIXES: Final = ("SUITE ", "ASR-BENCH:", "ROUNDTRIP:", "THRESHOLDS")

_STOP_TIMEOUT_S: Final = 30.0


class ServiceError(RuntimeError):
    """The clinic or the agent did not come up."""


@dataclass(frozen=True)
class Step:
    """One ``duplex-eval`` command of the run.

    A step that ``measures`` produces results for a later step to judge, so a
    scenario that failed in it (exit 1) does not fail the step itself.  Any
    other step passes exactly when its command exits 0.
    """

    key: str
    title: str
    argv: tuple[str, ...]
    measures: bool = False
    #: A file the step must leave behind.
    makes: Path | None = None
    #: A file an earlier step must have left behind, or the step is not run.
    needs: Path | None = None
    #: ``(option, file)``: passed only when the file exists.
    extra: tuple[str, Path] | None = None

    def command(self) -> tuple[str, ...]:
        """The arguments to run now, with the optional file if it is there."""
        if self.extra is not None and self.extra[1].is_file():
            return (*self.argv, self.extra[0], str(self.extra[1]))
        return self.argv


@dataclass(frozen=True)
class _Result:
    step: Step
    status: str
    load: float | None = None
    lines: tuple[str, ...] = ()
    output: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("PASS", "DONE")


class Machine(Protocol):
    """What the run needs from the computer it measures."""

    def load_average(self) -> tuple[float, float, float]: ...

    def gpu_lock_holder(self) -> int | None: ...

    def problems(self) -> list[str]:
        """Reasons the run cannot work at all, such as LiveKit not running."""
        ...

    def commit(self) -> str: ...

    def services(self, log_dir: Path) -> contextlib.AbstractContextManager[str | None]:
        """Run the clinic and the agent; yields the agent settings' SHA-256."""
        ...

    def run(self, argv: Sequence[str], stdout: Path, stderr: Path) -> int:
        """Run ``duplex-eval <argv>``, writing its two streams to files."""
        ...


def plan_steps(out: Path) -> tuple[Step, ...]:
    """The run's commands, in order, writing below ``out``."""
    full = out / "full"
    concurrency = out / "concurrency"
    asr_bench = out / "asr-bench.json"
    thresholds = REPO_ROOT / "evals" / "thresholds"

    def suite(name: str, sessions: str, into: Path) -> tuple[str, ...]:
        return (
            "run",
            *("--suite", name),
            *("--engines", "real"),
            *("--llm", "mlx"),
            *("--transport", "livekit"),
            *("--sessions", sessions),
            *("--seed", _SEED),
            *("--out", str(into)),
        )

    def check(run_dir: Path, limits: str) -> tuple[str, ...]:
        return ("check", str(run_dir / "summary.json"), "--thresholds", str(thresholds / limits))

    return (
        Step(
            "full",
            "Full suite, one call at a time",
            suite("full", "1", full),
            measures=True,
            makes=full / "summary.json",
        ),
        Step(
            "concurrency",
            "1, 4 and 8 calls at once",
            suite("concurrency", "1,4,8", concurrency),
            measures=True,
            makes=concurrency / "summary.json",
        ),
        Step(
            "asr-bench",
            f"LibriSpeech, {_ASR_CLIPS} clips at real speed",
            (
                "asr-bench",
                *("--dataset", _DATASET),
                *("--n", str(_ASR_CLIPS)),
                *("--seed", _SEED),
                *("--max-wer", "0.08"),
                *("--out", str(asr_bench)),
            ),
            makes=asr_bench,
        ),
        Step(
            "roundtrip",
            "Agent audio through LiveKit and back",
            (
                "roundtrip",
                *("--transport", "livekit"),
                *("--engines", "real"),
                *("--out", str(out / "roundtrip")),
            ),
        ),
        Step(
            "check-full",
            "Limits: full suite",
            check(full, "phase1.toml"),
            needs=full / "summary.json",
        ),
        Step(
            "check-concurrency",
            "Limits: calls at once",
            check(concurrency, "phase1-concurrency.toml"),
            needs=concurrency / "summary.json",
        ),
        Step(
            "readme-table",
            "README tables",
            ("report", str(full), "--readme", "--budget"),
            measures=True,
            needs=full / "summary.json",
            extra=("--asr-bench", asr_bench),
        ),
    )


def describe_plan(out: Path) -> list[str]:
    """What a run would do, for ``--dry-run``."""
    out = Path(out).resolve()
    lines = [
        "Start: clinic (seed 1234) and agent with real engines.",
        *(
            f"{number}. {step.title}: duplex-eval {' '.join(step.argv)}"
            + (f" [{step.extra[0]} {step.extra[1]}]" if step.extra else "")
            for number, step in enumerate(plan_steps(out), start=1)
        ),
        "Stop: the clinic and agent started above.",
        f"Write: {out / PAGE_NAME}",
    ]
    return lines


def _refusals(machine: Machine, out: Path, *, force: bool) -> tuple[list[str], list[str]]:
    """``(reasons to refuse, warnings overridden by --force)``."""
    reasons: list[str] = []
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        # Results of an earlier run must never be judged as this one's.
        reasons.append(f"{out} is not an empty folder; choose a new one")
    reasons.extend(machine.problems())

    busy: list[str] = []
    holder = machine.gpu_lock_holder()
    if holder is not None:
        who = f"pid {holder}" if holder > 0 else "an unknown process"
        busy.append(f"the GPU lock is held by {who}")
    load = machine.load_average()[0]
    if load > MAX_LOAD:
        busy.append(f"the load average is {load:.2f}, above {MAX_LOAD:g}")
    if force:
        return reasons, busy
    return reasons + busy, []


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def _run_step(machine: Machine, step: Step, logs: Path) -> _Result:
    if step.needs is not None and not step.needs.is_file():
        return _Result(step, "NOT RUN", lines=(f"there is no {step.needs.name} to read",))
    load = machine.load_average()[0]
    stdout, stderr = logs / f"{step.key}.out", logs / f"{step.key}.log"
    code = machine.run(step.command(), stdout, stderr)
    output = _read(stdout)
    lines = tuple(line for line in output.splitlines() if line.startswith(_RESULT_PREFIXES))

    made = step.makes is None or step.makes.is_file()
    if step.measures:
        passed = made and (code == 0 or (code == 1 and step.makes is not None))
        status = "DONE" if passed else "FAIL"
    else:
        status = "PASS" if made and code == 0 else "FAIL"
    if status == "FAIL" and not lines:
        errors = _read(stderr).strip().splitlines()
        lines = (f"exit {code}" + (f": {errors[-1]}" if errors else ""),)
    return _Result(step, status, load=load, lines=lines, output=output)


def _load_text(load: Sequence[float]) -> str:
    return " / ".join(f"{value:.2f}" for value in load) + " (1, 5, 15 min)"


def _page(
    *,
    out: Path,
    results: Sequence[_Result],
    commit: str,
    fingerprint: str | None,
    started: str,
    finished: str,
    load_start: Sequence[float],
    load_end: Sequence[float],
    forced: Sequence[str],
    problem: str | None,
) -> str:
    passed = problem is None and all(result.ok for result in results)
    lines = [
        "# Official numbers",
        "",
        f"**Result: {'PASS' if passed else 'FAIL'}**",
        "",
        f"- Commit: `{commit}`",
        f"- Agent settings: {f'`{fingerprint}`' if fingerprint else 'not recorded'}",
        f"- Started: {started}. Finished: {finished}.",
        f"- Load average at start: {_load_text(load_start)}",
        f"- Load average at end: {_load_text(load_end)}",
    ]
    if forced:
        lines.append(f"- **Started with `--force`**, although {' and '.join(forced)}.")
    if problem:
        lines.extend(["", f"**The run stopped: {problem}**"])

    lines.extend(["", "## Steps", "", "| Step | Result | Load before (1 min) |", "|---|---|---|"])
    for result in results:
        load = "—" if result.load is None else f"{result.load:.2f}"
        lines.append(f"| {result.step.title} | {result.status} | {load} |")

    lines.extend(["", "## What each step said", ""])
    for result in results:
        if result.lines:
            lines.append(f"- {result.step.title}:")
            lines.extend(f"  - {line}" for line in result.lines)

    # Shown even when the step failed: the figures say by how much.
    tables = next((r for r in results if r.step.key == "readme-table" and r.output.strip()), None)
    if tables is not None:
        lines.extend(["", "## README tables", "", tables.output.strip()])

    lines.extend(
        [
            "",
            "## How to repeat",
            "",
            f"`uv run duplex-eval official --out <new folder>` after `make infra-up`. "
            f"Each step's output is in `{out.name}/logs/`.",
            "",
        ]
    )
    return "\n".join(lines)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def run_official(
    out: Path,
    machine: Machine,
    *,
    force: bool = False,
    echo: Callable[[str], None] = print,
) -> int:
    """Run every step and write the page; returns the command's exit status."""
    out = Path(out).resolve()
    reasons, forced = _refusals(machine, out, force=force)
    if reasons:
        for reason in reasons:
            echo(f"official: not starting: {reason}")
        return EXIT_REFUSED

    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    steps = plan_steps(out)
    results: list[_Result] = []
    commit = machine.commit()
    fingerprint: str | None = None
    started = _now()
    load_start = machine.load_average()
    problem: str | None = "it did not finish (interrupted, or it crashed)"
    try:
        with machine.services(logs) as fingerprint_of_agent:
            fingerprint = fingerprint_of_agent
            for number, step in enumerate(steps, start=1):
                echo(f"official: {number}/{len(steps)} {step.title}")
                result = _run_step(machine, step, logs)
                echo(f"official: {number}/{len(steps)} {result.status}")
                results.append(result)
        problem = None
    except ServiceError as error:
        problem = str(error)
    finally:
        # Written however the run ends, so that a partial run is never mistaken
        # for a whole one.
        results.extend(_Result(step, "NOT RUN") for step in steps[len(results) :])
        page = out / PAGE_NAME
        page.write_text(
            _page(
                out=out,
                results=results,
                commit=commit,
                fingerprint=fingerprint,
                started=started,
                finished=_now(),
                load_start=load_start,
                load_end=machine.load_average(),
                forced=forced,
                problem=problem,
            ),
            encoding="utf-8",
        )
        echo(f"official: wrote {page}")
    return EXIT_PASS if problem is None and all(r.ok for r in results) else EXIT_FAIL


# --- the real machine -------------------------------------------------------


def _listening(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def _get_json(url: str) -> Any:
    """The decoded answer of ``url``, or ``None`` while it does not answer."""
    try:
        with urllib.request.urlopen(url, timeout=2.0) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


def _missing_dataset() -> str | None:
    """Why the LibriSpeech clips cannot be benchmarked, if they cannot."""
    from duplex_eval.datasets import DatasetError, load_manifest

    pull = f"run `uv run duplex-eval datasets pull {_DATASET}` first"
    try:
        clips = len(load_manifest(_DATASET).utterances)
    except DatasetError as error:
        return f"{error}; {pull}"
    if clips < _ASR_CLIPS:
        return f"the {_DATASET} cache holds {clips} clips, not {_ASR_CLIPS}; {pull}"
    return None


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Stop a process this module started, and no other."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=_STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _raise_interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


class SystemMachine:
    """This computer: real processes on the ports of ``DUPLEX_PORT_BASE``."""

    def __init__(
        self,
        *,
        ports: Ports | None = None,
        clinic_command: Sequence[str] | None = None,
        agent_command: Sequence[str] | None = None,
        eval_command: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        start_timeout_s: float = 300.0,
        dataset_problem: Callable[[], str | None] = _missing_dataset,
    ) -> None:
        scripts = Path(sys.executable).parent
        self._ports = ports or resolve_ports(port_base_from_env())
        self._clinic = list(clinic_command or (str(scripts / "clinic"), "serve", "--seed", _SEED))
        self._agent = list(agent_command or (str(scripts / "duplex"), "serve", "--engines", "real"))
        self._eval = list(eval_command or (str(scripts / "duplex-eval"),))
        self._env = {
            **(os.environ if env is None else env),
            "CLINIC_ADMIN": "1",
            "CLINIC_TODAY": _CLINIC_TODAY,
        }
        self._start_timeout_s = start_timeout_s
        self._dataset_problem = dataset_problem

    def load_average(self) -> tuple[float, float, float]:
        return os.getloadavg()

    def gpu_lock_holder(self) -> int | None:
        from duplex_eval.runner import gpu_lock_holder

        return gpu_lock_holder()

    def problems(self) -> list[str]:
        problems: list[str] = []
        if not _listening(self._ports.livekit_signal):
            problems.append(
                f"LiveKit is not listening on port {self._ports.livekit_signal}; "
                "run `make infra-up` first"
            )
        for name, port in (("agent", self._ports.agent), ("clinic", self._ports.clinic)):
            if _listening(port):
                # Numbers from a server this run did not start could be anything.
                problems.append(f"something already listens on the {name} port {port}; stop it")
        dataset = self._dataset_problem()
        if dataset:
            problems.append(dataset)
        return problems

    def commit(self) -> str:
        def git(*args: str) -> str:
            proc = subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
            )
            return proc.stdout.strip() if proc.returncode == 0 else ""

        sha = git("rev-parse", "HEAD") or "unknown"
        return f"{sha} with uncommitted changes" if git("status", "--porcelain") else sha

    def _start(self, command: Sequence[str], log: IO[bytes]) -> subprocess.Popen[bytes]:
        try:
            return subprocess.Popen(
                list(command), cwd=REPO_ROOT, env=self._env, stdout=log, stderr=subprocess.STDOUT
            )
        except OSError as error:
            msg = f"cannot start {command[0]}: {error}"
            raise ServiceError(msg) from error

    def _wait_for(
        self,
        name: str,
        process: subprocess.Popen[bytes],
        url: str,
        ready: Callable[[Any], bool],
    ) -> Any:
        deadline = time.monotonic() + self._start_timeout_s
        while time.monotonic() < deadline:
            if process.poll() is not None:
                msg = f"the {name} exited with code {process.returncode}; see logs/{name}.log"
                raise ServiceError(msg)
            body = _get_json(url)
            if body is not None and ready(body):
                return body
            time.sleep(0.2)
        msg = f"the {name} was not ready after {self._start_timeout_s:g} s; see logs/{name}.log"
        raise ServiceError(msg)

    @contextlib.contextmanager
    def services(self, log_dir: Path) -> Iterator[str | None]:
        started: list[subprocess.Popen[bytes]] = []
        # A ``kill`` must stop the servers as Ctrl-C does, not orphan them.
        previous = signal.signal(signal.SIGTERM, _raise_interrupt)
        try:
            with (
                (log_dir / "clinic.log").open("wb") as clinic_log,
                (log_dir / "agent.log").open("wb") as agent_log,
            ):
                clinic = self._start(self._clinic, clinic_log)
                started.append(clinic)
                self._wait_for(
                    "clinic",
                    clinic,
                    f"http://127.0.0.1:{self._ports.clinic}/health",
                    lambda body: True,
                )
                agent = self._start(self._agent, agent_log)
                started.append(agent)
                health = self._wait_for(
                    "agent",
                    agent,
                    f"http://127.0.0.1:{self._ports.agent}/api/health",
                    lambda body: isinstance(body, dict) and body.get("ok") is True,
                )
                config = health.get("config")
                yield config.get("sha256") if isinstance(config, dict) else None
        finally:
            for process in reversed(started):
                _stop(process)
            signal.signal(signal.SIGTERM, previous)

    def run(self, argv: Sequence[str], stdout: Path, stderr: Path) -> int:
        with stdout.open("wb") as out, stderr.open("wb") as err:
            process = subprocess.Popen(
                [*self._eval, *argv], cwd=REPO_ROOT, env=self._env, stdout=out, stderr=err
            )
            try:
                return process.wait()
            finally:
                _stop(process)
