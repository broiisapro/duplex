"""``duplex-eval official`` with every step faked: no model, server or suite runs."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from duplex.config_ports import Ports
from duplex_eval.cli import app as duplex_eval_app
from duplex_eval.official import (
    EXIT_FAIL,
    EXIT_PASS,
    EXIT_REFUSED,
    PAGE_NAME,
    ServiceError,
    SystemMachine,
    plan_steps,
    run_official,
)

runner = CliRunner()

ORDER = [
    "full",
    "concurrency",
    "asr-bench",
    "roundtrip",
    "check-full",
    "check-concurrency",
    "readme-table",
]
FINGERPRINT = "ab" * 32
TABLE = "| Metric | Value | Gate |\n|---|---|---|\n| Task success | 90.0% | ≥ 80.0% |"


def _key(argv: Sequence[str]) -> str:
    """Which step an argv belongs to."""
    if argv[0] == "run":
        return str(argv[argv.index("--suite") + 1])
    if argv[0] == "check":
        return "check-concurrency" if "concurrency" in argv[1] else "check-full"
    return {"report": "readme-table"}.get(argv[0], argv[0])


@dataclass
class FakeMachine:
    """Answers like a quiet computer on which every step passes."""

    load: tuple[float, float, float] = (0.5, 0.6, 0.7)
    holder: int | None = None
    blockers: list[str] = field(default_factory=list)
    codes: dict[str, int] = field(default_factory=dict)
    output: dict[str, str] = field(default_factory=dict)
    silent: set[str] = field(default_factory=set)
    start_error: str | None = None
    interrupt_at: str | None = None
    log: list[str] = field(default_factory=list)
    commands: list[tuple[str, ...]] = field(default_factory=list)

    def load_average(self) -> tuple[float, float, float]:
        return self.load

    def gpu_lock_holder(self) -> int | None:
        return self.holder

    def problems(self) -> list[str]:
        return list(self.blockers)

    def commit(self) -> str:
        return "c0ffee" * 6 + "c0ff"

    @contextlib.contextmanager
    def services(self, log_dir: Path) -> Iterator[str | None]:
        if self.start_error:
            raise ServiceError(self.start_error)
        self.log.append("start")
        try:
            yield FINGERPRINT
        finally:
            self.log.append("stop")

    def run(self, argv: Sequence[str], stdout: Path, stderr: Path) -> int:
        key = _key(argv)
        key = {"full": "full", "concurrency": "concurrency"}.get(key, key)
        self.log.append(key)
        self.commands.append(tuple(argv))
        if key == self.interrupt_at:
            raise KeyboardInterrupt
        code = self.codes.get(key, 0)
        if key not in self.silent:
            if argv[0] == "run":
                run_dir = Path(argv[argv.index("--out") + 1])
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "summary.json").write_text("{}", "utf-8")
            if argv[0] == "asr-bench":
                Path(argv[argv.index("--out") + 1]).write_text("{}", "utf-8")
        defaults = {
            "full": "SUITE full: 48/48 PASS\n",
            "concurrency": "SUITE concurrency: 13/13 PASS\n",
            "asr-bench": "ASR-BENCH: WER 4.2% (n=200) PASS\n",
            "roundtrip": "ROUNDTRIP: WER 1.0% duration_err 0.4% PASS\n",
            "check-full": "THRESHOLDS: PASS (12/12)\n",
            "check-concurrency": "THRESHOLDS: PASS (9/9)\n",
            "readme-table": TABLE + "\n",
        }
        stdout.write_text(self.output.get(key, defaults[key]), "utf-8")
        stderr.write_text("something went wrong\n" if code else "", "utf-8")
        return code


def _official(tmp_path: Path, machine: FakeMachine, *, force: bool = False) -> tuple[int, str]:
    out = tmp_path / "official"
    code = run_official(out, machine, force=force, echo=lambda line: None)
    page = out / PAGE_NAME
    return code, page.read_text("utf-8") if page.is_file() else ""


# --- the plan -----------------------------------------------------------------


def test_the_steps_run_in_order_between_start_and_stop(tmp_path: Path) -> None:
    machine = FakeMachine()

    code, page = _official(tmp_path, machine)

    assert code == EXIT_PASS
    assert machine.log == ["start", *ORDER, "stop"]
    assert "**Result: PASS**" in page


def test_every_step_is_a_command_duplex_eval_accepts(tmp_path: Path) -> None:
    """Parsed by the real command line, so a renamed option fails here."""
    commands = typer.main.get_command(duplex_eval_app).commands  # type: ignore[attr-defined]
    (tmp_path / "asr-bench.json").write_text("{}", "utf-8")

    for step in plan_steps(tmp_path):
        name, *args = step.command()
        commands[name].make_context(name, list(args))


def test_the_measurements_are_the_published_ones(tmp_path: Path) -> None:
    steps = {step.key: step.argv for step in plan_steps(tmp_path)}

    concurrency = steps["concurrency"]
    assert concurrency[concurrency.index("--sessions") + 1] == "1,4,8"
    for key in ("full", "concurrency"):
        assert steps[key][steps[key].index("--engines") + 1] == "real"
        assert steps[key][steps[key].index("--transport") + 1] == "livekit"
    assert steps["asr-bench"][steps["asr-bench"].index("--n") + 1] == "200"
    assert "--fast" not in steps["asr-bench"]
    assert steps["check-full"][-1].endswith("evals/thresholds/phase1.toml")
    assert steps["check-concurrency"][-1].endswith("evals/thresholds/phase1-concurrency.toml")
    assert all(Path(steps[key][-1]).is_file() for key in ("check-full", "check-concurrency"))


def test_the_page_records_what_was_measured_and_on_what(tmp_path: Path) -> None:
    machine = FakeMachine()

    _, page = _official(tmp_path, machine)

    assert f"- Commit: `{machine.commit()}`" in page
    assert f"- Agent settings: `{FINGERPRINT}`" in page
    assert "Load average at start: 0.50 / 0.60 / 0.70" in page
    assert "Load average at end: 0.50 / 0.60 / 0.70" in page
    for line in (
        "SUITE full: 48/48 PASS",
        "ASR-BENCH: WER 4.2% (n=200) PASS",
        "ROUNDTRIP: WER 1.0% duration_err 0.4% PASS",
        "THRESHOLDS: PASS (9/9)",
    ):
        assert line in page
    assert TABLE in page
    assert "--force" not in page


def test_the_table_takes_the_librispeech_result(tmp_path: Path) -> None:
    machine = FakeMachine()

    _official(tmp_path, machine)

    report = machine.commands[-1]
    assert report[report.index("--asr-bench") + 1].endswith("asr-bench.json")


def test_the_readme_step_asks_for_the_time_per_stage(tmp_path: Path) -> None:
    machine = FakeMachine()

    _official(tmp_path, machine)

    assert "--budget" in machine.commands[-1]


def test_tables_that_do_not_add_up_are_shown_and_fail_the_run(tmp_path: Path) -> None:
    code, page = _official(tmp_path, FakeMachine(codes={"readme-table": 1}))

    assert code == EXIT_FAIL
    assert "| README tables | FAIL |" in page
    assert TABLE in page


# --- failures -----------------------------------------------------------------


def test_a_missed_limit_is_shown_and_the_rest_still_runs(tmp_path: Path) -> None:
    machine = FakeMachine(
        codes={"check-full": 1},
        output={"check-full": "THRESHOLDS: FAIL — v2v_p50_ms 1300 > 1200\n"},
    )

    code, page = _official(tmp_path, machine)

    assert code == EXIT_FAIL
    assert machine.log == ["start", *ORDER, "stop"]
    assert "**Result: FAIL**" in page
    assert "| Limits: full suite | FAIL |" in page
    assert "THRESHOLDS: FAIL — v2v_p50_ms 1300 > 1200" in page


def test_a_failed_scenario_is_left_to_the_limits_to_judge(tmp_path: Path) -> None:
    machine = FakeMachine(codes={"full": 1}, output={"full": "SUITE full: 47/48 FAIL\n"})

    code, page = _official(tmp_path, machine)

    assert code == EXIT_PASS
    assert "| Full suite, one call at a time | DONE |" in page
    assert "SUITE full: 47/48 FAIL" in page


def test_a_step_that_leaves_no_results_is_not_judged(tmp_path: Path) -> None:
    machine = FakeMachine(codes={"full": 1}, silent={"full"}, output={"full": ""})

    code, page = _official(tmp_path, machine)

    assert code == EXIT_FAIL
    assert machine.log == [
        "start",
        "full",
        "concurrency",
        "asr-bench",
        "roundtrip",
        "check-concurrency",
        "stop",
    ]
    assert "| Full suite, one call at a time | FAIL |" in page
    assert "exit 1: something went wrong" in page
    assert "| Limits: full suite | NOT RUN |" in page
    assert "| README tables | NOT RUN |" in page


@pytest.mark.parametrize("key", ["asr-bench", "roundtrip"])
def test_a_failed_benchmark_fails_the_run(tmp_path: Path, key: str) -> None:
    code, page = _official(tmp_path, FakeMachine(codes={key: 1}))

    assert code == EXIT_FAIL
    assert "**Result: FAIL**" in page


def test_services_that_do_not_start_are_reported(tmp_path: Path) -> None:
    machine = FakeMachine(start_error="the agent exited with code 1; see logs/agent.log")

    code, page = _official(tmp_path, machine)

    assert code == EXIT_FAIL
    assert machine.log == []
    assert "The run stopped: the agent exited with code 1" in page
    assert page.count("| NOT RUN |") == len(ORDER)


def test_an_interrupted_run_stops_the_services_and_says_so(tmp_path: Path) -> None:
    machine = FakeMachine(interrupt_at="asr-bench")

    with pytest.raises(KeyboardInterrupt):
        _official(tmp_path, machine)

    assert machine.log[-1] == "stop"
    page = (tmp_path / "official" / PAGE_NAME).read_text("utf-8")
    assert "**Result: FAIL**" in page
    assert "The run stopped: it did not finish" in page


# --- refusals -----------------------------------------------------------------


@pytest.mark.parametrize(
    "machine",
    [FakeMachine(holder=4242), FakeMachine(load=(2.01, 1.0, 1.0))],
    ids=["gpu lock held", "load above 2"],
)
def test_a_busy_machine_is_refused_before_anything_starts(
    tmp_path: Path, machine: FakeMachine
) -> None:
    code, page = _official(tmp_path, machine)

    assert code == EXIT_REFUSED
    assert machine.log == []
    assert page == ""
    assert not (tmp_path / "official").exists()


def test_a_load_of_exactly_2_is_quiet_enough(tmp_path: Path) -> None:
    code, _ = _official(tmp_path, FakeMachine(load=(2.0, 3.0, 4.0)))

    assert code == EXIT_PASS


def test_force_starts_on_a_busy_machine_and_the_page_says_so(tmp_path: Path) -> None:
    code, page = _official(tmp_path, FakeMachine(holder=4242, load=(9.0, 8.0, 7.0)), force=True)

    assert code == EXIT_PASS
    assert "**Started with `--force`**" in page
    assert "the GPU lock is held by pid 4242" in page
    assert "the load average is 9.00, above 2" in page


def test_force_does_not_override_a_run_that_cannot_work(tmp_path: Path) -> None:
    machine = FakeMachine(blockers=["LiveKit is not listening on port 7880"])

    code, _ = _official(tmp_path, machine, force=True)

    assert code == EXIT_REFUSED
    assert machine.log == []


def test_earlier_results_are_never_reused(tmp_path: Path) -> None:
    (tmp_path / "official" / "full").mkdir(parents=True)
    machine = FakeMachine()

    code, page = _official(tmp_path, machine, force=True)

    assert code == EXIT_REFUSED
    assert machine.log == []
    assert page == ""


# --- command line -------------------------------------------------------------


def test_dry_run_prints_the_plan_and_touches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a dry run must not look at the machine")

    monkeypatch.setattr("duplex_eval.official.SystemMachine", refuse)
    out = tmp_path / "official"

    result = runner.invoke(duplex_eval_app, ["official", "--out", str(out), "--dry-run"])

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0].startswith("Start: ")
    assert [line.split(".")[0] for line in lines[1:8]] == [str(n) for n in range(1, 8)]
    assert "--suite full" in lines[1]
    assert "--sessions 1,4,8" in lines[2]
    assert "asr-bench" in lines[3]
    assert lines[-1].endswith(PAGE_NAME)
    assert not out.exists()


def test_the_command_exits_3_when_it_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("duplex_eval.official.SystemMachine", lambda: FakeMachine(holder=1))

    result = runner.invoke(duplex_eval_app, ["official", "--out", str(tmp_path / "o")])

    assert result.exit_code == EXIT_REFUSED
    assert "official: not starting: the GPU lock is held by pid 1" in result.stdout


# --- the real machine, with stand-in servers ----------------------------------

_SERVER = """
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(sys.argv[2].encode())

    def log_message(self, *args):
        pass

HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _ports() -> Ports:
    livekit, agent, clinic = _free_port(), _free_port(), _free_port()
    return Ports(
        livekit_signal=livekit,
        livekit_tcp=0,
        livekit_udp=0,
        agent=agent,
        clinic=clinic,
        web=0,
        otlp_grpc=0,
        jaeger_ui=0,
    )


def _server(port: int, body: object) -> list[str]:
    return [sys.executable, "-c", _SERVER, str(port), json.dumps(body)]


def _machine(ports: Ports, **kwargs: object) -> SystemMachine:
    settings: dict[str, object] = {
        "ports": ports,
        "clinic_command": _server(ports.clinic, {"ok": True}),
        "agent_command": _server(ports.agent, {"ok": True, "config": {"sha256": FINGERPRINT}}),
        "dataset_problem": lambda: None,
        "start_timeout_s": 30.0,
        **kwargs,
    }
    return SystemMachine(**settings)  # type: ignore[arg-type]


def _listening(port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


def test_services_start_report_the_settings_and_stop(tmp_path: Path) -> None:
    ports = _ports()

    with _machine(ports).services(tmp_path) as fingerprint:
        assert fingerprint == FINGERPRINT
        assert _listening(ports.clinic)
        assert _listening(ports.agent)

    assert not _listening(ports.clinic)
    assert not _listening(ports.agent)


def test_an_agent_that_exits_is_an_error_and_the_clinic_is_stopped(tmp_path: Path) -> None:
    ports = _ports()
    machine = _machine(ports, agent_command=[sys.executable, "-c", "raise SystemExit(7)"])

    with pytest.raises(ServiceError, match="exited with code 7"), machine.services(tmp_path):
        pass

    assert not _listening(ports.clinic)


def test_a_server_that_is_already_running_blocks_the_run_and_survives() -> None:
    ports = _ports()
    with socket.socket() as other:
        other.bind(("127.0.0.1", ports.agent))
        other.listen()

        problems = _machine(ports).problems()

        assert any("LiveKit is not listening" in problem for problem in problems)
        assert any(f"agent port {ports.agent}" in problem for problem in problems)
        assert not any("clinic port" in problem for problem in problems)
        assert _listening(ports.agent)


def test_a_missing_dataset_blocks_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DUPLEX_DATASETS_DIR", str(tmp_path))
    ports = _ports()

    problems = SystemMachine(ports=ports).problems()

    assert any("datasets pull librispeech-test-clean" in problem for problem in problems)


def test_each_step_writes_its_two_streams_to_files(tmp_path: Path) -> None:
    echo = "import os, sys; print(sys.argv[1], os.environ['CLINIC_TODAY']); sys.exit(1)"
    machine = SystemMachine(
        ports=_ports(), eval_command=[sys.executable, "-c", echo], env=dict(os.environ)
    )

    code = machine.run(["check"], tmp_path / "out", tmp_path / "err")

    assert code == 1
    assert (tmp_path / "out").read_text() == "check 2026-11-02\n"
    assert (tmp_path / "err").read_text() == ""
