"""``duplex dev`` supervision, prerequisite checks and ``duplex serve`` options.

The process-tree test starts real children (``sys.executable``) so the orphan
check is the actual behaviour, not a mock: after ``ProcessSupervisor.stop()``
neither the child nor a grandchild is alive, and nothing outside the groups the
supervisor started is signalled.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from duplex.cli import app
from duplex.cli.dev import (
    REPO_ROOT,
    _dev,
    _pnpm_command,
    infra_ready,
    run_stack,
    web_deps_ready,
)
from duplex.cli.serve import _profile, _resolve_port
from duplex.core.config import Settings
from duplex.server.devrunner import ProcessSupervisor, console_command

runner = CliRunner()
SETTINGS = Settings(port_base=15000, clinic_today="2026-10-20")


# -- process supervision ------------------------------------------------------


def _wait_for(predicate: Any, *, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition never became true")
        time.sleep(0.02)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_supervisor_stops_the_child_and_its_whole_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    script = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    supervisor = ProcessSupervisor(stop_timeout_s=3.0)
    child = supervisor.start("parent", [sys.executable, "-c", script])
    assert child.alive
    _wait_for(pid_file.exists)
    grandchild_pid = int(pid_file.read_text())

    assert _alive(child.pid)
    assert _alive(grandchild_pid)
    supervisor.stop()

    assert child.returncode is not None
    _wait_for(lambda: not _alive(grandchild_pid))
    with pytest.raises(ProcessLookupError):
        os.killpg(os.getpgid(child.pid), 0)


def test_supervisor_reports_an_early_exit() -> None:
    supervisor = ProcessSupervisor()
    supervisor.start("crasher", [sys.executable, "-c", "raise SystemExit(3)"])
    _wait_for(lambda: bool(supervisor.exited()))
    assert [child.name for child in supervisor.failed()] == ["crasher"]
    assert supervisor.wait_forever(poll_s=0.01) == 3
    supervisor.stop()


def test_console_command_falls_back_to_python(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    command = console_command("duplex", "duplex.cli", "main")
    assert command[:2] == [sys.executable, "-c"]
    assert "duplex.cli" in command[2]


# -- prerequisites ------------------------------------------------------------


def test_infra_ready_is_false_without_the_stack() -> None:
    ports = Settings(port_base=61000).ports
    assert infra_ready(ports, timeout_s=0.2) is False


def test_web_deps_ready_reflects_node_modules(tmp_path: Path) -> None:
    assert web_deps_ready(tmp_path) is False
    (tmp_path / "web" / "node_modules").mkdir(parents=True)
    assert web_deps_ready(tmp_path) is True


def test_dev_exits_1_and_names_make_infra_up_when_infra_is_down(monkeypatch: Any) -> None:
    monkeypatch.setattr(
        "duplex.core.config.load_settings", lambda: Settings(port_base=61000, clinic_today=None)
    )
    result = runner.invoke(app, ["dev", "--engines", "fake"])
    assert result.exit_code == 1
    assert "run `make infra-up`" in result.output


def test_dev_exits_1_and_names_make_setup_when_web_deps_are_missing(monkeypatch: Any) -> None:
    monkeypatch.setattr("duplex.core.config.load_settings", lambda: SETTINGS)
    monkeypatch.setattr("duplex.cli.dev.infra_ready", lambda ports: True)
    monkeypatch.setattr("duplex.cli.dev.web_deps_ready", lambda: False)
    result = runner.invoke(app, ["dev", "--engines", "fake"])
    assert result.exit_code == 1
    assert "run `make setup`" in result.output


def test_dev_rejects_an_unknown_profile() -> None:
    result = runner.invoke(app, ["dev", "--engines", "turbo"])
    assert result.exit_code == 2


# -- the stack wiring ---------------------------------------------------------


class FakeSupervisor:
    """Records the starts and pretends every child is healthy."""

    def __init__(self) -> None:
        self.started: list[tuple[str, list[str]]] = []
        self.cwds: dict[str, Path | None] = {}
        self.stopped = 0

    def start(self, name: str, argv: list[str], **kwargs: Any) -> Any:
        self.started.append((name, list(argv)))
        self.cwds[name] = kwargs.get("cwd")
        return object()

    def failed(self) -> list[Any]:
        return []

    def wait_forever(self) -> int:
        return 0

    def stop(self) -> None:
        self.stopped += 1


def test_run_stack_starts_three_children_and_prints_the_urls(monkeypatch: Any, capsys: Any) -> None:
    supervisor = FakeSupervisor()
    monkeypatch.setattr("duplex.cli.dev._wait_for_url", lambda *a, **k: True)
    monkeypatch.setattr("duplex.cli.dev.console_command", lambda name, module, attr: [name])
    monkeypatch.setattr("duplex.cli.dev._pnpm_command", lambda: ["pnpm"])

    code = run_stack(SETTINGS, engines="fake", seed=7, supervisor=supervisor)  # type: ignore[arg-type]
    assert code == 0
    assert [name for name, _argv in supervisor.started] == ["clinic", "agent", "web"]
    assert supervisor.started[0][1][:3] == ["clinic", "serve", "--seed"]
    assert supervisor.started[1][1][:4] == ["duplex", "serve", "--engines", "fake"]
    # Corepack picks pnpm's version from the package.json in the working
    # directory, so pnpm has to start inside web/ (``-C web`` is too late).
    assert supervisor.started[2][1][:2] == ["pnpm", "dev"]
    assert supervisor.cwds == {"clinic": REPO_ROOT, "agent": REPO_ROOT, "web": REPO_ROOT / "web"}
    assert supervisor.stopped == 1

    captured = capsys.readouterr().out
    assert "http://127.0.0.1:15173/?agent=http://127.0.0.1:15080" in captured
    assert "http://127.0.0.1:15080" in captured
    assert "http://127.0.0.1:15100" in captured
    assert "seed 7" in captured


def test_run_stack_stops_children_when_the_clinic_never_starts(
    monkeypatch: Any, capsys: Any
) -> None:
    supervisor = FakeSupervisor()
    monkeypatch.setattr("duplex.cli.dev._wait_for_url", lambda *a, **k: False)
    monkeypatch.setattr("duplex.cli.dev.console_command", lambda name, module, attr: [name])

    assert run_stack(SETTINGS, engines="fake", supervisor=supervisor) == 1  # type: ignore[arg-type]
    assert supervisor.stopped == 1
    assert "clinic did not start" in capsys.readouterr().err


def test_pnpm_command_falls_back_to_the_name(monkeypatch: Any) -> None:
    monkeypatch.setattr("duplex.cli.dev.shutil.which", lambda name: None)
    assert _pnpm_command() == ["pnpm"]


def test_dev_body_returns_zero_when_the_stack_runs(monkeypatch: Any) -> None:
    monkeypatch.setattr("duplex.core.config.load_settings", lambda: SETTINGS)
    monkeypatch.setattr("duplex.cli.dev.infra_ready", lambda ports: True)
    monkeypatch.setattr("duplex.cli.dev.web_deps_ready", lambda: True)
    monkeypatch.setattr("duplex.cli.dev.run_stack", lambda *a, **k: 0)
    assert _dev(engines="fake") == 0


# -- serve options ------------------------------------------------------------


def test_serve_rejects_an_unknown_profile() -> None:
    result = runner.invoke(app, ["serve", "--engines", "turbo"])
    assert result.exit_code == 2


def test_serve_resolves_the_port_scheme_default() -> None:
    assert _resolve_port(SETTINGS, None) == 15080
    assert _resolve_port(SETTINGS, 9000) == 9000
    with pytest.raises(typer.BadParameter, match="65535"):
        _resolve_port(SETTINGS, 70000)


def test_serve_profile_parsing() -> None:
    assert _profile("real") == "real"
    assert _profile(" FAKE ") == "fake"
    with pytest.raises(typer.BadParameter, match="real"):
        _profile("other")


def test_phone_calls_are_answered_on_request(monkeypatch: Any) -> None:
    supervisor = FakeSupervisor()
    monkeypatch.setattr("duplex.cli.dev._wait_for_url", lambda *a, **k: True)
    assert run_stack(SETTINGS, engines="fake", phone=True, supervisor=supervisor) == 0  # type: ignore[arg-type]
    assert supervisor.started[1][1][-1] == "--phone"
