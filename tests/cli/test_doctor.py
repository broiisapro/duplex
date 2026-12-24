"""doctor formatting and exit codes with injected results, plus the pure checks.

Nothing here needs Docker: the environment-dependent checks are exercised
through their injectable inputs, and the formatting is tested directly.
"""

from __future__ import annotations

import json
import shutil
import socket
from pathlib import Path

import pytest

from duplex.cli import doctor
from duplex.cli.doctor import (
    DOCKER_TIMEOUT_S,
    FAIL,
    OK,
    SKIP,
    WARN,
    CheckResult,
    CommandResult,
    check_disk,
    check_docker,
    check_env,
    check_node,
    check_pnpm,
    check_python,
    format_line,
    port_is_in_use,
    summarize,
)


def test_all_ok_ends_with_ok() -> None:
    results = [
        CheckResult("python", OK, "3.12.13"),
        CheckResult("uv", OK, "0.13.1"),
    ]
    lines, exit_code = summarize(results)
    assert exit_code == 0
    assert lines == ["[ok] python: 3.12.13", "[ok] uv: 0.13.1", "doctor: OK"]


def test_only_failures_are_counted() -> None:
    results = [
        CheckResult("python", OK, "3.12.13"),
        CheckResult("node", WARN, "not found on PATH"),
        CheckResult("MLX", SKIP, "skipped (not darwin/arm64)"),
        CheckResult("docker", FAIL, "daemon not reachable"),
        CheckResult("env", FAIL, "missing: copy .env.example to .env"),
    ]
    lines, exit_code = summarize(results)
    assert exit_code == 1
    assert len(lines) == len(results) + 1
    assert lines[-1] == "doctor: FAIL (2 problems)"


def test_warn_and_skip_alone_still_pass() -> None:
    lines, exit_code = summarize([CheckResult("node", WARN, "w"), CheckResult("MLX", SKIP, "s")])
    assert exit_code == 0
    assert lines[-1] == "doctor: OK"


def test_format_line() -> None:
    assert format_line(CheckResult("disk", OK, "300.0 GB free")) == "[ok] disk: 300.0 GB free"
    assert format_line(CheckResult("MLX", SKIP, "skipped (not darwin/arm64)")).endswith(
        "MLX: skipped (not darwin/arm64)"
    )


def test_python_check_accepts_only_312() -> None:
    assert check_python((3, 12, 13)).status == OK
    result = check_python((3, 13, 1))
    assert result.status == FAIL
    assert "3.13.1" in result.detail
    assert "3.12" in result.detail


def test_a_missing_env_file_is_a_note_and_no_problem(tmp_path: Path) -> None:
    missing = check_env(tmp_path / ".env")
    assert missing.status == SKIP
    assert ".env.example" in missing.detail
    lines, exit_code = summarize([missing])
    assert (lines[-1], exit_code) == ("doctor: OK", 0)
    (tmp_path / ".env").write_text("")
    assert check_env(tmp_path / ".env").status == OK


def test_disk_check_threshold(tmp_path: Path) -> None:
    assert check_disk(tmp_path, minimum_bytes=1).status == OK
    assert check_disk(tmp_path, minimum_bytes=10**18).status == FAIL


def test_node_and_pnpm_missing_are_hard_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Since the web scaffold exists, missing Node/pnpm fail the run."""
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert check_node().status == FAIL
    assert check_pnpm(tmp_path).status == FAIL
    lines, exit_code = summarize([check_node(), check_pnpm(tmp_path)])
    assert exit_code == 1
    assert lines[-1] == "doctor: FAIL (2 problems)"


def _pnpm_reporting(monkeypatch: pytest.MonkeyPatch, version: str) -> list[Path | None]:
    """Pretend pnpm is installed and prints ``version``; return the folders it ran in."""
    folders: list[Path | None] = []

    def capture(
        command: list[str], timeout_s: float = 5.0, cwd: Path | None = None
    ) -> CommandResult:
        folders.append(cwd)
        return CommandResult(ok=True, output=version)

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/local/bin/{name}")
    monkeypatch.setattr(doctor, "_capture", capture)
    return folders


def _web_pinning(tmp_path: Path, package_manager: str) -> Path:
    web = tmp_path / "web"
    web.mkdir()
    (web / "package.json").write_text(json.dumps({"packageManager": package_manager}))
    return web


def test_pnpm_is_asked_for_its_version_inside_web(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Corepack chooses the version by folder, so the repo root gives another answer."""
    web = _web_pinning(tmp_path, "pnpm@12.14.0+sha512.abc")
    folders = _pnpm_reporting(monkeypatch, "12.14.0")
    assert check_pnpm(web) == CheckResult("pnpm", OK, "12.14.0")
    assert folders == [web]


def test_pnpm_other_than_the_pinned_version_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    web = _web_pinning(tmp_path, "pnpm@12.14.0")
    _pnpm_reporting(monkeypatch, "12.30.1")
    result = check_pnpm(web)
    assert result.status == FAIL
    assert "12.30.1" in result.detail
    assert "need 12.14.0" in result.detail
    assert "corepack enable" in result.detail


def test_docker_slow_to_respond_is_distinct_and_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed-out `docker info` retries once, then reports slowness, not daemon absence."""
    calls: list[float] = []

    def timed_out_capture(command: list[str], timeout_s: float = 5.0) -> CommandResult:
        calls.append(timeout_s)
        return CommandResult(ok=False, output=f"timed out after {timeout_s:.0f} s", timed_out=True)

    monkeypatch.setattr(doctor, "_capture", timed_out_capture)
    result = check_docker()
    assert result.status == FAIL
    assert result.detail == "Docker slow to respond (timed out after 20 s)"
    assert "Docker not running" not in result.detail
    assert len(calls) == 2
    assert calls == [DOCKER_TIMEOUT_S, DOCKER_TIMEOUT_S]


def test_docker_not_running_is_distinct(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fast CLI error (no socket) reports the daemon as not running."""
    calls: list[float] = []

    def refused_capture(command: list[str], timeout_s: float = 5.0) -> CommandResult:
        calls.append(timeout_s)
        return CommandResult(
            ok=False,
            output=(
                "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. "
                "Is the docker daemon running?"
            ),
        )

    monkeypatch.setattr(doctor, "_capture", refused_capture)
    result = check_docker()
    assert result.status == FAIL
    assert result.detail.startswith("Docker not running")
    assert "Cannot connect to the Docker daemon" in result.detail
    assert "slow to respond" not in result.detail
    assert len(calls) == 2


def test_docker_success_after_one_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """One transient stall is absorbed: the second attempt succeeds."""
    attempts: list[int] = []

    def flaky_capture(command: list[str], timeout_s: float = 5.0) -> CommandResult:
        attempts.append(1)
        if len(attempts) == 1:
            return CommandResult(ok=False, output="timed out after 20 s", timed_out=True)
        return CommandResult(ok=True, output="27.5.1")

    monkeypatch.setattr(doctor, "_capture", flaky_capture)
    result = check_docker()
    assert result.status == OK
    assert result.detail == "27.5.1"
    assert len(attempts) == 2


def test_docker_success_first_try_does_not_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[int] = []

    def ok_capture(command: list[str], timeout_s: float = 5.0) -> CommandResult:
        attempts.append(1)
        return CommandResult(ok=True, output="27.5.1")

    monkeypatch.setattr(doctor, "_capture", ok_capture)
    assert check_docker().status == OK
    assert len(attempts) == 1


def test_docker_missing_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    result = check_docker()
    assert result.status == FAIL
    assert "not found on PATH" in result.detail


def test_port_probe_finds_a_listener_and_ignores_time_wait() -> None:
    listener = socket.socket()
    try:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        assert port_is_in_use(port, udp=False)
        # Close the server side first so the port carries a TIME_WAIT entry;
        # the probe must still report it free once nothing listens.
        client = socket.create_connection(("127.0.0.1", port))
        server_side, _ = listener.accept()
        server_side.close()
        client.close()
        listener.close()
        assert not port_is_in_use(port, udp=False)
    finally:
        listener.close()
