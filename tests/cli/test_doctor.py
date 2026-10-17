"""doctor formatting and exit codes with injected results, plus the pure checks.

Nothing here needs Docker: the environment-dependent checks are exercised
through their injectable inputs, and the formatting is tested directly.
"""

from __future__ import annotations

import shutil
import socket
from pathlib import Path

import pytest

from duplex.cli.doctor import (
    FAIL,
    OK,
    SKIP,
    WARN,
    CheckResult,
    check_disk,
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


def test_env_check_reports_missing_then_present(tmp_path: Path) -> None:
    missing = check_env(tmp_path / ".env")
    assert missing.status == FAIL
    assert "copy .env.example" in missing.detail
    (tmp_path / ".env").write_text("")
    assert check_env(tmp_path / ".env").status == OK


def test_disk_check_threshold(tmp_path: Path) -> None:
    assert check_disk(tmp_path, minimum_bytes=1).status == OK
    assert check_disk(tmp_path, minimum_bytes=10**18).status == FAIL


def test_node_and_pnpm_missing_are_hard_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Since the web scaffold exists, missing Node/pnpm fail the run."""
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert check_node().status == FAIL
    assert check_pnpm().status == FAIL
    lines, exit_code = summarize([check_node(), check_pnpm()])
    assert exit_code == 1
    assert lines[-1] == "doctor: FAIL (2 problems)"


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
