"""The port scheme: the Python and shell implementations must agree exactly."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from duplex.config_ports import (
    MAX_PORT_BASE,
    compose_project_name,
    port_base_from_env,
    resolve_ports,
)

ROOT = Path(__file__).resolve().parents[1]
PORTS_SH = ROOT / "infra" / "ports.sh"
CI_PORT_BASE_SH = ROOT / "infra" / "ci-port-base.sh"

# The highest derived port is base + 882 (LiveKit ICE/UDP): 65535.
HIGHEST_OFFSET = 882

# base -> expected ports (LIVEKIT_SIGNAL, LIVEKIT_TCP, LIVEKIT_UDP, AGENT,
# CLINIC, WEB, OTLP_GRPC, JAEGER_UI)
TABLE: dict[int | None, tuple[int, ...]] = {
    None: (7880, 7881, 7882, 8080, 8100, 5173, 4317, 16686),
    0: (880, 881, 882, 80, 100, 173, 317, 686),
    10000: (10880, 10881, 10882, 10080, 10100, 10173, 10317, 10686),
    11000: (11880, 11881, 11882, 11080, 11100, 11173, 11317, 11686),
    20000: (20880, 20881, 20882, 20080, 20100, 20173, 20317, 20686),
}

PORT_KEYS = (
    "LIVEKIT_SIGNAL_PORT",
    "LIVEKIT_TCP_PORT",
    "LIVEKIT_UDP_PORT",
    "AGENT_PORT",
    "CLINIC_PORT",
    "WEB_PORT",
    "OTLP_GRPC_PORT",
    "JAEGER_UI_PORT",
)

BASE_IDS = [str(base) for base in TABLE]


def _run_ports_sh(base: str | None, *, check: bool) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.pop("DUPLEX_PORT_BASE", None)
    if base is not None:
        env["DUPLEX_PORT_BASE"] = base
    return subprocess.run(
        ["/bin/sh", str(PORTS_SH)],
        capture_output=True,
        text=True,
        env=env,
        check=check,
    )


def _shell_ports(base: int | None) -> dict[str, str]:
    stdout = _run_ports_sh(str(base) if base is not None else None, check=True).stdout
    return dict(line.split("=", 1) for line in stdout.splitlines() if line.strip())


@pytest.mark.parametrize(("base", "expected"), TABLE.items(), ids=BASE_IDS)
def test_python_matches_the_table(base: int | None, expected: tuple[int, ...]) -> None:
    ports = resolve_ports(base)
    assert tuple(ports.port_env()[key] for key in PORT_KEYS) == expected


@pytest.mark.parametrize(("base", "expected"), TABLE.items(), ids=BASE_IDS)
def test_shell_matches_python(base: int | None, expected: tuple[int, ...]) -> None:
    shell = _shell_ports(base)
    python = resolve_ports(base).port_env()
    assert {key: int(shell[key]) for key in PORT_KEYS} == python
    assert shell["COMPOSE_PROJECT_NAME"] == compose_project_name(base)


def test_port_base_from_env_treats_empty_as_default() -> None:
    assert port_base_from_env({}) is None
    assert port_base_from_env({"DUPLEX_PORT_BASE": ""}) is None
    assert port_base_from_env({"DUPLEX_PORT_BASE": "  "}) is None
    assert port_base_from_env({"DUPLEX_PORT_BASE": "10000"}) == 10000
    assert port_base_from_env({"DUPLEX_PORT_BASE": " 10000 "}) == 10000


@pytest.mark.parametrize("bad", ["abc", "-1", "12.5", "١٢٣", "100000", "0x10"])
def test_invalid_env_bases_are_rejected(bad: str) -> None:
    with pytest.raises(ValueError, match="DUPLEX_PORT_BASE"):
        port_base_from_env({"DUPLEX_PORT_BASE": bad})


def test_resolve_ports_bounds() -> None:
    with pytest.raises(ValueError, match="DUPLEX_PORT_BASE"):
        resolve_ports(-1)
    with pytest.raises(ValueError, match="DUPLEX_PORT_BASE"):
        resolve_ports(MAX_PORT_BASE + 1)


def test_max_port_base_is_64653_boundary_ok() -> None:
    """The largest valid base: its highest derived port is exactly 65535."""
    ports = resolve_ports(MAX_PORT_BASE)
    assert MAX_PORT_BASE == 64653
    assert ports.livekit_udp == MAX_PORT_BASE + HIGHEST_OFFSET == 65535
    shell = _shell_ports(MAX_PORT_BASE)
    assert int(shell["LIVEKIT_UDP_PORT"]) == 65535
    assert port_base_from_env({"DUPLEX_PORT_BASE": str(MAX_PORT_BASE)}) == MAX_PORT_BASE


def test_max_port_base_boundary_rejected() -> None:
    """One above the maximum must be rejected everywhere."""
    with pytest.raises(ValueError, match="DUPLEX_PORT_BASE"):
        resolve_ports(MAX_PORT_BASE + 1)
    with pytest.raises(ValueError, match="DUPLEX_PORT_BASE"):
        port_base_from_env({"DUPLEX_PORT_BASE": str(MAX_PORT_BASE + 1)})
    result = _run_ports_sh(str(MAX_PORT_BASE + 1), check=False)
    assert result.returncode == 2
    assert f"at most {MAX_PORT_BASE}" in result.stderr


@pytest.mark.parametrize("bad", ["abc", "-1", "65536"])
def test_shell_rejects_invalid_base(bad: str) -> None:
    result = _run_ports_sh(bad, check=False)
    assert result.returncode == 2
    assert "DUPLEX_PORT_BASE" in result.stderr


def _run_ci_port_base(**overrides: str) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key not in overrides}
    env.pop("RUNNER_NAME", None)
    env.pop("GITHUB_RUN_ID", None)
    env.update(overrides)
    return subprocess.run(
        ["/bin/sh", str(CI_PORT_BASE_SH)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


@pytest.mark.parametrize("number", [1, 2, 3, 4])
def test_ci_port_base_per_runner(number: int) -> None:
    """duplex-mac-<N> runs one job at a time: base = 20000 + N * 1000."""
    result = _run_ci_port_base(RUNNER_NAME=f"duplex-mac-{number}", GITHUB_RUN_ID="987654")
    assert result.returncode == 0
    assert result.stdout.strip() == str(20000 + number * 1000)


@pytest.mark.parametrize(
    ("runner_name", "run_id"),
    [
        ("some-other-runner", "987654"),
        ("macos-arm64", "1"),
        ("", "42"),
    ],
    ids=["other-runner", "hosted-fallback", "unset-runner"],
)
def test_ci_port_base_falls_back_for_other_runners(runner_name: str, run_id: str) -> None:
    """Any non-matching runner name falls back to the run-id formula."""
    result = _run_ci_port_base(RUNNER_NAME=runner_name, GITHUB_RUN_ID=run_id)
    assert result.returncode == 0
    assert result.stdout.strip() == str(30000 + (int(run_id) % 30) * 1000)


@pytest.mark.parametrize("runner_name", ["duplex-mac-", "duplex-mac-x", "duplex-mac-1x"])
def test_ci_port_base_malformed_suffix_falls_back(runner_name: str) -> None:
    result = _run_ci_port_base(RUNNER_NAME=runner_name, GITHUB_RUN_ID="42")
    assert result.returncode == 0
    assert result.stdout.strip() == str(30000 + (42 % 30) * 1000)


def test_ci_port_base_never_exceeds_max_base() -> None:
    """Every base the script can print keeps the highest port below 65536."""
    candidates = [
        _run_ci_port_base(RUNNER_NAME=f"duplex-mac-{number}", GITHUB_RUN_ID="1")
        for number in range(1, 45)
    ]
    candidates += [
        _run_ci_port_base(RUNNER_NAME="other", GITHUB_RUN_ID=str(run_id)) for run_id in range(30)
    ]
    for result in candidates:
        assert result.returncode == 0, result.stderr
        base = int(result.stdout.strip())
        assert base + HIGHEST_OFFSET <= 65535


def test_ci_port_base_rejects_bases_above_max() -> None:
    result = _run_ci_port_base(RUNNER_NAME="duplex-mac-45", GITHUB_RUN_ID="1")
    assert result.returncode == 1
    assert "exceeds 64653" in result.stderr
