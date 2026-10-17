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
    assert resolve_ports(MAX_PORT_BASE).jaeger_ui < 65536


@pytest.mark.parametrize("bad", ["abc", "-1", "65536"])
def test_shell_rejects_invalid_base(bad: str) -> None:
    result = _run_ports_sh(bad, check=False)
    assert result.returncode == 2
    assert "DUPLEX_PORT_BASE" in result.stderr
