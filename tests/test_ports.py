"""The port scheme: the Python and shell implementations must agree exactly."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from duplex.config_ports import (
    MAX_PORT_BASE,
    compose_project_name,
    port_base_from_env,
    resolve_ports,
)

ROOT = Path(__file__).resolve().parents[1]
PORTS_SH = ROOT / "infra" / "ports.sh"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

# The highest derived port is base + 882 (LiveKit ICE/UDP): 65535.
HIGHEST_OFFSET = 882

# The start of Linux's default range for outgoing connections.
LINUX_FIRST_EPHEMERAL_PORT = 32768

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


def _ci_jobs() -> dict[str, dict[str, Any]]:
    jobs: dict[str, dict[str, Any]] = yaml.safe_load(CI_WORKFLOW.read_text())["jobs"]
    return jobs


def test_ci_jobs_that_start_the_stack_use_ports_no_connection_can_hold() -> None:
    """Linux hands out ports from 32768 up to outgoing connections."""
    stack_jobs = {
        name: job
        for name, job in _ci_jobs().items()
        if any("make infra-up" in step.get("run", "") for step in job["steps"])
    }
    assert set(stack_jobs) == {"e2e-fake", "web"}
    for job in stack_jobs.values():
        base = port_base_from_env(job["env"])
        assert base is not None
        ports = resolve_ports(base).port_env().values()
        assert min(ports) >= 1024
        assert max(ports) < LINUX_FIRST_EPHEMERAL_PORT


def test_ci_fails_when_a_named_test_is_missing() -> None:
    """Without the setting, a deleted classic-bug test is only reported."""
    steps = _ci_jobs()["test-unit"]["steps"]
    unit_tests = [step for step in steps if "pytest" in step.get("run", "")]
    assert len(unit_tests) == 1
    assert unit_tests[0].get("env", {}).get("DUPLEX_REQUIRE_ALL_TESTS") == "1"


def test_e2e_fake_clears_its_old_results_first() -> None:
    """Results left by an earlier run must never pass for this one's."""
    plan = subprocess.run(
        ["make", "-n", "e2e-fake"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    clear = plan.find("evals/results/ci;")
    assert 0 <= clear < plan.index("infra/stack.sh up")


def test_ci_required_job_waits_for_every_other_job() -> None:
    """A job left out of ``required`` could fail without stopping a merge."""
    jobs = _ci_jobs()
    others = set(jobs) - {"required"}
    assert others == {"lint", "test-unit", "e2e-fake", "web"}
    assert set(jobs["required"]["needs"]) == others
    assert "always()" in jobs["required"]["if"]
    assert f"length == {len(others)}" in jobs["required"]["steps"][0]["run"]


def test_the_on_demand_workflow_can_only_be_started_by_hand_and_only_read() -> None:
    text = (CI_WORKFLOW.parent / "on-demand.yml").read_text()
    # YAML 1.1 reads the key "on" as true.
    workflow: dict[Any, Any] = yaml.safe_load(text)
    assert set(workflow[True]) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    assert "secrets." not in text
    for job in workflow["jobs"].values():
        assert "permissions" not in job
        assert job["timeout-minutes"] <= 60
        for step in job["steps"]:
            # An input pasted into a script could add commands of its own.
            assert "${{" not in step.get("run", ""), step["name"]
