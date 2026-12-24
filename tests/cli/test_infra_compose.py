"""The local infrastructure must not be reachable from other machines."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

INFRA = Path(__file__).parents[2] / "infra"
SERVICES = yaml.safe_load((INFRA / "compose.yml").read_text(encoding="utf-8"))["services"]
PHONE_SERVICES = yaml.safe_load((INFRA / "compose.sip.yml").read_text(encoding="utf-8"))["services"]


@pytest.mark.parametrize("service", sorted(SERVICES))
def test_ports_are_published_on_this_machine_only(service: str) -> None:
    """LiveKit runs with development keys, and traces hold what callers said."""
    ports = SERVICES[service]["ports"]
    assert ports
    assert [port for port in ports if not port.startswith("127.0.0.1:")] == []


def test_phone_ports_leave_this_machine_only_on_request() -> None:
    published = [port for service in PHONE_SERVICES.values() for port in service.get("ports", [])]
    assert published
    assert [port for port in published if not port.startswith("${SIP_ADDRESS:-127.0.0.1}:")] == []


def test_docker_keeps_no_log_of_the_phone_service() -> None:
    """Its lines hold the caller's number, even the errors."""
    assert PHONE_SERVICES["sip"]["logging"] == {"driver": "none"}
