"""The local infrastructure must not be reachable from other machines."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

COMPOSE = Path(__file__).parents[2] / "infra" / "compose.yml"
SERVICES = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]


@pytest.mark.parametrize("service", sorted(SERVICES))
def test_ports_are_published_on_this_machine_only(service: str) -> None:
    """LiveKit runs with development keys, and traces hold what callers said."""
    ports = SERVICES[service]["ports"]
    assert ports
    assert [port for port in ports if not port.startswith("127.0.0.1:")] == []
