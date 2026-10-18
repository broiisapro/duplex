"""The Duplex port scheme.

One base value (``DUPLEX_PORT_BASE``) shifts every local port so that several
worktrees, CI jobs and stacks can run side by side on one machine.

Defaults (unset or empty base):

    LiveKit signal 7880, LiveKit ICE/TCP 7881, LiveKit ICE/UDP 7882,
    agent API 8080, clinic API 8100, web dev server 5173,
    Jaeger OTLP gRPC 4317, Jaeger UI 16686.

With base ``B``: LiveKit ``B+880``/``B+881``/``B+882``, agent ``B+80``,
clinic ``B+100``, web ``B+173``, OTLP gRPC ``B+317``, Jaeger UI ``B+686``,
and the compose project name is ``duplex-B``.

``infra/ports.sh`` implements the same scheme for the shell; ``tests/test_ports.py``
asserts that both implementations agree exactly.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

#: Largest base for which the highest derived port (B+882, LiveKit UDP)
#: stays below 65536: 64653 + 882 = 65535.
MAX_PORT_BASE: Final = 64653


@dataclass(frozen=True, slots=True)
class Ports:
    """Every local port Duplex binds, resolved for one base."""

    livekit_signal: int
    livekit_tcp: int
    livekit_udp: int
    agent: int
    clinic: int
    web: int
    otlp_grpc: int
    jaeger_ui: int

    def port_env(self) -> dict[str, int]:
        """The port environment variables, keyed like ``infra/ports.sh`` output."""
        return {
            "LIVEKIT_SIGNAL_PORT": self.livekit_signal,
            "LIVEKIT_TCP_PORT": self.livekit_tcp,
            "LIVEKIT_UDP_PORT": self.livekit_udp,
            "AGENT_PORT": self.agent,
            "CLINIC_PORT": self.clinic,
            "WEB_PORT": self.web,
            "OTLP_GRPC_PORT": self.otlp_grpc,
            "JAEGER_UI_PORT": self.jaeger_ui,
        }


def resolve_ports(base: int | None = None) -> Ports:
    """Resolve every port for ``base``; ``None`` yields the documented defaults."""
    if base is None:
        return Ports(
            livekit_signal=7880,
            livekit_tcp=7881,
            livekit_udp=7882,
            agent=8080,
            clinic=8100,
            web=5173,
            otlp_grpc=4317,
            jaeger_ui=16686,
        )
    if base < 0 or base > MAX_PORT_BASE:
        msg = (
            f"DUPLEX_PORT_BASE must be between 0 and {MAX_PORT_BASE} "
            f"so every derived port stays below 65536 (got {base})"
        )
        raise ValueError(msg)
    return Ports(
        livekit_signal=base + 880,
        livekit_tcp=base + 881,
        livekit_udp=base + 882,
        agent=base + 80,
        clinic=base + 100,
        web=base + 173,
        otlp_grpc=base + 317,
        jaeger_ui=base + 686,
    )


def port_base_from_env(env: Mapping[str, str] | None = None) -> int | None:
    """Read ``DUPLEX_PORT_BASE``; unset, empty or whitespace means defaults."""
    raw = (os.environ if env is None else env).get("DUPLEX_PORT_BASE")
    if raw is None:
        return None
    value = raw.strip()
    if not value:
        return None
    if not (value.isascii() and value.isdigit()):
        msg = f"DUPLEX_PORT_BASE must be a non-negative integer (got {raw!r})"
        raise ValueError(msg)
    base = int(value)
    if base > MAX_PORT_BASE:
        msg = (
            f"DUPLEX_PORT_BASE must be at most {MAX_PORT_BASE} "
            f"so every derived port stays below 65536 (got {base})"
        )
        raise ValueError(msg)
    return base


def compose_project_name(base: int | None = None) -> str:
    """The Docker Compose project name for ``base`` (``duplex-default``/``duplex-B``)."""
    return "duplex-default" if base is None else f"duplex-{base}"
