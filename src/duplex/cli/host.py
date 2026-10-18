"""``duplex host``: Phase 2 laptop host for the public hosted demo.

Implemented in Epic 07 (Phase 2). Registered now so the CLI surface is frozen;
the body stays a stub.
"""

from __future__ import annotations

import typer

from duplex.cli.stub import stub


def host_command(
    public: bool = typer.Option(
        False,
        "--public",
        help="Join public 'pub-*' rooms and heartbeat to the token service (Phase 2).",
    ),
) -> None:
    """Run the outbound-only public demo host on this laptop (Phase 2)."""
    stub("host", "07")
