"""``duplex serve``: run the agent API for external clients.

Implemented in Epic 04 (transport and agent server workstream). The command is
registered now so the CLI surface is frozen; the body stays a stub.
"""

from __future__ import annotations

from duplex.cli.stub import stub


def serve_command() -> None:
    """Serve the agent API (LiveKit transport, external callers)."""
    stub("serve", "04")
