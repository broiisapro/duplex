"""``duplex dev``: run the agent API, clinic and web app for local development.

Implemented in Epic 04 (transport and agent server workstream). The command is
registered now so the CLI surface is frozen; the body stays a stub.
"""

from __future__ import annotations

from duplex.cli.stub import stub


def dev_command() -> None:
    """Start the local development stack (agent, clinic, web)."""
    stub("dev", "04")
