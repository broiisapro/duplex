"""``duplex recordings``: manage consented session recordings.

Implemented in Epic 04 (telemetry and ethics workstream). The command group is
registered now so the CLI surface is frozen; the bodies stay stubs.
"""

from __future__ import annotations

import typer

from duplex.cli.stub import stub

recordings_app = typer.Typer(
    no_args_is_help=True,
    help="Manage consented session recordings (recording is off by default).",
)


@recordings_app.command("purge")
def purge_command(
    older_than: str = typer.Option(
        "7d",
        help="Delete recordings older than this age, e.g. '7d', '24h'.",
    ),
) -> None:
    """Delete recordings older than ``--older-than`` (default 7d)."""
    stub("recordings purge", "04")
