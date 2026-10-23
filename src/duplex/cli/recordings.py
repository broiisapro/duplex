"""``duplex recordings``: manage consented session recordings.

Recording is off by default and only happens after the caller grants consent
(FR-1.27). ``purge`` deletes session folders older than a threshold under the
recordings directory only; it refuses symlinks and never follows one out of the
root.
"""

from __future__ import annotations

from pathlib import Path

import typer

recordings_app = typer.Typer(
    no_args_is_help=True,
    help="Manage consented session recordings (recording is off by default).",
)


@recordings_app.command("purge")
def purge_command(
    older_than: str = typer.Option(
        "7d",
        "--older-than",
        help="Delete recordings older than this age, e.g. '7d', '24h', '30m', '45s'.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print what would be removed and delete nothing.",
    ),
    root: str = typer.Option(
        "recordings",
        "--root",
        help="Recordings directory; defaults to ./recordings.",
    ),
) -> None:
    """Delete recordings older than ``--older-than`` (default 7d)."""
    from duplex.server.recorder import parse_age, purge_recordings

    try:
        age = parse_age(older_than)
    except ValueError as exc:
        typer.echo(f"recordings purge: {exc}", err=True)
        raise typer.Exit(2) from exc

    try:
        report = purge_recordings(Path(root), age, dry_run=dry_run)
    except ValueError as exc:
        typer.echo(f"recordings purge: {exc}", err=True)
        raise typer.Exit(1) from exc

    verb = "would remove" if dry_run else "removed"
    for name in report.removed:
        typer.echo(f"{verb}: {report.root / name}")
    for name, reason in report.skipped:
        typer.echo(f"skipped: {report.root / name} ({reason})")
    if report.removed:
        suffix = " (dry run)" if dry_run else ""
        typer.echo(f"recordings purge: {verb} {len(report.removed)} folder(s){suffix}")
    else:
        typer.echo(f"recordings purge: nothing older than {older_than} in {report.root}")
