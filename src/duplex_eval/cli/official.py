"""``duplex-eval official``: every published number from one command.

Runs the full suite, the calls-at-once suite, the LibriSpeech benchmark, the
LiveKit round trip and both limit checks against a clinic and agent it starts
itself, then writes ``OFFICIAL.md``.  Exit status: 0 when everything passed,
1 when anything failed, 3 when it refused to start.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


def official_command(
    out: Annotated[Path, typer.Option(help="New folder for the results and the page.")] = Path(
        "evals/results/official"
    ),
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Start although the machine is busy; the page says so.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print the plan and do nothing."),
    ] = False,
) -> None:
    """Run the official evaluations in order and write one page of results."""
    from duplex_eval.official import SystemMachine, describe_plan, run_official

    if dry_run:
        for line in describe_plan(out):
            typer.echo(line)
        return
    raise typer.Exit(run_official(out, SystemMachine(), force=force, echo=typer.echo))
