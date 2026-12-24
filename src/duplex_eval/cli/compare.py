"""``duplex-eval compare``: side-by-side table across several runs."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


def compare_command(
    dirs: Annotated[
        list[str],
        typer.Argument(help="Two or more run directories containing summary.json."),
    ],
) -> None:
    """Print one comparison table across the given run directories."""
    from duplex_eval.compare import CompareError, load_runs, render_comparison

    try:
        runs = load_runs([Path(directory) for directory in dirs])
    except CompareError as exc:
        for line in str(exc).splitlines():
            typer.echo(f"compare: {line}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(render_comparison(runs))
