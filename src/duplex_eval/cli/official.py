"""``duplex-eval official``: every published number from one command.

A placeholder until the command itself exists; it loads nothing heavy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from duplex.cli.stub import stub


def official_command(
    out: Annotated[Path, typer.Option(help="Folder for the results and the summary page.")] = Path(
        "evals/results/official"
    ),
) -> None:
    """Run the official evaluations in order and write one page of results."""
    stub("official", "05")
