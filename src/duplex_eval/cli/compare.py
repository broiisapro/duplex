"""``duplex-eval compare``: side-by-side table across several runs.

Implemented in Epic 08 (Phase 3 benchmark comparisons). The command is
registered now with its frozen options so later workstreams only fill the body.
"""

from __future__ import annotations

from typing import Annotated

import typer

from duplex.cli.stub import stub


def compare_command(
    dirs: Annotated[
        list[str],
        typer.Argument(help="Two or more run directories containing summary.json."),
    ],
) -> None:
    """Print one comparison table across the given run directories."""
    stub("compare", "08")
