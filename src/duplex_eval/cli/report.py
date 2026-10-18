"""``duplex-eval report``: render a run's markdown report.

Implemented in Epic 03 (evaluation harness core). The command is registered
now with its frozen options so later workstreams only fill the body.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from duplex.cli.stub import stub


def report_command(
    run_dir: Annotated[
        Path,
        typer.Argument(help="Run directory containing summary.json and per-session traces."),
    ],
    budget: Annotated[
        bool,
        typer.Option("--budget", help="Include the per-stage latency budget table."),
    ] = False,
) -> None:
    """Render report.md for a completed run."""
    stub("report", "03")
