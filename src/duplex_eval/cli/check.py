"""``duplex-eval check``: compare a run summary against threshold limits.

Implemented in Epic 03 (evaluation harness core). The command is registered
now with its frozen options so later workstreams only fill the body.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from duplex.cli.stub import stub


def check_command(
    summary: Annotated[
        Path,
        typer.Argument(help="Path to a run's summary.json (schemas/eval-summary.v1.json)."),
    ],
    thresholds: Annotated[
        Path,
        typer.Option(help="Path to a thresholds TOML, e.g. evals/thresholds/phase1.toml."),
    ],
) -> None:
    """Check a run summary against a thresholds file (exit 1 on failure)."""
    stub("check", "03")
