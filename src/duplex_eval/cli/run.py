"""``duplex-eval run``: run an evaluation suite and write results.

Implemented in Epic 03 (evaluation harness core). The command is registered
now with its frozen options so later workstreams only fill the body.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from duplex.cli.stub import stub


def run_command(
    suite: Annotated[
        str,
        typer.Option(help="Suite name: smoke | ci | core | full | concurrency | echo_leak."),
    ],
    engines: Annotated[
        str,
        typer.Option(help="Engine profile: fake | real."),
    ] = "fake",
    llm: Annotated[
        str,
        typer.Option(help="LLM provider: mlx | recorded | openai_compat."),
    ] = "mlx",
    transport: Annotated[
        str,
        typer.Option(help="Transport: livekit | loopback."),
    ] = "livekit",
    sessions: Annotated[
        str,
        typer.Option(help="Comma-separated concurrency levels, e.g. '1,4,8'."),
    ] = "1",
    seed: Annotated[
        int,
        typer.Option(help="Seed for scenario sampling, personas, noise and clinic data."),
    ] = 1234,
    out: Annotated[
        Path,
        typer.Option(help="Output run directory (summary.json and report.md go here)."),
    ] = Path("evals/results/latest"),
    repeat: Annotated[
        int,
        typer.Option(help="Repeat the whole suite this many times."),
    ] = 1,
    caller_hears: Annotated[
        str,
        typer.Option(help="What persona callers hear: audio | text."),
    ] = "audio",
) -> None:
    """Run an evaluation suite with simulated callers."""
    stub("run", "03")
