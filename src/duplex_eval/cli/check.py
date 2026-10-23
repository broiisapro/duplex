"""``duplex-eval check``: compare a run summary against threshold limits.

Prints ``THRESHOLDS: PASS (k/k)`` or one ``THRESHOLDS: FAIL — ...`` line per
failed gate and exits 1.  Heavy imports stay inside the command body so
``duplex-eval --help`` does not load pydantic (the CLI import-stays-light
test).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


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
    from duplex.schemas.eval_summary import EvalSummary
    from duplex_eval.check import check_summary, load_thresholds

    for path in (summary, thresholds):
        if not path.is_file():
            typer.echo(f"check: no such file: {path}", err=True)
            raise typer.Exit(2)
    try:
        loaded = EvalSummary.model_validate_json(summary.read_text(encoding="utf-8"))
        limits = load_thresholds(thresholds)
        result = check_summary(loaded, limits)
    except (ValueError, OSError) as error:
        typer.echo(f"check: {error}", err=True)
        raise typer.Exit(2) from error

    for line in result.lines():
        typer.echo(line)
    if not result.passed:
        raise typer.Exit(1)
