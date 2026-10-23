"""``duplex-eval report``: render a run's markdown report.

Writes ``<run_dir>/report.md``; with ``--budget`` it also appends the
per-stage latency budget table when agent h's ``duplex_eval.budget`` module is
available, and says so clearly when it is not.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Annotated

import typer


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
    from duplex_eval.records import load_calls
    from duplex_eval.report import load_summary, render_markdown

    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        typer.echo(f"report: no summary.json in {run_dir}", err=True)
        raise typer.Exit(2)
    try:
        summary = load_summary(summary_path)
    except ValueError as error:
        typer.echo(f"report: {error}", err=True)
        raise typer.Exit(2) from error

    calls_dir = run_dir / "calls"
    records = load_calls(calls_dir) if calls_dir.is_dir() else []
    text = render_markdown(summary, records)

    if budget:
        text += _budget_section(run_dir)

    report_path = run_dir / "report.md"
    report_path.write_text(text, encoding="utf-8")
    typer.echo(f"report: wrote {report_path}")


def _budget_section(run_dir: Path) -> str:
    """The optional latency-budget table (agent h's module) or a clear notice."""
    try:
        module = importlib.import_module("duplex_eval.budget")
        budget_table = module.budget_table
        render_budget = module.render_markdown
    except (ImportError, AttributeError):
        typer.echo(
            "report: budget module not available; the report omits the latency budget table",
            err=True,
        )
        return "\n## Latency budget\n\n_Budget module not available._\n"
    try:
        table = budget_table(run_dir)
    except FileNotFoundError as error:
        typer.echo(f"report: budget data not available: {error}", err=True)
        return f"\n## Latency budget\n\n_Budget data not available: {error}_\n"
    return "\n## Latency budget\n\n" + str(render_budget(table)) + "\n"
