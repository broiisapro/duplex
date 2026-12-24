"""``duplex-eval report``: render a run's markdown report.

Writes ``<run_dir>/report.md``; with ``--budget`` it also appends the per-stage
latency budget table, and with ``--readme`` it prints the README "Numbers"
table, which ``--asr-bench`` extends with the LibriSpeech word error rate.  With
both, the time per stage is printed too, and the exit status is 1 when the
stages do not add up to the measured total.  A
``BudgetError`` is a clean one-line failure with exit 1, never a
traceback.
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
    readme: Annotated[
        bool,
        typer.Option("--readme", help="Print the README Numbers table (metric | value | gate)."),
    ] = False,
    thresholds: Annotated[
        Path | None,
        typer.Option(
            help="Gates for --readme; defaults to evals/thresholds/phase1.toml.",
        ),
    ] = None,
    asr_bench: Annotated[
        Path | None,
        typer.Option(
            "--asr-bench",
            help="An asr-bench result; adds the LibriSpeech row to --readme.",
        ),
    ] = None,
) -> None:
    """Render report.md for a completed run."""
    from duplex_eval.records import load_calls
    from duplex_eval.report import (
        latency_creep_warnings,
        load_asr_bench,
        load_summary,
        readme_table,
        render_markdown,
    )

    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        typer.echo(f"report: no summary.json in {run_dir}", err=True)
        raise typer.Exit(2)
    try:
        summary = load_summary(summary_path)
    except ValueError as error:
        typer.echo(f"report: {error}", err=True)
        raise typer.Exit(2) from error

    limits = None
    if thresholds is not None:
        if not thresholds.is_file():
            typer.echo(f"report: no such thresholds file: {thresholds}", err=True)
            raise typer.Exit(2)
        from duplex_eval.check import load_thresholds

        try:
            limits = load_thresholds(thresholds)
        except (OSError, ValueError) as error:
            typer.echo(f"report: {error}", err=True)
            raise typer.Exit(2) from error

    bench = None
    if asr_bench is not None:
        if not readme:
            typer.echo("report: --asr-bench needs --readme", err=True)
            raise typer.Exit(2)
        try:
            bench = load_asr_bench(asr_bench)
        except (OSError, ValueError) as error:
            typer.echo(f"report: {error}", err=True)
            raise typer.Exit(2) from error

    calls_dir = run_dir / "calls"
    records = load_calls(calls_dir) if calls_dir.is_dir() else []
    text = render_markdown(summary, records)

    if budget:
        text += _budget_section(run_dir)

    report_path = run_dir / "report.md"
    report_path.write_text(text, encoding="utf-8")

    for warning in latency_creep_warnings(records):
        typer.echo(warning, err=True)

    if readme:
        try:
            table = readme_table(summary, limits, asr_bench=bench)
        except (OSError, ValueError) as error:
            typer.echo(f"report: {error}", err=True)
            raise typer.Exit(2) from error
        typer.echo(table)
        problem = _print_readme_budget(run_dir) if budget else None
        typer.echo(f"report: wrote {report_path}", err=True)
        if problem:
            typer.echo(f"report: {problem}", err=True)
            raise typer.Exit(1)
    else:
        typer.echo(f"report: wrote {report_path}")


def _print_readme_budget(run_dir: Path) -> str | None:
    """Print the README's time-per-stage table; returns why it fails, if it does."""
    from duplex_eval.budget import BudgetError, budget_table, readme_budget

    try:
        section, problem = readme_budget(budget_table(run_dir))
    except BudgetError as error:
        return f"budget failed: {error}"
    if section:
        typer.echo(f"\n{section}")
    return problem


def _budget_section(run_dir: Path) -> str:
    """The optional latency-budget table, or a clear one-line failure."""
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
    except module.BudgetError as error:
        typer.echo(f"report: budget failed: {error}", err=True)
        raise typer.Exit(1) from error
    except FileNotFoundError as error:
        typer.echo(f"report: budget data not available: {error}", err=True)
        raise typer.Exit(1) from error
    return "\n## Latency budget\n\n" + str(render_budget(table)) + "\n"
