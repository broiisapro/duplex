"""``duplex-eval run``: run an evaluation suite and write its results.

The command resolves a suite (agent j's loader, or a YAML path for ad-hoc
suites), runs it at every requested concurrency level through the LiveKit or
loopback caller, and writes ``summary.json``, ``report.md`` and one record per
call via :func:`duplex_eval.report.write_run`, plus ``concurrency.json`` and
``run.json`` for the per-level accounting and provenance.

Exit status: 0 when every scenario met its expectations, 1 when any scenario
failed (the failed ids and reasons are printed), 2 for invalid arguments.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer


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
        typer.Option(help="LLM provider: mlx | recorded | openai_compat | scripted."),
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
    agent_url: Annotated[
        str | None,
        typer.Option(help="Agent server base URL (default: the port scheme's agent port)."),
    ] = None,
    clinic_url: Annotated[
        str | None,
        typer.Option(help="Clinic base URL (default: the port scheme's clinic port)."),
    ] = None,
    llm_fixtures_dir: Annotated[
        Path | None,
        typer.Option(
            help=(
                "Recorded-LLM fixture file or directory for fake-engine sessions "
                "(default: evals/fixtures/llm/<suite> when --llm recorded)."
            )
        ),
    ] = None,
) -> None:
    """Run an evaluation suite with simulated callers."""
    from duplex_eval.runner import RunError, RunOptions, parse_levels, run_suite, validate_options

    try:
        levels = parse_levels(sessions)
        options = RunOptions(
            suite=suite,
            engines=engines,  # type: ignore[arg-type]
            llm=llm,
            transport=transport,  # type: ignore[arg-type]
            sessions=levels,
            seed=seed,
            out=out,
            repeat=repeat,
            caller_hears=caller_hears,  # type: ignore[arg-type]
            agent_url=agent_url,
            clinic_url=clinic_url,
            llm_fixtures_dir=llm_fixtures_dir,
        )
        validate_options(options)
    except RunError as exc:
        raise typer.BadParameter(str(exc)) from exc

    try:
        result = asyncio.run(run_suite(options))
    except RunError as exc:
        typer.echo(f"run: {exc}", err=True)
        raise typer.Exit(1) from exc
    for line in result.lines():
        typer.echo(line)
    raise typer.Exit(result.exit_code)
