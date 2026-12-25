"""``duplex-eval run``: run an evaluation suite and write its results.

The command resolves a suite (by name, or from a YAML path for ad-hoc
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
        typer.Option(help="Suite name: smoke | ci | full | fr | sip-core | concurrency."),
    ],
    engines: Annotated[
        str | None,
        typer.Option(help="Engine profile: fake | real (default: fake, or real in the cloud)."),
    ] = None,
    llm: Annotated[
        str,
        typer.Option(help="LLM provider: mlx | recorded | openai_compat | scripted."),
    ] = "mlx",
    transport: Annotated[
        str,
        typer.Option(help="Transport: livekit | loopback | sip (a phone line)."),
    ] = "livekit",
    target: Annotated[
        str,
        typer.Option(help="Where to call: local | cloud (the hosted demo)."),
    ] = "local",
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
        typer.Option(help="Run every scenario this many times; every run counts."),
    ] = 1,
    only: Annotated[
        str | None,
        typer.Option(help="Comma-separated scenario ids: run only these from the suite."),
    ] = None,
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
    slowdown: Annotated[
        float,
        typer.Option(
            help=(
                "Run loopback calls this many times slower than real time, for a computer "
                "that is too slow for the language model. Its times then mean nothing."
            )
        ),
    ] = 1.0,
    client_aec: Annotated[
        str | None,
        typer.Option(
            help=(
                "on | off: whether the callers' devices cancel echo. With off, the agent's "
                "voice comes back in every call (default: only in the echo_leak scenarios)."
            )
        ),
    ] = None,
    server_aec: Annotated[
        str | None,
        typer.Option(
            help=(
                "on | off: whether the agent cancels echo (default: its own setting). A "
                "server must have been started that way; the run refuses another one."
            )
        ),
    ] = None,
    require_gpu_free: Annotated[
        bool,
        typer.Option(
            help=(
                "Refuse to start (exit 3) while ~/.cache/duplex/gpu.lock is held "
                "by another process; use for real-engine runs."
            )
        ),
    ] = False,
) -> None:
    """Run an evaluation suite with simulated callers."""
    import os

    from duplex_eval.runner import (
        GpuLockHeld,
        RunError,
        RunOptions,
        parse_levels,
        parse_on_off,
        parse_only,
        run_suite,
        validate_options,
    )

    try:
        levels = parse_levels(sessions)
        options = RunOptions(
            suite=suite,
            engines=engines or ("real" if target == "cloud" else "fake"),  # type: ignore[arg-type]
            target=target,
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
            slowdown=slowdown,
            require_gpu_free=require_gpu_free,
            only=parse_only(only),
            client_aec=parse_on_off("--client-aec", client_aec),
            server_aec=parse_on_off("--server-aec", server_aec),
        )
        validate_options(options)
    except RunError as exc:
        raise typer.BadParameter(str(exc)) from exc

    load: tuple[float, ...]
    try:
        load = tuple(os.getloadavg())
    except OSError:  # pragma: no cover - POSIX-only
        load = ()
    if load:
        typer.echo(f"LOAD before: {load[0]:.2f} {load[1]:.2f} {load[2]:.2f}")
        if load[0] > 2.0:
            typer.echo(
                f"WARNING: load1 is {load[0]:.2f} (> 2); results are not an "
                "official idle-machine measurement",
                err=True,
            )

    try:
        result = asyncio.run(run_suite(options))
    except GpuLockHeld as exc:
        typer.echo(f"run: {exc}", err=True)
        raise typer.Exit(3) from exc
    except RunError as exc:
        typer.echo(f"run: {exc}", err=True)
        raise typer.Exit(1) from exc
    for line in result.lines():
        typer.echo(line)
    raise typer.Exit(result.exit_code)
