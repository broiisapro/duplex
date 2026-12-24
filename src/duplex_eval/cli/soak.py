"""``duplex-eval soak``: call after call on one server, watching for leaks.

See :mod:`duplex_eval.soak` for what is measured. This module only wires it to
a running server and loads the heavy parts when the command runs.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, Any

import typer


def soak_command(
    minutes: Annotated[int, typer.Option(min=10, help="How long to keep calling.")] = 30,
    suite: Annotated[
        str, typer.Option("--suite", help="The scenarios to call with, one after the other.")
    ] = "ci",
    agent_url: Annotated[
        str | None, typer.Option("--agent-url", help="The running agent server.")
    ] = None,
    clinic_url: Annotated[
        str | None, typer.Option("--clinic-url", help="The clinic; started when it is local.")
    ] = None,
    out: Annotated[Path, typer.Option("--out", help="Where soak.json goes.")] = Path(
        "evals/results/soak"
    ),
) -> None:
    """Call one running server again and again and report what keeps growing.

    Exits with 1 when something leaks, a call never ends or a call breaks, and
    with 2 when the soak could not run.
    """
    from duplex_eval.runner import RunError
    from duplex_eval.soak import SoakError, write_soak

    try:
        result = asyncio.run(_soak(minutes, suite, agent_url, clinic_url))
    except (SoakError, RunError) as exc:
        typer.echo(f"soak: {exc}", err=True)
        raise typer.Exit(2) from exc
    for line in result.lines():
        typer.echo(line)
    typer.echo(f"  results: {write_soak(result, out)}")
    raise typer.Exit(result.exit_code)


async def _soak(minutes: int, suite: str, agent: str | None, clinic: str | None) -> Any:
    import httpx

    from duplex.core.clock import MonotonicClock
    from duplex_eval import runner
    from duplex_eval.caller import CallerError, LiveKitCaller
    from duplex_eval.soak import CallOutcome, Sample, SoakError, run_soak

    agent_url = (agent or runner.DEFAULT_AGENT_URL).rstrip("/")
    clinic_url = (clinic or runner.DEFAULT_CLINIC_URL).rstrip("/")
    plan = runner.load_suite_plan(suite)
    clock = MonotonicClock()

    async with httpx.AsyncClient(timeout=10.0) as client:

        async def health() -> dict[str, Any] | None:
            return await runner.server_health(client, agent_url)

        first = await health()
        if first is None:
            msg = f"no agent server at {agent_url}; start one with `duplex serve --engines fake`"
            raise SoakError(msg)
        fake = first.get("profile") == "fake"
        fixtures = runner.REPO_ROOT / "evals" / "fixtures" / "llm" / plan.name
        caller = LiveKitCaller(
            agent_url,
            clock=clock,
            eval_scripts=fake,
            llm_fixtures_dir=fixtures if fake and fixtures.is_dir() else None,
        )
        synth = runner.build_synth(
            runner.RunOptions(suite=suite, engines="fake" if fake else "real", transport="livekit")
        )
        clinic_process = await runner.ensure_clinic(
            clinic_url, seed=plan.clinic_seed, today=plan.clinic_today
        )
        if clinic_process.error:
            raise SoakError(f"clinic: {clinic_process.error}")

        async def call(index: int) -> CallOutcome:
            scenario = plan.scenarios[index % len(plan.scenarios)]
            # Without this the clinic is booked out after a while.
            reset_error = await runner.reset_clinic(
                client, clinic_url, seed=plan.clinic_seed, today=plan.clinic_today
            )
            if reset_error:
                return CallOutcome(error=f"clinic: {reset_error}")
            try:
                record = await caller.run(scenario, synth)
            except (CallerError, httpx.HTTPError, OSError, TimeoutError) as exc:
                return CallOutcome(error=f"{scenario.id}: {type(exc).__name__}: {exc}")
            stats, _error = await runner.fetch_session_stats(agent_url, record.session_id)
            broken = record.ended_reason in ("error", "timeout")
            return CallOutcome(
                error=f"{scenario.id}: {'; '.join(record.errors)}" if broken else None,
                late_frames=stats.late_frames if stats is not None else 0,
                outbound_frames=stats.outbound_frames if stats is not None else 0,
            )

        def show(sample: Sample) -> None:
            typer.echo(
                f"  {sample.minute:5.1f} min · {sample.calls:4d} calls · {sample.rss_mb:.0f} MB · "
                f"{sample.open_files} files · {sample.tasks} tasks · {sample.late_percent:.2f} % late"
            )

        try:
            return await run_soak(minutes, call=call, health=health, clock=clock, on_sample=show)
        finally:
            await asyncio.to_thread(clinic_process.stop)
