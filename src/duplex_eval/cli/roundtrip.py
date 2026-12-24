"""``duplex-eval roundtrip``: intelligibility and duration check of the audio path.

Runs short scenarios over the chosen transport, transcribes the received agent
audio with the ASR, compares it to the text the agent says it played (WER) and
compares the received duration to the server-side chunk durations (2%
tolerance). Prints one summary line and exits 1 on failure.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer


def roundtrip_command(
    transport: Annotated[
        str,
        typer.Option(help="Transport: livekit | loopback."),
    ] = "loopback",
    engines: Annotated[
        str,
        typer.Option(help="Engine profile: real | fake."),
    ] = "fake",
    n: Annotated[
        int,
        typer.Option(help="Number of short calls to run."),
    ] = 5,
    agent_url: Annotated[
        str | None,
        typer.Option(help="Agent server base URL (default: the port scheme's agent port)."),
    ] = None,
    clinic_url: Annotated[
        str | None,
        typer.Option(help="Clinic base URL (default: the port scheme's clinic port)."),
    ] = None,
    out: Annotated[
        Path,
        typer.Option(help="Directory for the received agent audio (livekit runs)."),
    ] = Path("evals/results/roundtrip"),
) -> None:
    """Check that the agent's audio arrives intelligible and at the right speed."""
    if transport not in ("livekit", "loopback"):
        raise typer.BadParameter(
            f"--transport must be livekit or loopback (got {transport!r})", param_hint="--transport"
        )
    if engines not in ("real", "fake"):
        raise typer.BadParameter(
            f"--engines must be real or fake (got {engines!r})", param_hint="--engines"
        )
    if n < 1:
        raise typer.BadParameter("--n must be at least 1", param_hint="--n")

    from duplex_eval.roundtrip import run_roundtrip

    try:
        report = asyncio.run(
            run_roundtrip(
                transport=transport,  # type: ignore[arg-type]
                engines=engines,  # type: ignore[arg-type]
                n=n,
                agent_url=agent_url,
                clinic_url=clinic_url,
                out_dir=out,
            )
        )
    except Exception as exc:  # a clear one-line error beats a traceback
        typer.echo(f"roundtrip: {type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(1) from exc

    typer.echo(report.line())
    for turn in report.failures:
        typer.echo(f"  turn {turn.turn_id}: {turn.reason}", err=True)
    for words in report.word_lines():
        typer.echo(f"  {words}")
    for row in report.table():
        typer.echo(f"  {row}")
    for note in report.notes:
        typer.echo(f"  note: {note}")
    raise typer.Exit(0 if report.passed else 1)
