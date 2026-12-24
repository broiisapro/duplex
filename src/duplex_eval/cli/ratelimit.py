"""``duplex-eval ratelimit-probe``: does the hosted demo refuse the 4th call?

See :mod:`duplex_eval.cloud`. This module loads nothing heavy until the command
runs.
"""

from __future__ import annotations

import asyncio
from typing import Annotated

import typer


def ratelimit_probe_command(
    target: Annotated[str, typer.Option(help="Where to call: only cloud.")] = "cloud",
) -> None:
    """Start calls from this address until the hosted demo refuses one.

    It uses up this address's three calls for the day. Exits with 0 when the
    4th is refused, 1 when it isn't, and 2 when the probe could not tell.
    """
    if target != "cloud":
        raise typer.BadParameter("only the hosted demo has a daily limit", param_hint="--target")
    from duplex_eval.caller import CallerError
    from duplex_eval.cloud import HostedDemo, join_and_leave, probe_daily_limit

    try:
        demo = HostedDemo.from_env()
        passed = asyncio.run(probe_daily_limit(demo, join_and_leave, typer.echo))
    except CallerError as exc:
        typer.echo(f"ratelimit-probe: {exc}", err=True)
        raise typer.Exit(2) from exc
    raise typer.Exit(0 if passed else 1)
