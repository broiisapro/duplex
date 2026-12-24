"""``duplex-eval soak``: call after call on one server, watching for leaks.

A placeholder until the soak itself exists; it loads nothing heavy.
"""

from __future__ import annotations

from typing import Annotated

import typer

from duplex.cli.stub import stub


def soak_command(
    minutes: Annotated[int, typer.Option(min=1, help="How long to keep calling.")] = 30,
) -> None:
    """Call one server again and again and report what keeps growing."""
    stub("soak", "05")
