"""Uniform placeholder for commands that later waves implement.

Every stub prints ``<command>: not implemented yet (Epic NN)`` to stderr and
exits with code 2, so scripts and tests can recognise unfinished commands
without parsing help text.
"""

from __future__ import annotations

from typing import Never

import typer

STUB_EXIT_CODE = 2


def stub(command: str, epic: str) -> Never:
    """Print the standard not-implemented message to stderr and exit 2.

    ``epic`` is the roadmap epic that will fill the command in (for example
    ``"04"`` or ``"07"``).
    """
    typer.echo(f"{command}: not implemented yet (Epic {epic})", err=True)
    raise typer.Exit(STUB_EXIT_CODE)
