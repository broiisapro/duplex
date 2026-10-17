"""Command-line entry point for the clinic backend.

Routes and serving are added in a later wave of the foundation; this module
currently provides the ``clinic`` console script with ``--help`` and
``--version``.
"""

from __future__ import annotations

import typer

from clinic import __version__

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Harbourview Physio mock clinic backend (fictional demo clinic).",
)


@app.callback(invoke_without_command=True)
def _callback(
    version: bool = typer.Option(
        False,
        "--version",
        help="Show the installed version and exit.",
        is_eager=True,
    ),
) -> None:
    """Run the clinic backend."""
    if version:
        typer.echo(f"clinic {__version__}")
        raise typer.Exit


def main() -> None:
    """Console script entry point for ``clinic``."""
    app()
