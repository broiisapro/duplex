"""Command-line entry point for the Duplex evaluation harness.

Subcommands are pre-registered in a later wave of the foundation; this module
currently provides the ``duplex-eval`` console script with ``--help`` and
``--version``.
"""

from __future__ import annotations

import typer

from duplex_eval import __version__

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Duplex evaluation harness: simulated callers, metrics and reports.",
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
    """Run the Duplex evaluation harness."""
    if version:
        typer.echo(f"duplex-eval {__version__}")
        raise typer.Exit


def main() -> None:
    """Console script entry point for ``duplex-eval``."""
    app()
