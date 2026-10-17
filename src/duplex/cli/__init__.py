"""Command-line entry point for the Duplex agent.

Subcommands are pre-registered in a later wave of the foundation; this module
currently provides the ``duplex`` console script with ``--help`` and
``--version``.
"""

from __future__ import annotations

import typer

from duplex import __version__

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Duplex voice agent: streaming ASR, local LLM with tools, streaming TTS over LiveKit.",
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
    """Run the Duplex agent."""
    if version:
        typer.echo(f"duplex {__version__}")
        raise typer.Exit


def main() -> None:
    """Console script entry point for ``duplex``."""
    app()
