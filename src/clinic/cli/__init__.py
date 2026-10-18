"""Command-line entry point for the clinic backend.

``clinic serve`` starts the FastAPI app with uvicorn on the port scheme's
clinic port (8100, or ``DUPLEX_PORT_BASE + 100``). Harbourview Physio is a
fictional demo clinic.
"""

from __future__ import annotations

import typer

from clinic import __version__
from clinic.seed import DEFAULT_SEED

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


@app.command()
def serve(
    seed: int = typer.Option(DEFAULT_SEED, "--seed", help="Seed for the deterministic data."),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int | None = typer.Option(
        None,
        "--port",
        help="Port; defaults to the port scheme's clinic port (8100, or DUPLEX_PORT_BASE+100).",
    ),
) -> None:
    """Serve the mock clinic API (fictional demo clinic)."""
    from clinic.server import run

    run(seed=seed, host=host, port=port)


def main() -> None:
    """Console script entry point for ``clinic``."""
    app()
