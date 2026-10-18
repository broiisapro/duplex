"""Command-line entry point for the clinic backend.

``clinic serve`` starts the FastAPI app with uvicorn on the port scheme's
clinic port (8100, or ``DUPLEX_PORT_BASE + 100``). ``clinic openapi`` writes
the committed OpenAPI document. Harbourview Physio is a fictional demo clinic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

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


@app.command()
def openapi(
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Output path; defaults to <repo>/schemas/clinic.openapi.json."),
    ] = None,
) -> None:
    """Write the committed OpenAPI document for the clinic API."""
    from clinic.openapi import write_document

    path = write_document(out)
    typer.echo(f"clinic: wrote {path}")


def main() -> None:
    """Console script entry point for ``clinic``."""
    app()
