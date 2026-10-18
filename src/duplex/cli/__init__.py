"""Command-line entry point for the Duplex agent.

Every Phase 1 sub-command is registered here so the CLI surface is frozen;
the command bodies land in later epics (stubs exit 2 with a message naming
their epic). Registration stays import-light: heavy modules are imported
inside command bodies, so ``duplex --help`` is fast.
"""

from __future__ import annotations

import typer

from duplex import __version__
from duplex.cli import dev, host, models, recordings, serve
from duplex.cli.doctor import doctor_command

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Duplex voice agent: streaming ASR, local LLM with tools, streaming TTS over LiveKit.",
)

app.command("doctor")(doctor_command)
app.command("dev")(dev.dev_command)
app.command("serve")(serve.serve_command)
app.add_typer(models.models_app, name="models")
app.add_typer(recordings.recordings_app, name="recordings")
app.command("host", help="(Phase 2) Run the outbound-only public demo host.")(host.host_command)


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
