"""``duplex models``: pull, verify and locate the pinned local model files.

The command group and all four sub-commands are registered here in Epic 01 so
the CLI surface is frozen. Epic 03 (model registry) replaces the stub bodies in
this module without changing the registered names or options.
"""

from __future__ import annotations

import typer

from duplex.cli.stub import stub

models_app = typer.Typer(
    no_args_is_help=True,
    help="Manage the local model files pinned in config/models.lock.toml.",
)


@models_app.command("pull")
def pull_command(
    profile: str = typer.Option(
        "local",
        help="Model profile to download: local | ci | full.",
    ),
) -> None:
    """Download the pinned model files and verify their sha256."""
    stub("models pull", "03")


@models_app.command("verify")
def verify_command() -> None:
    """Verify every downloaded model file against config/models.lock.toml."""
    stub("models verify", "03")


@models_app.command("path")
def path_command(
    name: str = typer.Argument(..., help="Model name as listed in the lock file."),
) -> None:
    """Print the local path of one model's files."""
    stub("models path", "03")


@models_app.command("lock-entry")
def lock_entry_command(
    name: str = typer.Argument(..., help="Model name as listed in the lock file."),
) -> None:
    """Print the lock-file entry (revision, sha256) for one model."""
    stub("models lock-entry", "03")
