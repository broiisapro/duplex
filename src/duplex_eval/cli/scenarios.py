"""``duplex-eval scenarios``: validate every scenario file against the schema.

Implemented in Epic 03 (evaluation harness core). The command group is
registered now with its frozen options so later workstreams only fill the body.
"""

from __future__ import annotations

from typing import Annotated

import typer

from duplex.cli.stub import stub

scenarios_app = typer.Typer(
    no_args_is_help=True,
    help="Work with scenario files in evals/scenarios/.",
)


@scenarios_app.command("validate")
def validate_command(
    paths: Annotated[
        list[str] | None,
        typer.Argument(help="Scenario files or directories; defaults to evals/scenarios/."),
    ] = None,
) -> None:
    """Validate all scenarios against schemas/scenario.v1.json (exit 0 when valid)."""
    stub("scenarios validate", "03")
