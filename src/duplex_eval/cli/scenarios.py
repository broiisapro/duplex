"""``duplex-eval scenarios``: validate every scenario and suite file.

Prints one line per problem and exits 0 only when the catalogue is clean.
Heavy imports stay inside the command body.
"""

from __future__ import annotations

from typing import Annotated

import typer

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
    from duplex_eval.scenarios import (
        ScenarioError,
        check_scenarios,
        load_suites,
        validate_all,
    )

    try:
        if paths:
            scenarios, problems = check_scenarios(paths)
            suite_count = 0
        else:
            problems = validate_all()
            scenarios, _ = check_scenarios()
            suite_count = len(load_suites())
    except ScenarioError as error:
        typer.echo(f"scenarios: {error}", err=True)
        raise typer.Exit(1) from error

    if problems:
        for problem in problems:
            typer.echo(f"scenarios: {problem}")
        raise typer.Exit(1)
    typer.echo(f"scenarios: OK ({len(scenarios)} scenarios, {suite_count} suites)")
