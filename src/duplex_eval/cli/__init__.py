"""Command-line entry point for the Duplex evaluation harness.

Every Phase 1/3 sub-command is registered here so the CLI surface is frozen;
the command bodies land in later epics (stubs exit 2 with a message naming
their epic). Registration stays import-light: heavy modules are imported
inside command bodies.
"""

from __future__ import annotations

import typer

from duplex_eval import __version__
from duplex_eval.cli import (
    asr_bench,
    check,
    compare,
    datasets,
    official,
    ratelimit,
    report,
    roundtrip,
    run,
    scenarios,
    soak,
    synth_cache,
)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Duplex evaluation harness: simulated callers, metrics and reports.",
)

app.command("run")(run.run_command)
app.command("check")(check.check_command)
app.command("report")(report.report_command)
app.command("asr-bench")(asr_bench.asr_bench_command)
app.add_typer(datasets.datasets_app, name="datasets")
app.add_typer(scenarios.scenarios_app, name="scenarios")
app.command("roundtrip")(roundtrip.roundtrip_command)
app.command("compare")(compare.compare_command)
app.command("synth-cache")(synth_cache.synth_cache_command)
app.command("soak")(soak.soak_command)
app.command("ratelimit-probe")(ratelimit.ratelimit_probe_command)
app.command("official")(official.official_command)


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
