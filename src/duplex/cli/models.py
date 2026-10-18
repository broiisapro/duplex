"""``duplex models``: pull, verify and locate the pinned local model files.

The command group and its four sub-commands are registered here; the bodies
delegate to :mod:`duplex.models.registry` and import it lazily so ``duplex
--help`` never pulls httpx or pydantic. Output contract: one line per model,
then exactly ``models: <k>/<n> verified (sha256 OK)`` on success (exit 0) or a
``models: FAIL`` line on stderr and exit 1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Never

import typer

if TYPE_CHECKING:
    from duplex.models.registry import ModelStatus, ProfileStatus, Registry

models_app = typer.Typer(
    no_args_is_help=True,
    help="Manage the local model files pinned in config/models.lock.toml.",
)


def _registry() -> Registry:
    from duplex.models.registry import registry_from_env

    return registry_from_env()


def _echo_model_status(status: ModelStatus) -> None:
    if status.ok:
        typer.echo(
            f"{status.name}: {status.files_ok}/{status.files_total} files verified (sha256 OK)"
        )
    else:
        typer.echo(
            f"{status.name}: {status.files_ok}/{status.files_total} files verified "
            f"({status.problem_summary()})"
        )


def _finish(report: ProfileStatus) -> None:
    if report.ok:
        typer.echo(f"models: {report.verified_models}/{report.total_models} verified (sha256 OK)")
        return
    typer.echo(f"models: FAIL ({report.verified_models}/{report.total_models} verified)", err=True)
    raise typer.Exit(1)


def _fail(message: object) -> Never:
    typer.echo(f"models: FAIL — {message}", err=True)
    raise typer.Exit(1)


@models_app.command("pull")
def pull_command(
    profile: str = typer.Option(
        "local",
        help="Model profile to download: local | ci | full.",
    ),
) -> None:
    """Download the pinned model files and verify their sha256."""
    from duplex.models.registry import RegistryError

    try:
        report = _registry().pull(profile, on_model=_echo_model_status)
    except RegistryError as exc:
        _fail(exc)
    _finish(report)


@models_app.command("verify")
def verify_command(
    profile: str = typer.Option(
        "local",
        help="Model profile to verify: local | ci | full.",
    ),
) -> None:
    """Verify every downloaded model file against config/models.lock.toml."""
    from duplex.models.registry import RegistryError

    try:
        report = _registry().verify(profile)
    except RegistryError as exc:
        _fail(exc)
    for status in report.models:
        _echo_model_status(status)
    _finish(report)


@models_app.command("path")
def path_command(
    name: str = typer.Argument(..., help="Model name as listed in the lock file."),
) -> None:
    """Print the local directory that holds one model's files."""
    from duplex.models.registry import RegistryError

    try:
        path = _registry().model_path(name)
    except RegistryError as exc:
        _fail(exc)
    typer.echo(str(path))


@models_app.command("lock-entry")
def lock_entry_command(
    repo: str = typer.Argument(..., help="Repository, for example org/name."),
    revision: str = typer.Argument(..., help="Pinned commit hash (a tag for GitHub is allowed)."),
    source: str = typer.Option("huggingface", help="Where the repo lives: huggingface | github."),
    files: str = typer.Option(
        "",
        help="Comma-separated file paths; empty lists every Hugging Face file.",
    ),
    name: str = typer.Option("", help="Model name for the entry; defaults to the repo basename."),
) -> None:
    """Print a lock-file entry for one repo revision (used to build the lock)."""
    from duplex.models.registry import RegistryError

    selected = [item.strip() for item in files.split(",") if item.strip()] or None
    try:
        entry = _registry().lock_entry(
            repo, revision, source=source, files=selected, name=name or None
        )
    except RegistryError as exc:
        _fail(exc)
    typer.echo(entry)


@models_app.command("bench")
def bench_command(
    engines: str = typer.Option(
        "kokoro,parakeet,qwen",
        help="Comma-separated engines to benchmark: kokoro | parakeet | qwen.",
    ),
    runs: int = typer.Option(5, help="Timed runs per metric."),
) -> None:
    """Measure real-engine latency (Kokoro TTFA, Parakeet finalize, Qwen TTFT)."""
    from duplex.models.bench import BenchError, run_bench

    try:
        code = run_bench(engines, runs=runs)
    except BenchError as exc:
        _fail(exc)
    raise typer.Exit(code)
