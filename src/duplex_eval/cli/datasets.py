"""``duplex-eval datasets``: download and sample benchmark datasets.

The download is large (346 MB for LibriSpeech test-clean); progress goes to
stderr so the command's stdout stays machine-readable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

datasets_app = typer.Typer(
    no_args_is_help=True,
    help="Download and sample benchmark datasets into the local cache.",
)


@datasets_app.command("pull")
def pull_command(
    name: Annotated[
        str,
        typer.Argument(help="Dataset name: librispeech-test-clean."),
    ] = "librispeech-test-clean",
    n: Annotated[
        int,
        typer.Option(help="Number of utterances to keep."),
    ] = 200,
    seed: Annotated[
        int,
        typer.Option(help="Sampling seed for the retained subset."),
    ] = 1234,
    keep_archive: Annotated[
        bool,
        typer.Option("--keep-archive", help="Keep the downloaded tarball after extraction."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-extract and re-sample an existing cache."),
    ] = False,
) -> None:
    """Download, verify and sample a dataset into ~/.cache/duplex/datasets."""
    from duplex_eval.datasets import DatasetError, dataset_dir, pull_dataset

    destination = dataset_dir(name)
    typer.echo(
        f"datasets: {name}: keeping {n} utterances (seed {seed}) in {destination}",
        err=True,
    )
    try:
        result = pull_dataset(name, n=n, seed=seed, keep_archive=keep_archive, force=force)
    except DatasetError as error:
        typer.echo(f"datasets: {error}", err=True)
        raise typer.Exit(1) from error
    action = "downloaded" if result.downloaded else "already present"
    typer.echo(
        f"DATASETS: {name} {action}: {result.count} utterances "
        f"(seed {result.seed}) -> {Path(result.destination)}"
    )
