"""``duplex-eval asr-bench``: WER on a real-speech dataset through the ASR path.

Prints exactly one summary line and exits 1 when WER is above ``--max-wer``.
A JSON result is written next to the run (``evals/results/asr-bench/`` by
default) for the report and the README numbers.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer


def asr_bench_command(
    dataset: Annotated[
        str,
        typer.Option(help="Dataset name: librispeech-test-clean or fleurs-fr."),
    ],
    n: Annotated[
        int,
        typer.Option(help="Number of utterances to run."),
    ] = 200,
    seed: Annotated[
        int,
        typer.Option(help="Seed for dataset sampling."),
    ] = 1234,
    max_wer: Annotated[
        float,
        typer.Option(help="Fail with exit 1 when WER exceeds this value."),
    ] = 0.08,
    fast: Annotated[
        bool,
        typer.Option("--fast", help="Push frames as fast as the stream accepts them."),
    ] = False,
    out: Annotated[
        Path | None,
        typer.Option(help="Result JSON path; defaults to evals/results/asr-bench/."),
    ] = None,
) -> None:
    """Benchmark streaming-ASR WER on a seeded dataset sample."""
    from duplex_eval.asr_bench import AsrBenchError, run_bench, write_result

    result_path = out or (Path("evals") / "results" / "asr-bench" / f"{dataset}-n{n}-s{seed}.json")
    try:
        result = asyncio.run(run_bench(dataset, n=n, seed=seed, max_wer=max_wer, fast=fast))
    except (AsrBenchError, RuntimeError) as error:
        typer.echo(f"asr-bench: {error}", err=True)
        raise typer.Exit(2) from error
    write_result(result, result_path)
    typer.echo(result.line())
    if not result.passed:
        raise typer.Exit(1)
