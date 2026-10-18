"""``duplex-eval asr-bench``: WER on a real-speech dataset through the ASR path.

Implemented in Epic 04 (real engines and tuning). The command is registered
now with its frozen options so later workstreams only fill the body.
"""

from __future__ import annotations

from typing import Annotated

import typer

from duplex.cli.stub import stub


def asr_bench_command(
    dataset: Annotated[
        str,
        typer.Option(help="Dataset name: librispeech-test-clean | fleurs-fr."),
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
) -> None:
    """Benchmark streaming-ASR WER on a seeded dataset sample."""
    stub("asr-bench", "04")
