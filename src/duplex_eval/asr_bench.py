"""Streaming-ASR benchmark on real human speech (PRD FR-1.24).

``duplex-eval asr-bench`` streams the utterances of a dataset (LibriSpeech
test-clean or FLEURS French) through the agent's own streaming path --
``ParakeetASR.open()`` and ``push()`` in exact 20 ms frames, ``finalize()`` at
the end of each utterance -- and reports the corpus word error rate plus the
finalize latency after speech end.  English is scored with the same
:func:`duplex.asr.normalize.normalize_en` normalizer as the eval harness, French
with :func:`duplex_eval.metrics.normalize_fr`.

Real-time pace is the default (one frame every 20 ms, the same schedule the
pipeline sees); ``fast=True`` pushes frames as soon as the stream accepts them
for a quick local check.  The benchmark measures only its own two numbers, on
one monotonic clock; no server clock is involved.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import jiwer

from duplex.asr.normalize import normalize_en
from duplex.audio.frames import frames_from_pcm
from duplex.core.clock import Clock, MonotonicClock
from duplex.core.protocols import StreamingASR
from duplex.core.types import ASREvent, AudioFrame
from duplex_eval.datasets import DATASETS, DatasetError, DatasetUtterance, load_utterances
from duplex_eval.metrics import normalize_fr, percentiles

__all__ = [
    "ASR_BENCH_FORMAT",
    "DEFAULT_MAX_WER",
    "AsrBenchError",
    "AsrBenchResult",
    "UtteranceResult",
    "result_payload",
    "run_bench",
    "write_result",
]

#: Result JSON marker.
ASR_BENCH_FORMAT: Final = "duplex.asr-bench.v1"

#: Pass threshold for LibriSpeech test-clean streaming WER (PRD section 5).
DEFAULT_MAX_WER: Final = 0.08

#: The pipeline's frame duration: 320 samples at 16 kHz.
FRAME_MS: Final = 20

_MS: Final = 1_000_000.0

#: The word-error normalizer for each dataset language.
_NORMALIZERS: Final[dict[str, Callable[[str], str]]] = {"en": normalize_en, "fr": normalize_fr}


class AsrBenchError(RuntimeError):
    """The benchmark cannot run (missing dataset, bad transcript, no engine)."""


class DatasetLoader(Protocol):
    """The dataset seam used by the benchmark and its tests."""

    def __call__(
        self, name: str, *, n: int | None = None, seed: int | None = None
    ) -> list[DatasetUtterance]: ...


@dataclass(frozen=True, slots=True)
class UtteranceResult:
    """One utterance's normalized reference, hypothesis and measurements."""

    id: str
    reference: str
    hypothesis: str
    wer: float
    finalize_ms: float


@dataclass(frozen=True, slots=True)
class AsrBenchResult:
    """A whole benchmark run."""

    dataset: str
    n: int
    seed: int
    max_wer: float
    wer: float
    finalize_p50_ms: float | None
    finalize_p95_ms: float | None
    utterances: tuple[UtteranceResult, ...]

    @property
    def passed(self) -> bool:
        """WER at or below the requested maximum (the PRD's pass condition)."""
        return self.wer <= self.max_wer

    def line(self) -> str:
        """The CLI's exact summary line, e.g. ``ASR-BENCH: WER 3.2% (n=200) PASS``."""
        verdict = "PASS" if self.passed else "FAIL"
        return f"ASR-BENCH: WER {self.wer * 100:.1f}% (n={self.n}) {verdict}"


def _default_asr() -> StreamingASR:
    from duplex.asr.parakeet import ParakeetASR

    return ParakeetASR()


async def _close_engine(asr: StreamingASR) -> None:
    """Close the engine when it owns a model host (fakes have no ``aclose``)."""
    closer = getattr(asr, "aclose", None)
    if closer is None:
        return
    closed = closer()
    if inspect.isawaitable(closed):
        await closed


async def _consume_events(stream: Any, finals: list[ASREvent]) -> None:
    """Drain the stream so its bounded event queue never blocks the producer."""
    async for event in stream.events():
        if event.kind == "final":
            # Incremental by design: the bounded queue must be drained as the
            # stream produces finals, not after the stream ends.
            finals.append(event)  # noqa: PERF401


async def _run_utterance(
    stream: Any,
    utterance: DatasetUtterance,
    *,
    clock: Clock,
    fast: bool,
    turn_id: int,
) -> tuple[str, float]:
    """Stream one utterance and return ``(final_text, finalize latency ms)``."""
    if utterance.sample_rate != 16_000:
        msg = f"{utterance.id}: expected 16 kHz audio, got {utterance.sample_rate}"
        raise AsrBenchError(msg)
    frames: Sequence[AudioFrame] = frames_from_pcm(
        utterance.pcm, utterance.sample_rate, clock.now_ns(), FRAME_MS, turn_id=turn_id
    )
    finals: list[ASREvent] = []
    consumer = asyncio.create_task(_consume_events(stream, finals))
    try:
        started_ns = clock.now_ns()
        frame_ns = FRAME_MS * 1_000_000
        for index, frame in enumerate(frames):
            if not fast:
                delay_s = (started_ns + index * frame_ns - clock.now_ns()) / 1_000_000_000
                if delay_s > 0:
                    await clock.sleep(delay_s)
            await stream.push(frame)
        speech_end_ns = clock.now_ns()
        final = await stream.finalize()
        finalize_ms = (clock.now_ns() - speech_end_ns) / _MS
    finally:
        await stream.aclose()
        consumer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await consumer
    return str(final.text), finalize_ms


async def run_bench(
    dataset: str = "librispeech-test-clean",
    *,
    n: int = 200,
    seed: int = 1234,
    max_wer: float = DEFAULT_MAX_WER,
    fast: bool = False,
    asr_factory: Callable[[], StreamingASR] | None = None,
    loader: DatasetLoader | None = None,
    clock: Clock | None = None,
) -> AsrBenchResult:
    """Run ``n`` utterances through the streaming ASR path and score them."""
    if n < 1:
        msg = f"n must be positive (got {n})"
        raise AsrBenchError(msg)
    if not 0 <= max_wer <= 1:
        msg = f"max_wer must be in [0, 1] (got {max_wer})"
        raise AsrBenchError(msg)
    load = loader if loader is not None else load_utterances
    try:
        utterances = load(dataset, n=n, seed=seed)
    except DatasetError as error:
        raise AsrBenchError(str(error)) from error
    if not utterances:
        msg = f"{dataset}: no utterances to benchmark"
        raise AsrBenchError(msg)

    spec = DATASETS.get(dataset)
    normalize = _NORMALIZERS[spec.language if spec else "en"]
    engine = (asr_factory or _default_asr)()
    current_clock: Clock = clock or MonotonicClock()
    measured: list[UtteranceResult] = []
    try:
        for index, utterance in enumerate(utterances):
            stream = engine.open(f"asr-bench-{index}")
            hypothesis, finalize_ms = await _run_utterance(
                stream,
                utterance,
                clock=current_clock,
                fast=fast,
                turn_id=index,
            )
            reference = normalize(utterance.text)
            if not reference:
                msg = f"{utterance.id}: the reference transcript is empty after normalization"
                raise AsrBenchError(msg)
            measured.append(
                UtteranceResult(
                    id=utterance.id,
                    reference=reference,
                    hypothesis=normalize(hypothesis),
                    wer=float(jiwer.wer(reference, normalize(hypothesis))),
                    finalize_ms=finalize_ms,
                )
            )
    finally:
        await _close_engine(engine)

    overall = float(
        jiwer.wer([item.reference for item in measured], [item.hypothesis for item in measured])
    )
    latency = percentiles([item.finalize_ms for item in measured])
    return AsrBenchResult(
        dataset=dataset,
        n=len(measured),
        seed=seed,
        max_wer=max_wer,
        wer=overall,
        finalize_p50_ms=latency.p50,
        finalize_p95_ms=latency.p95,
        utterances=tuple(measured),
    )


def result_payload(result: AsrBenchResult) -> dict[str, Any]:
    """The JSON result written next to a benchmark run."""
    return {
        "format": ASR_BENCH_FORMAT,
        "dataset": result.dataset,
        "n": result.n,
        "seed": result.seed,
        "max_wer": result.max_wer,
        "wer": result.wer,
        "passed": result.passed,
        "finalize_ms": {"p50": result.finalize_p50_ms, "p95": result.finalize_p95_ms},
        "utterances": [
            {
                "id": item.id,
                "reference": item.reference,
                "hypothesis": item.hypothesis,
                "wer": item.wer,
                "finalize_ms": item.finalize_ms,
            }
            for item in result.utterances
        ],
    }


def write_result(result: AsrBenchResult, path: Path) -> Path:
    """Write the result JSON atomically; return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(result_payload(result), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return path
