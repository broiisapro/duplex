"""``duplex models bench``: real-engine latency numbers for the orchestrator.

Loads the engines it is asked for (Kokoro, Parakeet, optionally the local MLX
LLM provider) under the GPU lock, and prints median/p95 for:

* Kokoro time-to-first-audio for a six-word chunk (warm),
* Parakeet finalize latency for a three-second turn,
* Qwen time-to-first-token with a ~1.5k-token prompt, cold and with the
  prompt cache reused, when the MLX provider is available,

plus the machine's load average, because every number is only meaningful with
it (the official runs happen on an idle machine).

The module is import-light: the engines are imported only when their benchmark
runs, so ``duplex --help`` stays free of MLX.
"""

from __future__ import annotations

import asyncio
import os
import statistics
import time
from collections.abc import Callable, Sequence
from typing import Any, Final

import numpy as np

from duplex.core.cancel import CancelToken
from duplex.core.types import Message
from duplex.models.gpu_lock import GpuLock
from duplex.testing.fixtures import frames_from_pcm

__all__ = [
    "KOKORO_TEXT",
    "PARAKEET_TURN_SECONDS",
    "QWEN_PROMPT_TOKENS",
    "bench_kokoro",
    "bench_parakeet",
    "bench_qwen",
    "load_avg",
    "median_p95",
    "parse_engines",
    "run_bench",
]

ENGINES: Final[tuple[str, ...]] = ("kokoro", "parakeet", "qwen")
#: Six words, the chunk size the Kokoro acceptance criteria measure.
KOKORO_TEXT: Final = "I'd like to book an appointment."
#: The Parakeet finalize benchmark decodes a turn of this length.
PARAKEET_TURN_SECONDS: Final = 3.0
#: The Qwen TTFT benchmark uses a prompt of about this many tokens.
QWEN_PROMPT_TOKENS: Final = 1500
_SAMPLE_RATE: Final = 16000
_TONE_HZ: Final = 220.0
_AMPLITUDE: Final = 4000


class BenchError(RuntimeError):
    """A benchmark could not run (unknown engine, missing provider, ...)."""


def parse_engines(value: str) -> list[str]:
    """Split and validate a comma-separated ``--engines`` value."""
    names = [part.strip().lower() for part in value.split(",") if part.strip()]
    unknown = sorted({name for name in names if name not in ENGINES})
    if unknown:
        msg = f"unknown engines: {', '.join(unknown)} (choose from {', '.join(ENGINES)})"
        raise BenchError(msg)
    return names


def median_p95(samples_ms: Sequence[float]) -> tuple[float, float]:
    """Median and 95th percentile (nearest-rank) of a non-empty sample list."""
    if not samples_ms:
        msg = "no samples"
        raise BenchError(msg)
    values = sorted(float(sample) for sample in samples_ms)
    rank = max(0, int(np.ceil(0.95 * len(values))) - 1)
    return statistics.median(values), values[rank]


def load_avg() -> list[float]:
    """The 1/5/15-minute load average, rounded."""
    return [round(value, 2) for value in os.getloadavg()]


def _parakeet_turn_pcm() -> np.ndarray:
    indices = np.arange(round(PARAKEET_TURN_SECONDS * _SAMPLE_RATE), dtype=np.float64)
    tone = np.round(_AMPLITUDE * np.sin(2.0 * np.pi * _TONE_HZ * indices / _SAMPLE_RATE)).astype(
        np.int16
    )
    return tone


async def bench_kokoro(runs: int) -> str:
    """Warm TTFA for the six-word chunk; returns one report line."""
    from duplex.tts.kokoro_mlx import KokoroTTS

    tts = KokoroTTS()
    try:
        await tts.warm_up()
        samples: list[float] = []
        for _ in range(runs):
            start = time.monotonic()
            async for _frame in tts.synthesize(KOKORO_TEXT, "af_heart", CancelToken()):
                samples.append((time.monotonic() - start) * 1000.0)
                break
    finally:
        await tts.aclose()
    median, p95 = median_p95(samples)
    words = len(KOKORO_TEXT.split())
    return (
        f"kokoro: TTFA {words}-word chunk warm: median {median:.0f} ms, "
        f"p95 {p95:.0f} ms (n={len(samples)})"
    )


async def bench_parakeet(runs: int) -> str:
    """Finalize latency for a three-second turn; returns one report line."""
    from duplex.asr.parakeet import ParakeetASR

    engine = ParakeetASR()
    samples: list[float] = []
    try:
        frames = frames_from_pcm(_parakeet_turn_pcm(), _SAMPLE_RATE)
        for _ in range(runs):
            stream = engine.open("bench")
            for frame in frames:
                await stream.push(frame)
            start = time.monotonic()
            await stream.finalize()
            samples.append((time.monotonic() - start) * 1000.0)
            await stream.aclose()
    finally:
        await engine.aclose()
    median, p95 = median_p95(samples)
    return (
        f"parakeet: finalize {PARAKEET_TURN_SECONDS:.0f} s turn: median {median:.0f} ms, "
        f"p95 {p95:.0f} ms (n={len(samples)})"
    )


def qwen_provider_class() -> Any | None:
    """The local MLX provider class, or None while it is not implemented."""
    import importlib

    try:
        module = importlib.import_module("duplex.llm.mlx_local")
    except ImportError:
        return None
    return getattr(module, "MLXLocalProvider", None)


def _long_prompt() -> str:
    sentence = "You are the receptionist for a physiotherapy clinic. "
    repeats = max(1, QWEN_PROMPT_TOKENS // 10)
    return sentence * repeats


async def bench_qwen(runs: int) -> str:
    """TTFT cold and prompt-cached for a ~1.5k-token prompt; one report line."""
    provider_class = qwen_provider_class()
    if provider_class is None:
        return "qwen: skipped (MLXLocalProvider not available yet)"
    provider = provider_class()
    messages = [
        Message(role="system", content=_long_prompt()),
        Message(role="user", content="Say hello in one word."),
    ]
    cold: list[float] = []
    cached: list[float] = []
    for _ in range(runs):
        for samples in (cold, cached):
            start = time.monotonic()
            stream = provider.stream(list(messages), [], CancelToken())
            async for _event in stream:
                samples.append((time.monotonic() - start) * 1000.0)
                break
    cold_median, cold_p95 = median_p95(cold)
    cached_median, cached_p95 = median_p95(cached)
    return (
        f"qwen: TTFT {QWEN_PROMPT_TOKENS}-token prompt: cold median {cold_median:.0f} ms "
        f"(p95 {cold_p95:.0f}), cached median {cached_median:.0f} ms "
        f"(p95 {cached_p95:.0f}) (n={runs} each)"
    )


async def _run_async(names: Sequence[str], runs: int) -> list[str]:
    reports: list[str] = []
    for name in names:
        if name == "kokoro":
            reports.append(await bench_kokoro(runs))
        elif name == "parakeet":
            reports.append(await bench_parakeet(runs))
        elif name == "qwen":
            reports.append(await bench_qwen(runs))
    return reports


def run_bench(engines: str, *, runs: int = 5, out: Callable[[str], None] = print) -> int:
    """Run the requested engine benchmarks under the GPU lock; 0 on success."""
    names = parse_engines(engines)
    if runs <= 0:
        msg = "runs must be positive"
        raise BenchError(msg)
    load = load_avg()
    out(f"models bench: {' '.join(str(value) for value in load)} (load_avg 1/5/15)")
    qwen_missing = "qwen" in names and qwen_provider_class() is None
    runnable = [name for name in names if name != "qwen" or not qwen_missing]
    reports: list[str] = []
    if runnable:
        with GpuLock():
            reports = asyncio.run(_run_async(runnable, runs))
    if qwen_missing:
        reports.append("qwen: skipped (MLXLocalProvider not available yet)")
    for report in reports:
        out(report)
    return 0
