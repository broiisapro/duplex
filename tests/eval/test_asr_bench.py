"""ASR benchmark: streaming path, WER arithmetic and the CLI contract."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from duplex.core.protocols import ASRStream
from duplex.testing.fakes import FakeASR
from duplex_eval.asr_bench import (
    ASR_BENCH_FORMAT,
    AsrBenchError,
    AsrBenchResult,
    UtteranceResult,
    result_payload,
    run_bench,
    write_result,
)
from duplex_eval.cli import app as duplex_eval_app
from duplex_eval.datasets import DatasetError, DatasetUtterance

runner = CliRunner()


class StubClock:
    """Deterministic clock: sleeping advances the same timeline it reports."""

    def __init__(self) -> None:
        self._ns = 0
        self.slept_ns = 0

    def now_ns(self) -> int:
        return self._ns

    async def sleep(self, seconds: float) -> None:
        advance = round(seconds * 1_000_000_000)
        self._ns += advance
        self.slept_ns += advance

    async def sleep_until(self, t_ns: int) -> None:
        await self.sleep((t_ns - self._ns) / 1_000_000_000)


def _tone(seconds: float = 0.2, *, rate: int = 16000) -> np.ndarray:
    samples = np.arange(int(rate * seconds))
    return (np.sin(2 * np.pi * 440.0 * samples / rate) * 8000).astype(np.int16)


def _loader(texts: list[str], *, seconds: float = 0.2) -> Callable[..., list[DatasetUtterance]]:
    def load(name: str, *, n: int | None = None, seed: int | None = None) -> list[DatasetUtterance]:
        del n, seed
        pcm = _tone(seconds)
        return [
            DatasetUtterance(id=f"utt-{index}", text=text, pcm=pcm, sample_rate=16000)
            for index, text in enumerate(texts)
        ]

    return load


class _GraduatedASR:
    """One scripted final per ``open()``: the benchmark opens a stream per utterance."""

    def __init__(
        self, hypotheses: list[str], clock: StubClock, *, finalize_latency_ms: int
    ) -> None:
        self._hypotheses = list(hypotheses)
        self._clock = clock
        self._latency = finalize_latency_ms

    def open(self, session_id: str) -> ASRStream:
        text = self._hypotheses.pop(0) if self._hypotheses else ""
        return FakeASR([text], finalize_latency_ms=self._latency, clock=self._clock).open(
            session_id
        )


def _fake_factory(
    hypotheses: list[str], clock: StubClock, *, finalize_latency_ms: int = 25
) -> Callable[[], _GraduatedASR]:
    return lambda: _GraduatedASR(hypotheses, clock, finalize_latency_ms=finalize_latency_ms)


def test_wer_uses_the_eval_normalizer_and_finalize_latency() -> None:
    clock = StubClock()
    result = asyncio.run(
        run_bench(
            n=2,
            max_wer=0.2,
            loader=_loader(["Hello, world!", "The quick brown fox."]),
            asr_factory=_fake_factory(["hello word", "the quick brown fox"], clock),
            clock=clock,
        )
    )

    assert result.n == 2
    assert result.wer == pytest.approx(1 / 6)
    assert result.utterances[0].wer == pytest.approx(0.5)
    assert result.finalize_p50_ms == pytest.approx(25.0)
    assert result.passed is True
    assert result.line() == "ASR-BENCH: WER 16.7% (n=2) PASS"


def test_a_run_above_the_limit_fails() -> None:
    clock = StubClock()
    result = asyncio.run(
        run_bench(
            n=1,
            max_wer=0.02,
            loader=_loader(["one two three"]),
            asr_factory=_fake_factory(["one nope three"], clock),
            clock=clock,
        )
    )

    assert result.passed is False
    assert result.line() == "ASR-BENCH: WER 33.3% (n=1) FAIL"


def test_real_time_pacing_waits_one_frame_between_pushes_and_fast_does_not() -> None:
    paced_clock = StubClock()
    asyncio.run(
        run_bench(
            n=1,
            loader=_loader(["hello there"], seconds=0.2),
            asr_factory=_fake_factory(["hello there"], paced_clock, finalize_latency_ms=0),
            clock=paced_clock,
        )
    )
    assert paced_clock.slept_ns == 9 * 20 * 1_000_000

    fast_clock = StubClock()
    asyncio.run(
        run_bench(
            n=1,
            fast=True,
            loader=_loader(["hello there"], seconds=0.2),
            asr_factory=_fake_factory(["hello there"], fast_clock, finalize_latency_ms=0),
            clock=fast_clock,
        )
    )
    assert fast_clock.slept_ns == 0


def test_dataset_errors_are_reported_as_benchmark_errors() -> None:
    def failing(
        name: str, *, n: int | None = None, seed: int | None = None
    ) -> list[DatasetUtterance]:
        del name, n, seed
        raise DatasetError("run `duplex-eval datasets pull librispeech-test-clean` first")

    with pytest.raises(AsrBenchError, match="datasets pull"):
        asyncio.run(run_bench(n=1, loader=failing))


def test_invalid_options_are_rejected_before_loading() -> None:
    with pytest.raises(AsrBenchError, match="n must be positive"):
        asyncio.run(run_bench(n=0))
    with pytest.raises(AsrBenchError, match="max_wer"):
        asyncio.run(run_bench(max_wer=1.5))


def test_a_french_dataset_is_scored_with_the_french_normalizer() -> None:
    clock = StubClock()
    result = asyncio.run(
        run_bench(
            "fleurs-fr",
            n=1,
            loader=_loader(["L\u2019été, à 9h."]),
            asr_factory=_fake_factory(["l'été à 9 heures"], clock),
            clock=clock,
        )
    )

    assert result.utterances[0].reference == "l été à 9 heures"
    assert result.utterances[0].hypothesis == "l été à 9 heures"
    assert result.wer == 0.0


def _result(wer: float) -> AsrBenchResult:
    return AsrBenchResult(
        dataset="librispeech-test-clean",
        n=1,
        seed=1234,
        max_wer=0.08,
        wer=wer,
        finalize_p50_ms=120.0,
        finalize_p95_ms=150.0,
        utterances=(
            UtteranceResult(
                id="19-198-0000",
                reference="hello world",
                hypothesis="hello word",
                wer=0.5,
                finalize_ms=120.0,
            ),
        ),
    )


def test_result_json_is_deterministic_and_complete(tmp_path: Path) -> None:
    path = write_result(_result(0.05), tmp_path / "result.json")

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["format"] == ASR_BENCH_FORMAT
    assert payload["passed"] is True
    assert payload["finalize_ms"] == {"p50": 120.0, "p95": 150.0}
    assert payload["utterances"][0]["id"] == "19-198-0000"
    assert result_payload(_result(0.05)) == payload
    assert not list(path.parent.glob("*.tmp"))


def _patch_run(monkeypatch: pytest.MonkeyPatch, result: AsrBenchResult) -> None:
    async def fake(*args: object, **kwargs: object) -> AsrBenchResult:
        return result

    monkeypatch.setattr("duplex_eval.asr_bench.run_bench", fake)


def test_cli_prints_the_exact_line_and_writes_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_run(monkeypatch, _result(0.05))
    out = tmp_path / "result.json"

    result = runner.invoke(
        duplex_eval_app,
        [
            "asr-bench",
            "--dataset",
            "librispeech-test-clean",
            "--n",
            "1",
            "--out",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "ASR-BENCH: WER 5.0% (n=1) PASS"
    assert out.is_file()


def test_cli_exits_one_on_a_failing_wer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_run(monkeypatch, _result(0.12))

    result = runner.invoke(
        duplex_eval_app,
        ["asr-bench", "--dataset", "librispeech-test-clean", "--out", str(tmp_path / "r.json")],
    )

    assert result.exit_code == 1
    assert result.stdout.strip() == "ASR-BENCH: WER 12.0% (n=1) FAIL"


def test_cli_reports_a_missing_dataset_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*args: object, **kwargs: object) -> AsrBenchResult:
        raise AsrBenchError("librispeech-test-clean is not in the dataset cache")

    monkeypatch.setattr("duplex_eval.asr_bench.run_bench", fail)

    result = runner.invoke(duplex_eval_app, ["asr-bench", "--dataset", "librispeech-test-clean"])

    assert result.exit_code == 2
    assert "asr-bench: librispeech-test-clean is not in the dataset cache" in result.output
    assert "Traceback" not in result.output


@pytest.mark.mlx
def test_five_real_librispeech_utterances() -> None:
    """The real streaming path on five cached test-clean utterances (GPU lock)."""
    from duplex_eval.datasets import load_manifest

    try:
        load_manifest("librispeech-test-clean")
    except DatasetError:
        pytest.skip("run `duplex-eval datasets pull librispeech-test-clean` first")

    result = asyncio.run(run_bench(n=5, seed=1234, fast=True))

    assert result.n == 5
    assert result.wer <= 0.08
    assert result.passed is True
    assert result.finalize_p50_ms is not None
    assert result.finalize_p50_ms >= 0
    assert all(item.hypothesis for item in result.utterances)
