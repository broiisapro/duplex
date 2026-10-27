"""Two-call real-engine roundtrip (mlx-marked; holds the GPU lock).

Runs the same `duplex-eval roundtrip` evaluation path as the LiveKit command,
but over the in-process loopback transport: the real engines (local LLM,
Kokoro) produce the agent audio and the caller-side ASR transcribes what was
actually played. The duration reference is the loopback transport's exact
``played_samples``. The LiveKit transport is exercised separately against a
running real server, where the duration reference is the server's outbound
frame count from ``GET /api/sessions/{id}/stats``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from duplex_eval.cli.synth_cache import DEFAULT_EXPORT
from duplex_eval.roundtrip import run_roundtrip
from duplex_eval.synth import CallerSynth

pytestmark = [pytest.mark.mlx]


async def test_roundtrip_real_engines_two_short_calls(tmp_path: Path) -> None:
    if not (DEFAULT_EXPORT / "manifest.json").is_file():
        pytest.skip("no committed caller audio export (evals/fixtures/audio/ci)")

    report = await run_roundtrip(
        transport="loopback",
        engines="real",
        n=2,
        out_dir=tmp_path,
        synth=CallerSynth(None, tmp_path / "cache", export_dir=DEFAULT_EXPORT),
    )

    assert len(report.turns) >= 2, report.notes
    assert report.wer <= 0.10, report.line()
    assert report.duration_error is not None
    assert abs(report.duration_error) <= 0.02, report.line()
    assert report.passed, [failure.reason for failure in report.failures]
    assert any("played_samples" in note for note in report.notes)
