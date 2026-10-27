"""Real-engine smoke: the `smoke` suite end to end (mlx-marked, opt-in by marker).

The test runs four short scenarios through the in-process loopback transport
with the real engines (Parakeet/Whisper, the local MLX LLM, Kokoro). It is
marked ``mlx`` so the GPU-lock plugin serializes it and the ordinary unit run
never loads a model. Caller audio comes from the committed `ci` export (real
speech, no Kokoro load in the caller path), so the ASR sees actual audio.

It asserts the run completed and produced one record per scenario; scenario
success is reported by the run itself, not asserted here, so a model-quality
regression does not turn the plumbing test into a second eval gate.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from duplex_eval.runner import DEFAULT_CACHE_DIR, DEFAULT_EXPORT_DIR, RunOptions, run_suite
from duplex_eval.synth import CallerSynth

pytestmark = [pytest.mark.mlx, pytest.mark.livekit]


async def test_real_engine_smoke_suite_runs_end_to_end(tmp_path: Path) -> None:
    if not (DEFAULT_EXPORT_DIR / "manifest.json").is_file():
        pytest.skip("no committed caller audio export (evals/fixtures/audio/ci)")

    result = await run_suite(
        RunOptions(
            suite="smoke",
            engines="real",
            llm="mlx",
            transport="loopback",
            sessions=(1,),
            seed=1234,
            out=tmp_path / "smoke",
            timeout_s=240.0,
        ),
        synth=CallerSynth(None, DEFAULT_CACHE_DIR, export_dir=DEFAULT_EXPORT_DIR),
    )

    assert result.total == 4
    assert len(result.records) == 4
    assert all(record.ended_reason for record in result.records), [
        (record.scenario_id, record.ended_reason, record.errors) for record in result.records
    ]
    assert all(record.utterances for record in result.records)
    assert (tmp_path / "smoke" / "summary.json").is_file()
