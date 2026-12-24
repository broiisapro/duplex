"""Word errors on long turns, and the time they take, on a Mac in CI.

Pass this file to pytest. It isn't in the normal test run.
Results go to ``$RUNNER_TEMP/on-demand``, which the workflow keeps.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import jiwer
import numpy as np
import pytest

from duplex.asr.normalize import normalize_en
from duplex.asr.parakeet import ParakeetASR
from duplex.audio import frames_from_pcm
from duplex.core.protocols import ASREvent
from duplex.models.gpu_lock import GpuLock
from duplex_eval.datasets import DATASETS, DatasetError, load_utterances, pull_dataset

pytestmark = pytest.mark.skipif("RUNNER_TEMP" not in os.environ, reason="only for a CI machine")


def _out() -> Path:
    out = Path(os.environ["RUNNER_TEMP"]) / "on-demand"
    out.mkdir(exist_ok=True)
    return out


async def _hear(asr: ParakeetASR, pcm: np.ndarray) -> ASREvent:
    stream = asr.open("x")

    async def drain() -> None:
        async for _ in stream.events():
            pass

    events = asyncio.create_task(drain())
    for frame in frames_from_pcm(pcm, 16000, 0):
        await stream.push(frame)
    final = await stream.finalize()
    await stream.aclose()
    await events
    return final


async def _measure() -> dict[str, object]:
    """Word errors on the clips over 15 s, and the time a final takes by length."""
    utterances = load_utterances()
    rows, times = [], []
    limits = {"60 s": 60.0, "15 s": 15.0}
    for name, limit in limits.items():
        asr = ParakeetASR(max_turn_seconds=limit)
        for said in utterances:
            if len(said.pcm) <= 15 * 16000:
                continue
            final = await _hear(asr, said.pcm)
            rows.append([name, normalize_en(said.text), normalize_en(final.text)])
        picked = [row for row in rows if row[0] == name]
        got = jiwer.process_words([row[1] for row in picked], [row[2] for row in picked])
        print(f"limit {name}: {len(picked)} clips, WER {got.wer:.2%}, deleted {got.deletions}")
        await asr.aclose()
    asr = ParakeetASR()
    speech = np.concatenate([said.pcm for said in utterances[:40]])
    await _hear(asr, speech[: 16000 * 5])  # loads the model
    for seconds in (5, 10, 15, 20, 30, 45, 60) * 5:
        stream = asr.open("t")
        for frame in frames_from_pcm(speech[: 16000 * seconds], 16000, 0):
            stream._turn_arrays.append(frame.pcm)  # no partials beside it
        started = time.monotonic()
        final = await stream.finalize()
        took = 1000 * (time.monotonic() - started)
        times.append((seconds, took, len(final.text.split())))
        await stream.aclose()
    for seconds in (5, 10, 15, 20, 30, 45, 60):
        took = sorted(ms for length, ms, _ in times if length == seconds)
        words = {count for length, _, count in times if length == seconds}
        print(
            f"final of {seconds} s: median {took[2]:.0f} ms, worst {took[-1]:.0f} ms, words {words}"
        )
    await asr.aclose()
    return {"rows": rows, "times": times, "load": os.getloadavg()}


def test_long_turns() -> None:
    name = "librispeech-test-clean"
    try:
        pull_dataset(name, n=200, seed=1234)
    except DatasetError as error:  # the server is busy at times; the checksum is the same
        print("using the mirror:", error)
        mirror = "https://openslr.trmal.net/resources/12/test-clean.tar.gz"
        DATASETS[name] = replace(DATASETS[name], url=mirror)
        pull_dataset(name, n=200, seed=1234)
    with GpuLock():
        result = asyncio.run(_measure())
    (_out() / "words.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
