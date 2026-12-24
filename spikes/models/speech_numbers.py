"""Word errors on normal and phone sound, on a Mac in CI.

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
import soundfile as sf

from duplex.asr.normalize import normalize_en
from duplex.asr.parakeet import ParakeetASR
from duplex.audio import frames_from_pcm, phone_quality
from duplex.core.protocols import ASREvent
from duplex.models.gpu_lock import GpuLock
from duplex_eval.datasets import DATASETS, DatasetError, load_utterances, pull_dataset

pytestmark = pytest.mark.skipif("RUNNER_TEMP" not in os.environ, reason="only for a CI machine")
ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "fixtures" / "audio"
BUDGET_S = 25 * 60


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
    asr = ParakeetASR()
    french, rate = sf.read(FIXTURES / "french.wav", dtype="int16")
    assert rate == 16000
    heard = []
    for name, pcm in (("normal", french), ("phone", phone_quality(french, 16000))):
        final = await _hear(asr, pcm)
        heard.append((name, final.language, final.text))
        print("FRENCH", *heard[-1], flush=True)
    utterances = load_utterances()
    order = np.random.default_rng(7).permutation(len(utterances))
    rows = []
    end = time.monotonic() + BUDGET_S
    for index in order:
        if time.monotonic() > end:
            break
        said = utterances[index]
        normal = await _hear(asr, said.pcm)
        phone = await _hear(asr, phone_quality(said.pcm, 16000))
        rows.append([normalize_en(text) for text in (said.text, normal.text, phone.text)])
    await asr.aclose()
    for name, column in (("normal", 1), ("phone", 2)):
        got = jiwer.process_words([row[0] for row in rows], [row[column] for row in rows])
        words = got.hits + got.substitutions + got.deletions
        print(
            f"{name}: {len(rows)} of {len(utterances)} clips, {words} words, WER {got.wer:.2%},"
            f" sub {got.substitutions} del {got.deletions} ins {got.insertions}",
            flush=True,
        )
    return {"french": heard, "rows": rows, "load": os.getloadavg()}


def test_word_errors_normal_and_phone() -> None:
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
