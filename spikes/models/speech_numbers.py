"""What the recogniser writes down when it hears the agent's own echo, on a Mac in CI.

Pass this file to pytest. It isn't in the normal test run.
Results go to ``$RUNNER_TEMP/on-demand``, which the workflow keeps.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from duplex.asr.normalize import normalize_en
from duplex.asr.parakeet import ParakeetASR
from duplex.audio import frames_from_pcm
from duplex.audio.resample import resample
from duplex.core.cancel import CancelToken
from duplex.models.gpu_lock import GpuLock
from duplex.tts.kokoro_mlx import KokoroTTS

pytestmark = pytest.mark.skipif("RUNNER_TEMP" not in os.environ, reason="only for a CI machine")

ENGLISH = [
    "Hi, you've reached the Harbourview Physio demo line. I'm an AI assistant.",
    "We have an opening on Tuesday at two with Priya. Would that suit you?",
    "That's an Initial Assessment with Priya Chandrasekhar on Tuesday, November 3 at 2:00 PM.",
    "You're booked with Priya Chandrasekhar on Tuesday at 2:00 PM.",
    "Is there anything else I can help with?",
    "We're open from eight until six on weekdays, and until one on Saturdays.",
    "An initial assessment takes about an hour and costs one hundred and ten dollars.",
    "Sorry, I didn't manage that. Could you say it again?",
    "Please bring your health card and wear something comfortable.",
    "You can reach us at the front desk during opening hours.",
]
FRENCH = [
    "Bonjour, vous êtes bien à la ligne de démonstration de Harbourview Physio.",
    "Ce serait une évaluation initiale avec Priya Chandrasekhar le mardi 3 novembre à 14 heures.",
    "C'est réservé avec Priya Chandrasekhar mardi à 14 heures.",
    "Puis-je vous aider avec autre chose ?",
    "Nous sommes ouverts de huit heures à dix-huit heures en semaine.",
]
SPOKEN = [("bf_emma", text) for text in ENGLISH] + [("ff_siwis", text) for text in FRENCH]


async def _hear(asr: ParakeetASR, pcm: np.ndarray) -> tuple[list[tuple[int, str]], str]:
    stream = asr.open("x")
    partials: list[tuple[int, str]] = []
    started = time.monotonic()

    async def drain() -> None:
        async for event in stream.events():
            if event.kind == "partial":
                partials.append((round(1000 * (time.monotonic() - started)), event.text))  # noqa: PERF401

    events = asyncio.create_task(drain())
    for at, frame in enumerate(frames_from_pcm(pcm, 16000, 0)):
        await asyncio.sleep(max(0.0, started + 0.02 * at - time.monotonic()))  # as it is spoken
        await stream.push(frame)
    final = await stream.finalize()
    await stream.aclose()
    await events
    return partials, final.text


def _echo(speech: np.ndarray, level_db: int, room: bool, noise: np.random.Generator) -> np.ndarray:
    """``speech`` as a microphone picks it up, with 600 ms of the quiet line after it."""
    sound = np.concatenate([speech.astype(np.float64), np.zeros(9600)])
    if room:
        tail = noise.standard_normal(4800) * np.exp(-np.arange(4800) / 1200) * 0.05
        tail[0] = 1.0
        sound = np.convolve(sound, tail)[: len(sound)]
    sound = sound * 10 ** (level_db / 20) + noise.standard_normal(len(sound)) * 8
    return np.clip(np.rint(sound), -32768, 32767).astype(np.int16)


async def _measure() -> list[dict[str, object]]:
    asr, tts, noise = ParakeetASR(), KokoroTTS(), np.random.default_rng(8)
    rows: list[dict[str, object]] = []
    for voice, text in SPOKEN:
        frames = [frame.pcm async for frame in tts.synthesize(text, voice, CancelToken())]
        speech = resample(np.concatenate(frames), 24000, 16000)
        for level_db in (-10, -25):
            for room in (False, True):
                for ms in (400, 700, 1000, 1500, 2500):
                    heard = _echo(speech[: ms * 16], level_db, room, noise)
                    partials, final = await _hear(asr, heard)
                    rows.append(
                        {
                            "text": text,
                            "voice": voice,
                            "level_db": level_db,
                            "room": room,
                            "ms": ms,
                            "partials": partials,
                            "final": final,
                        }
                    )
    await tts.aclose()
    await asr.aclose()
    return rows


def test_what_an_echo_becomes() -> None:
    with GpuLock():
        rows = asyncio.run(_measure())
    for level_db in (-10, -25):
        kinds = {"nothing": 0, "its own words": 0, "other words": 0}
        for row in rows:
            if row["level_db"] == level_db:
                heard = row["partials"]
                assert isinstance(heard, list)
                said = f" {normalize_en(heard[-1][1] if heard else '')} "
                own = f" {normalize_en(str(row['text']))} "
                kind = "other words" if said not in own else "its own words"
                kinds["nothing" if not said.strip() else kind] += 1
        print(level_db, "dB:", kinds)
    out = Path(os.environ["RUNNER_TEMP"]) / "on-demand"
    out.mkdir(exist_ok=True)
    (out / "echo.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
