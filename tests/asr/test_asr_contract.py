"""PRD FR-1.6 contract tests for the real ASR engine on the committed fixtures.

The shared protocol assertions live in ``tests/contract/test_asr_contract.py``
(Parakeet is appended to its implementation list); this module adds the
fixture-backed checks the PRD names: the final transcript of
``fixtures/audio/book_tuesday.wav`` must have WER <= 0.15 against its reference
(``normalize_en`` + ``jiwer``), partials arrive at least every 300 ms of stream
time, ``finalize()`` yields exactly one final, and the finalize latency is
printed (recorded, not gated -- this Mac is shared).
"""

from __future__ import annotations

import asyncio
import itertools
import time
from pathlib import Path

import pytest
import soundfile as sf

from duplex.asr.normalize import normalize_en
from duplex.asr.parakeet import ParakeetASR
from duplex.core.protocols import ASRStream
from duplex.core.types import ASREvent, AudioFrame
from duplex.testing.fixtures import drain, frames_from_pcm

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "audio"
BOOK_TUESDAY = FIXTURES_DIR / "book_tuesday.wav"
BOOK_TUESDAY_TEXT = FIXTURES_DIR / "book_tuesday.txt"
MAX_PARTIAL_GAP_NS = 300_000_000
MAX_WER = 0.15

pytestmark = pytest.mark.mlx


def wer(reference: str, hypothesis: str) -> float:
    import jiwer

    return float(jiwer.wer(normalize_en(reference), normalize_en(hypothesis)))


def book_tuesday_frames() -> list[AudioFrame]:
    pcm, rate = sf.read(BOOK_TUESDAY, dtype="int16")
    assert rate == 16000
    return frames_from_pcm(pcm, 16000)


async def start_consumer(stream: ASRStream) -> tuple[asyncio.Task[None], list[ASREvent]]:
    received: list[ASREvent] = []

    async def consume() -> None:
        await drain(stream.events(), received)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0)
    return task, received


@pytest.fixture
def engine() -> ParakeetASR:
    return ParakeetASR()


async def push_all(stream: ASRStream, frames: list[AudioFrame]) -> None:
    for frame in frames:
        await stream.push(frame)


async def test_book_tuesday_final_wer_at_most_015(engine: ParakeetASR) -> None:
    reference = BOOK_TUESDAY_TEXT.read_text(encoding="utf-8").strip()
    stream = engine.open("wer")
    task, received = await start_consumer(stream)

    await push_all(stream, book_tuesday_frames())
    final = await stream.finalize()
    print(f"\nparakeet final: {final.text!r} (wer {wer(reference, final.text):.3f})")

    await stream.aclose()
    await asyncio.wait_for(task, timeout=5.0)
    assert final.kind == "final"
    assert wer(reference, final.text) <= MAX_WER
    assert [event for event in received if event.kind == "final"] == [final]
    await engine.aclose()


async def test_partials_at_least_every_300ms_and_one_final(engine: ParakeetASR) -> None:
    stream = engine.open("cadence")
    task, received = await start_consumer(stream)
    frames = book_tuesday_frames()

    await push_all(stream, frames)
    start = time.monotonic()
    final = await stream.finalize()
    latency_ms = (time.monotonic() - start) * 1000.0
    print(f"\nparakeet finalize latency ({len(frames) * 20} ms turn): {latency_ms:.0f} ms")

    await stream.aclose()
    await asyncio.wait_for(task, timeout=5.0)

    partials = [event for event in received if event.kind == "partial"]
    assert partials, "the streaming decoder must produce partials"
    gaps = [later.t_mono_ns - earlier.t_mono_ns for earlier, later in itertools.pairwise(partials)]
    assert max(gaps) <= MAX_PARTIAL_GAP_NS
    assert all(event.turn_id == 0 for event in partials)
    assert [event for event in received if event.kind == "final"] == [final]
    await engine.aclose()


async def test_finalize_resets_and_the_next_turn_has_its_own_final(
    engine: ParakeetASR,
) -> None:
    stream = engine.open("reset")
    task, received = await start_consumer(stream)
    frames = book_tuesday_frames()

    await push_all(stream, frames)
    first = await stream.finalize()
    assert first.turn_id == 0

    await push_all(stream, frames)
    second = await stream.finalize()
    assert second.turn_id == 1
    assert second.text == first.text

    await stream.aclose()
    await asyncio.wait_for(task, timeout=5.0)
    finals = [event for event in received if event.kind == "final"]
    assert [event.turn_id for event in finals] == [0, 1]
    await engine.aclose()


async def test_finalize_without_audio_is_an_empty_final(engine: ParakeetASR) -> None:
    stream = engine.open("empty")
    task, received = await start_consumer(stream)
    final = await stream.finalize()
    await stream.aclose()
    await asyncio.wait_for(task, timeout=5.0)
    assert final.text == ""
    assert final.turn_id == 0
    assert received == [final]
    await engine.aclose()


def test_the_engine_parameterizes_the_fixture_check_only() -> None:
    """Guard against an accidental skip of the WER fixture (it must exist)."""
    assert BOOK_TUESDAY.is_file()
    assert BOOK_TUESDAY_TEXT.is_file()
