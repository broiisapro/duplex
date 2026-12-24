"""KokoroTTS tests: the allowlist, argument validation and the MLX engine.

The allowlist/lock and validation tests run everywhere; the synthesis tests
are ``mlx``-marked and hold the GPU lock through the pytest plugin.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from duplex.audio.levels import windowed_dbfs
from duplex.core.cancel import CancelToken
from duplex.models.host import ModelHost
from duplex.models.registry import registry_from_env
from duplex.testing.fakes import FakeTTS
from duplex.tts import voice_for
from duplex.tts.kokoro_mlx import DEFAULT_ALLOWLIST_PATH, KokoroTTS, load_allowlist

FIXTURE_TEXT = "I'd like to book an appointment."
TWO_WORDS = "hello there"
EIGHT_WORDS = "hello there i would like to book now"
MIN_RMS_DBFS = -45.0


def lock_voice_ids() -> set[str]:
    """Voice ids pinned under ``voices/`` in the model lock for Kokoro."""
    model = registry_from_env().lock.model("kokoro")
    return {
        Path(entry.path).stem
        for entry in model.files
        if entry.path.startswith("voices/") and entry.path.endswith(".safetensors")
    }


def collect_rms_dbfs(pcm: np.ndarray) -> float:
    if not pcm.size:
        return -np.inf
    return float(20.0 * np.log10(np.sqrt(np.mean((pcm.astype(np.float64) / 32768.0) ** 2))))


async def synthesize(tts: KokoroTTS, text: str, voice: str) -> np.ndarray:
    frames = [frame async for frame in tts.synthesize(text, voice, CancelToken())]
    if not frames:
        return np.empty(0, dtype=np.int16)
    return np.concatenate([frame.pcm for frame in frames])


def test_allowlist_equals_the_lock_voice_files() -> None:
    allowlist = load_allowlist()
    assert set(allowlist) == lock_voice_ids()
    assert allowlist[0] == "af_heart"
    assert len(allowlist) == len(set(allowlist))


def test_the_fake_engine_has_the_same_voices() -> None:
    assert set(FakeTTS().voices()) == set(load_allowlist())


@pytest.mark.parametrize(
    ("language", "voice"), [("en", "af_heart"), ("fr", "ff_siwis"), ("de", "af_heart")]
)
def test_the_agent_has_a_voice_for_each_language(language: str, voice: str) -> None:
    assert voice_for(language) == voice
    assert voice in load_allowlist()


def test_allowlist_path_is_the_committed_config_file() -> None:
    assert DEFAULT_ALLOWLIST_PATH.name == "voices.allowlist"
    assert DEFAULT_ALLOWLIST_PATH.is_file()
    assert load_allowlist(DEFAULT_ALLOWLIST_PATH) == load_allowlist()


def test_unknown_voice_raises_before_any_model_work() -> None:
    tts = KokoroTTS()
    with pytest.raises(ValueError, match="unknown voice"):
        tts.synthesize("hello", "no_such_voice", CancelToken())


async def test_empty_text_yields_no_frames() -> None:
    tts = KokoroTTS()
    assert [frame async for frame in tts.synthesize("   ", "af_heart", CancelToken())] == []


@pytest.mark.mlx
async def test_frames_are_exactly_480_samples_at_24khz() -> None:
    tts = KokoroTTS()
    start = time.monotonic()
    frames = []
    first_frame_ms: float | None = None
    async for frame in tts.synthesize(FIXTURE_TEXT, "af_heart", CancelToken()):
        if first_frame_ms is None:
            first_frame_ms = (time.monotonic() - start) * 1000.0
        frames.append(frame)
    print(f"kokoro TTFA ({len(FIXTURE_TEXT.split())} words): {first_frame_ms:.0f} ms")
    assert frames
    for frame in frames:
        assert frame.sample_rate == 24000
        assert frame.pcm.dtype == np.int16
        assert len(frame.pcm) == 480
    await tts.aclose()


@pytest.mark.mlx
async def test_duration_grows_with_the_text() -> None:
    tts = KokoroTTS()
    short = await synthesize(tts, TWO_WORDS, "am_adam")
    long = await synthesize(tts, EIGHT_WORDS, "am_adam")
    assert short.size > 0
    assert long.size > short.size * 1.5
    await tts.aclose()


@pytest.mark.mlx
async def test_agent_voice_is_audible_above_minus_45_dbfs() -> None:
    tts = KokoroTTS()
    pcm = await synthesize(tts, "You've reached the clinic.", "af_heart")
    assert collect_rms_dbfs(pcm) > MIN_RMS_DBFS
    await tts.aclose()


@pytest.mark.mlx
async def test_the_first_sound_comes_within_100_ms_of_audio() -> None:
    tts = KokoroTTS()
    for text in ("Sure.", "How can I help?", "Four or five on Thursday, which is better?"):
        levels = windowed_dbfs(await synthesize(tts, text, "af_heart"), 24000, 20)
        audible = np.flatnonzero(levels > MIN_RMS_DBFS)
        assert audible[0] * 20 <= 100, text
        assert (len(levels) - 1 - audible[-1]) * 20 <= 460, text
    await tts.aclose()


@pytest.mark.mlx
async def test_cancel_stops_within_one_frame() -> None:
    tts = KokoroTTS()
    cancel = CancelToken()
    frames = []
    async for frame in tts.synthesize("one two three four five six", "bf_emma", cancel):
        frames.append(frame)
        cancel.set()
    assert len(frames) == 1
    await tts.aclose()


@pytest.mark.mlx
async def test_synthesis_is_deterministic() -> None:
    tts = KokoroTTS()
    first = await synthesize(tts, TWO_WORDS, "bm_george")
    second = await synthesize(tts, TWO_WORDS, "bm_george")
    assert first.size > 0
    deltas = np.abs(first.astype(np.int32) - second.astype(np.int32))
    assert int(deltas.max()) <= 1, f"max sample delta {int(deltas.max())}"
    await tts.aclose()


@pytest.mark.mlx
async def test_warm_up_loads_the_model_and_synthesizes() -> None:
    tts = KokoroTTS()
    start = time.monotonic()
    await tts.warm_up()
    print(f"kokoro warm_up (cold load + one phrase): {time.monotonic() - start:.1f} s")
    start = time.monotonic()
    frames = [frame async for frame in tts.synthesize(TWO_WORDS, "af_heart", CancelToken())]
    warm_ms = (time.monotonic() - start) * 1000.0
    print(f"kokoro TTFA after warm_up: {warm_ms:.0f} ms")
    assert frames
    await tts.aclose()


@pytest.mark.mlx
async def test_every_allowlisted_voice_synthesizes() -> None:
    tts = KokoroTTS()
    for voice in tts.voices():
        pcm = await synthesize(tts, "yes", voice)
        assert pcm.size > 0, f"voice {voice} produced no audio"
    await tts.aclose()


@pytest.mark.mlx
async def test_french_audio_has_the_right_length() -> None:
    tts = KokoroTTS()
    text = "Votre rendez-vous est le mardi 3 mars à 14 h 30, et la séance coûte 85 $."
    pcm = await synthesize(tts, text, voice_for("fr"))
    # About 27 syllables, and people say 4 to 7 a second.
    assert 3.5 <= pcm.size / tts.sample_rate <= 7.5
    await tts.aclose()


class SaysNothing:
    """Stands in for the model and keeps what it was asked to say (needs MLX, no weights)."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []

    def generate(self, text: str, *, lang_code: str, **_: Any) -> Iterator[Any]:
        self.asked.append((lang_code, text))
        return iter(())


@pytest.mark.mlx
async def test_a_french_voice_reads_french_and_the_others_english() -> None:
    model = SaysNothing()
    tts = KokoroTTS(host=ModelHost("says-nothing", lambda: model))
    for voice in ("ff_siwis", "af_heart", "bf_emma"):
        await synthesize(tts, "21", voice)
    assert model.asked == [("f", "vingt et un"), ("a", "twenty-one"), ("a", "twenty-one")]
    await tts.aclose()
