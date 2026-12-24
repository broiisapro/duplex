"""Trimming the silence a synthetic voice adds around its words (no model needed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from duplex.audio.levels import windowed_dbfs
from duplex.core.cancel import CancelToken
from duplex.tts._silence import FRAME_SAMPLES, trim_silence
from duplex.tts.kokoro_mlx import KokoroTTS


def noise(ms: int, dbfs: float) -> np.ndarray:
    """Noise at a level, 24 kHz int16."""
    rng = np.random.default_rng(0)
    return np.rint(rng.normal(0.0, 32768 * 10 ** (dbfs / 20), 24 * ms)).astype(np.int16)


LEVELS = ((320, -85), (40, -55), (400, -20), (300, -85), (400, -20), (500, -85))


def utterance() -> np.ndarray:
    """320 ms of near silence, a quiet onset, speech with a pause in it, 500 ms of near silence."""
    return np.concatenate([noise(ms, dbfs) for ms, dbfs in LEVELS])


SPEECH = utterance()[24 * 320 : -24 * 500]


def around(trimmed: np.ndarray) -> tuple[float, float]:
    """Milliseconds left before and after the speech, which must be there unchanged."""
    for start in range(0, len(trimmed) - len(SPEECH) + 1, FRAME_SAMPLES):
        if np.array_equal(trimmed[start : start + len(SPEECH)], SPEECH):
            return start / 24, (len(trimmed) - len(SPEECH) - start) / 24
    pytest.fail("the speech was cut or changed")


@pytest.mark.parametrize(
    ("text", "after_ms"),
    [
        ("We open at nine.", 360),
        ("Is that right?", 360),
        ('She said "yes."', 360),
        ("Let me check that,", 160),
        ("I have you down for the first one on Tuesday the", 60),
    ],
)
def test_the_pause_that_stays_fits_how_the_text_ends(text: str, after_ms: int) -> None:
    assert around(trim_silence(utterance(), text)) == (40, after_ms)


def test_short_silence_is_not_made_longer() -> None:
    pcm = np.concatenate([noise(20, -85), noise(400, -20), noise(40, -85)])
    assert np.array_equal(trim_silence(pcm, "Yes."), pcm)


def test_audio_without_a_sound_stays_as_it_is() -> None:
    pcm = noise(200, -85)
    assert np.array_equal(trim_silence(pcm, "Yes."), pcm)


def test_the_last_partial_frame_is_filled_up_and_counts() -> None:
    pcm = np.concatenate([noise(400, -85), noise(410, -20)])
    trimmed = trim_silence(pcm, "Yes.")
    assert len(trimmed) == 24 * (40 + 420)
    assert np.array_equal(trimmed[24 * 40 : 24 * 450], pcm[24 * 400 :])


class RenderedHost:
    """A model host that returns finished audio."""

    async def submit(self, *_: Any, **__: Any) -> np.ndarray:
        return utterance()


class VoiceFolder:
    """A registry with one (empty) voice file."""

    def __init__(self, root: Path) -> None:
        (root / "voices").mkdir()
        (root / "voices" / "af_heart.safetensors").touch()
        self._root = root

    def model_path(self, _: str) -> Path:
        return self._root


async def test_the_engine_starts_speaking_at_once_and_loses_no_sound(tmp_path: Path) -> None:
    host: Any = RenderedHost()
    registry: Any = VoiceFolder(tmp_path)
    tts = KokoroTTS(registry=registry, host=host)
    frames = [f async for f in tts.synthesize("We open at nine.", "af_heart", CancelToken())]
    assert all(len(frame.pcm) == FRAME_SAMPLES for frame in frames)
    played = np.concatenate([frame.pcm for frame in frames])
    assert around(played) == (40, 360)

    def heard_ms(pcm: np.ndarray) -> int:
        audible = np.flatnonzero(windowed_dbfs(pcm, 24000, 20) > -45)
        return int(audible[-1] - audible[0] + 1) * 20

    assert heard_ms(played) == heard_ms(utterance())
