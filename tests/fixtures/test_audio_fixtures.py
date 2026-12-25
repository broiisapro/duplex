"""The committed speech fixtures (``fixtures/audio``) — no models needed.

``make_fixtures.py`` synthesizes every WAV with a caller voice and pads the
speech with exactly 500 ms of digital silence, so the boundaries in
``labels.json`` can be re-derived from the waveform and must match within
10 ms. ``noise_only.wav`` is seeded pink noise at -30 dBFS with no speech.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "audio"
LABELS_PATH = FIXTURES_DIR / "labels.json"
SAMPLE_RATE = 16000
WINDOW_SAMPLES = 160  # 10 ms
SPEECH_THRESHOLD_DBFS = -45.0
NOISE_CEILING_DBFS = -20.0
FULL_SCALE = 32768.0
PAD_SAMPLES = 8000  # 500 ms
#: `ff_siwis` is the only French voice, so French callers have it too.
CALLER_VOICES = frozenset({"af_bella", "am_adam", "am_michael", "bf_emma", "bm_george", "ff_siwis"})
SPEECH_CLIPS = (
    "book_tuesday.wav",
    "hours.wav",
    "complete.wav",
    "incomplete.wav",
    "mmhm.wav",
    "french.wav",
)


@pytest.fixture(scope="module")
def labels() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def audio() -> dict[str, tuple[np.ndarray, int]]:
    loaded: dict[str, tuple[np.ndarray, int]] = {}
    for path in sorted(FIXTURES_DIR.glob("*.wav")):
        pcm, rate = sf.read(path, dtype="int16")
        loaded[path.name] = (pcm, int(rate))
    return loaded


def window_levels_dbfs(pcm: np.ndarray) -> np.ndarray:
    windows = pcm[: len(pcm) - len(pcm) % WINDOW_SAMPLES]
    blocks = windows.reshape(-1, WINDOW_SAMPLES).astype(np.float64)
    rms = np.sqrt(np.mean(blocks**2, axis=1))
    return 20.0 * np.log10(np.maximum(rms, 1e-12) / FULL_SCALE)


def test_every_wav_has_a_label_entry(labels: dict[str, Any], audio: dict[str, Any]) -> None:
    assert set(labels["files"]) == set(audio)
    assert labels["silence_ms"] == 500
    assert labels["model"] == "mlx-community/Kokoro-82M-bf16"
    assert len(labels["revision"]) == 40


@pytest.mark.parametrize("name", sorted(SPEECH_CLIPS))
def test_speech_clips_are_16k_mono_int16(
    name: str, labels: dict[str, Any], audio: dict[str, tuple[np.ndarray, int]]
) -> None:
    pcm, rate = audio[name]
    assert rate == SAMPLE_RATE
    assert pcm.dtype == np.int16
    assert pcm.ndim == 1
    assert labels["files"][name]["sample_rate"] == SAMPLE_RATE
    assert labels["files"][name]["voice"] in CALLER_VOICES
    assert labels["files"][name]["text"]


@pytest.mark.parametrize("name", sorted(SPEECH_CLIPS))
def test_labels_match_the_waveform_within_10ms(
    name: str, labels: dict[str, Any], audio: dict[str, tuple[np.ndarray, int]]
) -> None:
    pcm, _ = audio[name]
    levels = window_levels_dbfs(pcm)
    above = np.nonzero(levels > SPEECH_THRESHOLD_DBFS)[0]
    assert above.size > 0, f"{name}: no speech above {SPEECH_THRESHOLD_DBFS} dBFS"
    start_ms = 1000.0 * int(above[0]) * WINDOW_SAMPLES / SAMPLE_RATE
    end_ms = 1000.0 * (int(above[-1]) + 1) * WINDOW_SAMPLES / SAMPLE_RATE
    entry = labels["files"][name]
    assert entry["speech_start_ms"] == pytest.approx(start_ms, abs=10.0)
    assert entry["speech_end_ms"] == pytest.approx(end_ms, abs=10.0)


@pytest.mark.parametrize("name", sorted(SPEECH_CLIPS))
def test_exactly_500ms_of_digital_silence_before_and_after(
    name: str, labels: dict[str, Any], audio: dict[str, tuple[np.ndarray, int]]
) -> None:
    pcm, _ = audio[name]
    assert np.all(pcm[:PAD_SAMPLES] == 0)
    assert np.all(pcm[-PAD_SAMPLES:] == 0)
    entry = labels["files"][name]
    assert entry["speech_start_ms"] >= 500.0
    assert entry["speech_end_ms"] <= len(pcm) / SAMPLE_RATE * 1000.0 - 500.0


def test_noise_only_is_3s_of_quiet_pink_noise(
    labels: dict[str, Any], audio: dict[str, tuple[np.ndarray, int]]
) -> None:
    pcm, rate = audio["noise_only.wav"]
    assert rate == SAMPLE_RATE
    assert len(pcm) == 3 * SAMPLE_RATE
    assert labels["files"]["noise_only.wav"]["voice"] is None
    assert labels["files"]["noise_only.wav"]["speech_start_ms"] is None
    assert labels["files"]["noise_only.wav"]["speech_end_ms"] is None
    assert pcm.any(), "the noise clip must not be digital silence"
    assert float(window_levels_dbfs(pcm).max()) < NOISE_CEILING_DBFS


def test_fixture_set_stays_small(audio: dict[str, Any]) -> None:
    total = sum((FIXTURES_DIR / name).stat().st_size for name in audio)
    total += LABELS_PATH.stat().st_size
    assert total <= 1_500_000


def test_book_tuesday_reference_file_matches(labels: dict[str, Any]) -> None:
    reference = (FIXTURES_DIR / "book_tuesday.txt").read_text(encoding="utf-8").strip()
    assert reference == labels["files"]["book_tuesday.wav"]["text"]
    assert reference == "Hi, I'd like to book an initial assessment next Tuesday afternoon."


def test_the_agent_voice_is_never_used_in_fixtures(labels: dict[str, Any]) -> None:
    assert "af_heart" not in {entry["voice"] for entry in labels["files"].values()}
