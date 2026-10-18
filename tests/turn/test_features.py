"""Whisper log-mel feature parity and behaviour.

The parity test compares against the installed ``transformers`` extractor on
darwin; a subprocess test proves the module itself imports neither
``transformers`` nor ``torch``.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from duplex.turn.features import MAX_SAMPLES, N_MEL_BINS, whisper_log_mel


def _tone(seconds: float) -> np.ndarray:
    n = round(seconds * 16000)
    t = np.arange(n, dtype=np.float64) / 16000.0
    return (0.3 * np.sin(2.0 * np.pi * 220.0 * t) + 0.1 * np.sin(2.0 * np.pi * 440.0 * t)).astype(
        np.float32
    )


def _noise(seconds: float) -> np.ndarray:
    rng = np.random.default_rng(1234)
    return rng.uniform(-1.0, 1.0, round(seconds * 16000)).astype(np.float32)


@pytest.mark.parametrize("seconds", [0.5, 3.0, 8.0, 12.0])
def test_parity_with_the_reference_extractor(seconds: float) -> None:
    transformers = pytest.importorskip("transformers")
    extractor = transformers.WhisperFeatureExtractor(chunk_length=8)
    for signal in (_tone(seconds), _noise(seconds)):
        padded = signal
        if padded.size > MAX_SAMPLES:
            padded = padded[-MAX_SAMPLES:]
        elif padded.size < MAX_SAMPLES:
            padded = np.pad(padded, (MAX_SAMPLES - padded.size, 0))
        inputs = extractor(
            padded,
            sampling_rate=16000,
            return_tensors="np",
            padding="max_length",
            max_length=MAX_SAMPLES,
            truncation=True,
            do_normalize=True,
        )
        reference = inputs.input_features[0]
        mine = whisper_log_mel(signal)
        assert mine.shape == reference.shape == (N_MEL_BINS, 800)
        assert np.abs(reference - mine).max() <= 1e-4


def test_output_shape_dtype_and_determinism() -> None:
    audio = _tone(1.0)
    first = whisper_log_mel(audio)
    second = whisper_log_mel(audio)
    assert first.shape == (80, 800)
    assert first.dtype == np.float32
    assert np.array_equal(first, second)
    assert np.isfinite(first).all()


def test_truncation_keeps_the_last_eight_seconds() -> None:
    audio = _noise(12.0)
    assert np.array_equal(whisper_log_mel(audio), whisper_log_mel(audio[-MAX_SAMPLES:]))


def test_short_audio_is_padded_at_the_beginning() -> None:
    short = _tone(0.5)
    zeros = np.zeros(MAX_SAMPLES - short.size, dtype=np.float32)
    assert np.array_equal(whisper_log_mel(short), whisper_log_mel(np.concatenate([zeros, short])))


def test_int16_and_float32_paths_agree() -> None:
    audio = _tone(1.0)
    as_int16 = np.clip(np.rint(audio * 32768.0), -32768, 32767).astype(np.int16)
    assert np.allclose(whisper_log_mel(as_int16), whisper_log_mel(audio), atol=0.02)


def test_rejects_bad_shapes_and_dtypes() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        whisper_log_mel(np.zeros((2, 1600), dtype=np.float32))
    with pytest.raises(TypeError, match="int16 or float32"):
        whisper_log_mel(np.zeros(1600, dtype=np.int32))  # type: ignore[arg-type]


def test_module_imports_neither_transformers_nor_torch() -> None:
    code = (
        "import sys; import duplex.turn.features; "
        "bad = [name for name in ('transformers', 'torch') if name in sys.modules]; "
        "assert not bad, bad"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
