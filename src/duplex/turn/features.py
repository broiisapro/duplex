"""Whisper-style log-mel features in numpy, without torch or transformers.

Ported exactly from the two reference implementations the Smart Turn model was
trained and evaluated with:

* ``transformers`` 5.20.1 (installed wheel):
  ``transformers/models/whisper/feature_extraction_whisper.py`` —
  ``WhisperFeatureExtractor.__init__`` (n_fft 400, hop 160, 80 mel bins,
  ``padding="max_length"``, ``max_length=8*16000``) and
  ``_np_extract_fbank_features`` — plus the primitives it calls in
  ``transformers/audio_utils.py``: ``spectrogram`` (reflect padding by
  ``n_fft // 2``, periodic Hann window ``np.hanning(n_fft + 1)[:-1]``, power
  2.0, mel projection, ``log10`` clamp at 1e-10, ``max - 8`` floor,
  ``(x + 4) / 4``), ``window_function``, ``mel_filter_bank`` with
  ``norm="slaney"``/``mel_scale="slaney"`` (80 filters, 0-8000 Hz), and the
  Slaney mel conversions.
* ``pipecat-ai/smart-turn`` commit
  ``6724325ef6edf07056c00da4f603c85e2eae6828`` (``inference.py``,
  ``audio_utils.py``): truncate to the last 8 s, or zero-pad at the
  beginning to 8 s; ``WhisperFeatureExtractor(chunk_length=8, ...,
  do_normalize=True)`` output ``input_features`` of shape ``(80, 800)``,
  float32. ``do_normalize=True`` adds zero-mean/unit-variance normalization
  of the (padded) waveform before the STFT, which
  ``_zero_mean_unit_var`` reproduces.

The parity test in ``tests/turn/test_features.py`` compares this module
against the installed transformer extractor on darwin.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["MAX_SAMPLES", "N_MEL_BINS", "whisper_log_mel"]

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
N_MEL_BINS = 80
FREQ_BINS = N_FFT // 2 + 1
CHUNK_SECONDS = 8.0
MAX_SAMPLES = int(CHUNK_SECONDS * SAMPLE_RATE)
MEL_FLOOR = 1e-10
LOG_MEL_FLOOR = 8.0
LOG_MEL_OFFSET = 4.0
_LOG_MEL_SCALE = 4.0

_SLANEY_MIN_LOG_HERTZ = 1000.0
_SLANEY_MIN_LOG_MEL = 15.0
_SLANEY_LOGSTEP_HZ = np.log(6.4) / 27.0


def _hertz_to_mel_slaney(freq: NDArray[np.float64]) -> NDArray[np.float64]:
    mels = 3.0 * freq / 200.0
    log_region = freq >= _SLANEY_MIN_LOG_HERTZ
    mels[log_region] = (
        _SLANEY_MIN_LOG_MEL + np.log(freq[log_region] / _SLANEY_MIN_LOG_HERTZ) / _SLANEY_LOGSTEP_HZ
    )
    return mels


def _mel_to_hertz_slaney(mels: NDArray[np.float64]) -> NDArray[np.float64]:
    freq = 200.0 * mels / 3.0
    log_region = mels >= _SLANEY_MIN_LOG_MEL
    freq[log_region] = _SLANEY_MIN_LOG_HERTZ * np.exp(
        (mels[log_region] - _SLANEY_MIN_LOG_MEL) * _SLANEY_LOGSTEP_HZ
    )
    return freq


def _mel_filter_bank() -> NDArray[np.float64]:
    """``mel_filter_bank(201, 80, 0, 8000, 16000, norm="slaney", mel_scale="slaney")``."""
    fft_freqs = np.linspace(0.0, SAMPLE_RATE // 2, FREQ_BINS, dtype=np.float64)
    mel_min = _hertz_to_mel_slaney(np.array([0.0]))
    mel_max = _hertz_to_mel_slaney(np.array([8000.0]))
    mel_freqs = np.linspace(mel_min[0], mel_max[0], N_MEL_BINS + 2)
    filter_freqs = _mel_to_hertz_slaney(mel_freqs)
    filter_diff = np.diff(filter_freqs)
    slopes = filter_freqs[np.newaxis, :] - fft_freqs[:, np.newaxis]
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    mel_filters = np.maximum(0.0, np.minimum(down_slopes, up_slopes))
    enorm = 2.0 / (filter_freqs[2 : N_MEL_BINS + 2] - filter_freqs[:N_MEL_BINS])
    return mel_filters * enorm[np.newaxis, :]


_MEL_FILTERS: NDArray[np.float64] | None = None
_WINDOW: NDArray[np.float64] | None = None


def _mel_filters() -> NDArray[np.float64]:
    global _MEL_FILTERS
    if _MEL_FILTERS is None:
        _MEL_FILTERS = _mel_filter_bank()
    return _MEL_FILTERS


def _window() -> NDArray[np.float64]:
    global _WINDOW
    if _WINDOW is None:
        _WINDOW = np.hanning(N_FFT + 1)[:N_FFT]
    return _WINDOW


def _as_waveform(audio_16k: NDArray[np.int16] | NDArray[np.float32]) -> NDArray[np.float64]:
    samples = np.asarray(audio_16k)
    if samples.ndim != 1:
        msg = f"audio must be one-dimensional mono (got shape {samples.shape})"
        raise ValueError(msg)
    if samples.dtype == np.int16:
        return samples.astype(np.float64) / 32768.0
    if samples.dtype in (np.float32, np.float64):
        return samples.astype(np.float64)
    msg = f"audio must be int16 or float32 (got {samples.dtype})"
    raise TypeError(msg)


def _truncate_or_pad(waveform: NDArray[np.float64]) -> NDArray[np.float64]:
    """Keep the last 8 s; zero-pad at the beginning when shorter (reference)."""
    if waveform.size > MAX_SAMPLES:
        return waveform[-MAX_SAMPLES:]
    if waveform.size < MAX_SAMPLES:
        return np.pad(waveform, (MAX_SAMPLES - waveform.size, 0), mode="constant")
    return waveform


def _zero_mean_unit_var(
    waveform: NDArray[np.float64], length: int | None = None
) -> NDArray[np.float64]:
    """``zero_mean_unit_var_norm`` from the extractor (``do_normalize=True``).

    ``length`` is the attention-mask sum: the first ``length`` samples are
    normalized and any trailing padding is set back to zero. The Smart Turn
    reference passes audio already padded to exactly 8 s, so ``length`` is the
    full window in the normal path.
    """
    if length is None:
        length = waveform.size
    head = waveform[:length]
    scale = float(np.sqrt(float(head.var()) + 1e-7))
    normalized: NDArray[np.float64] = (waveform - float(head.mean())) / scale
    if length < normalized.size:
        normalized[length:] = 0.0
    return normalized


def whisper_log_mel(
    audio_16k: NDArray[np.int16] | NDArray[np.float32],
) -> NDArray[np.float32]:
    """Whisper log-mel features of up to 8 s of 16 kHz audio.

    Input is mono ``int16`` (normalized here) or ``float32`` in ``[-1, 1]``.
    Output is ``float32`` of shape ``(80, 800)`` for the Smart Turn ONNX
    session's ``input_features``. Audio longer than 8 s keeps its end; shorter
    audio is zero-padded at the beginning, exactly as the reference does.
    """
    waveform = _truncate_or_pad(_as_waveform(audio_16k))
    waveform = _zero_mean_unit_var(waveform)

    padded = np.pad(waveform, (N_FFT // 2, N_FFT // 2), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP_LENGTH]
    windowed = frames * _window()[np.newaxis, :]
    spectrum = np.fft.rfft(windowed, axis=1)
    power = np.abs(spectrum, dtype=np.float64) ** 2.0

    mel_spec = np.maximum(MEL_FLOOR, _mel_filters().T @ power.T)
    log_spec = np.log10(mel_spec)[:, :-1]
    log_spec = np.maximum(log_spec, log_spec.max() - LOG_MEL_FLOOR)
    scaled = (log_spec + LOG_MEL_OFFSET) / _LOG_MEL_SCALE
    result: NDArray[np.float32] = np.asarray(scaled, dtype=np.float32)
    return result
