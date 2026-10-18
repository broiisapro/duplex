"""Automatic speech recognition utilities.

Wave 02 ships the English text normalizer used by the ASR contract test and the
evaluation harness' word-error-rate metric.  The streaming engines arrive with
the MLX work in a later wave.
"""

from duplex.asr.normalize import normalize_en

__all__ = ["normalize_en"]
