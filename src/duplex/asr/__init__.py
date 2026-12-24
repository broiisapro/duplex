"""Automatic speech recognition utilities.

This exports the English text normalizer used by the ASR contract test and the
word error rate. Import the engines from their own modules
(``duplex.asr.parakeet``, ``duplex.asr.whisper``).
"""

from duplex.asr.normalize import normalize_en

__all__ = ["normalize_en"]
