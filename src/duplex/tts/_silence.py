"""Cut the silence a synthetic voice puts around its words.

Kokoro adds about 0.3 s before and 0.5 s after every text it speaks. Each chunk
of an answer is its own text, so the caller waits longer for the first word and
hears long gaps between chunks. Only whole 20 ms frames are cut, so the frames
that stay are exactly the ones the voice made.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from duplex.audio.levels import windowed_dbfs

__all__ = ["FRAME_SAMPLES", "trim_silence"]

#: One 20 ms frame at 24 kHz (frozen outbound frame size).
FRAME_SAMPLES: Final = 480
_FRAME_MS: Final = 20
#: Well below speech (-45 dBFS counts as audible), so soft first sounds stay.
_SILENCE_DBFS: Final = -60.0
#: Kept before the first sound, for a word that fades in from below that level.
_BEFORE_MS: Final = 40
#: Kept after the last sound. With the 40 ms before the next chunk that makes a
#: pause of 400 ms after a sentence, 200 ms after a comma, and 100 ms where a
#: long sentence was split between two words.
_AFTER_SENTENCE_MS: Final = 360
_AFTER_CLAUSE_MS: Final = 160
_AFTER_WORD_MS: Final = 60


def _pause_after_ms(text: str) -> int:
    end = text.rstrip().rstrip("\"'\u201d\u2019)]")[-1:]
    if end in {".", "!", "?", "\u2026"}:
        return _AFTER_SENTENCE_MS
    if end in {",", ";", ":", "\u2014"}:
        return _AFTER_CLAUSE_MS
    return _AFTER_WORD_MS


def trim_silence(pcm: np.ndarray, text: str) -> np.ndarray:
    """Trim 24 kHz int16 audio of ``text``; the result is whole frames, zero-padded.

    Silence is never added, and audio without any sound is left alone.
    """
    padded = np.pad(pcm, (0, -len(pcm) % FRAME_SAMPLES))
    sounds = np.flatnonzero(windowed_dbfs(padded, 24000, _FRAME_MS) >= _SILENCE_DBFS)
    if sounds.size == 0:
        return padded
    first = max(0, int(sounds[0]) - _BEFORE_MS // _FRAME_MS)
    last = int(sounds[-1]) + 1 + _pause_after_ms(text) // _FRAME_MS
    return padded[first * FRAME_SAMPLES : last * FRAME_SAMPLES]
