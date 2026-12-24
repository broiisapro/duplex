"""Text-to-speech utilities.

This exports the clause-first chunker and the choice of voice, which need no model. Import the Kokoro
engine from ``duplex.tts.kokoro_mlx``.
"""

from duplex.tts.chunker import SentenceChunker
from duplex.tts.voices import voice_for

__all__ = ["SentenceChunker", "voice_for"]
