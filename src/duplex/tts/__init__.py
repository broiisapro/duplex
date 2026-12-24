"""Text-to-speech utilities.

This exports the clause-first chunker, which needs no model. Import the Kokoro
engine from ``duplex.tts.kokoro_mlx``.
"""

from duplex.tts.chunker import SentenceChunker

__all__ = ["SentenceChunker"]
