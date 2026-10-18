"""Text-to-speech utilities.

Wave 02 ships the pure-Python parts: clause-first chunking and text
normalization.  The Kokoro engine and the audio frame adapters arrive with the
MLX work in a later wave.
"""

from duplex.tts.chunker import SentenceChunker

__all__ = ["SentenceChunker"]
