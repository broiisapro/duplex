"""Which preset voice speaks which language."""

from __future__ import annotations

from typing import Final

__all__ = ["voice_for", "voice_language"]

_VOICES: Final = {"en": "af_heart", "fr": "ff_siwis"}


def voice_for(language: str) -> str:
    """The agent's voice for ``language``; unknown languages get the English one."""
    return _VOICES.get(language, _VOICES["en"])


def voice_language(voice: str) -> str:
    """``"fr"`` for a French voice, else ``"en"``.

    A Kokoro voice id starts with a letter for its language, "f" for French.
    """
    return "fr" if voice.startswith("f") else "en"
