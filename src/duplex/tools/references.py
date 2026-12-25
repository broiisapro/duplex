"""Read a booking reference out of what a caller says, in English and French.

"B K underscore seed zero zero zero one" is ``bk_seed_0001``. Left to the local model,
a French reference became ``bk_12345``, a booking that doesn't exist.
"""

from __future__ import annotations

import re
from typing import Final

from duplex.tools.french import plain_words

__all__ = ["spoken_reference", "wants_to_cancel"]

_DIGIT_WORDS: Final = (
    "zero oh,one un,two deux,three trois,four quatre,five cinq,six,seven sept,eight huit,nine neuf"
)
_DIGITS: Final = {
    word: str(number)
    for number, words in enumerate(_DIGIT_WORDS.split(","))
    for word in words.split()
}
_SEPARATORS: Final = frozenset(["underscore", "dash", "hyphen", "tiret", "du", "bas"])
#: How the clinic writes its references, without the separators.
_BODY: Final = re.compile(r"(?P<seeded>seed)(?P<number>\d{4})|[0-9a-f]{12}")
_START: Final = re.compile(r"\b(?:bk|b k)\b")

_CANCEL: Final = re.compile(r"\b(?:cancel|annul(?:er|ez|e|ation))\b")
#: With one of these the caller may want something else, or only ask.
_OR_NOT: Final = re.compile(
    r"\b(?:don t|dont|do not|not|never|instead|rather|mov(?:e|ing)|chang(?:e|ing)|reschedul\w*|keep"
    r"|if|when|why|how|what|cost\w*|fees?|policy"
    r"|pas|plutot|deplac\w*|chang\w*|modifi\w*|report\w*|gard\w*|si|quand|pourquoi|combien|frais)\b"
)


def spoken_reference(text: str) -> str | None:
    """The one whole reference in ``text`` as the clinic writes it, or ``None``."""
    said = plain_words(text)
    found = {_read(said[start.end() :].split()) for start in _START.finditer(said)}
    return found.pop() if len(found) == 1 else None


def wants_to_cancel(text: str) -> bool:
    """Whether ``text`` plainly asks to cancel an appointment."""
    said = plain_words(text)
    return _CANCEL.search(said) is not None and _OR_NOT.search(said) is None


def _read(words: list[str]) -> str | None:
    body = ""
    for word in words:
        if word in _SEPARATORS:
            continue
        part = _DIGITS.get(word, word)
        if not (len(part) == 1 or part == "seed" or re.search(r"\d", part)):
            break
        body += part
    # "... zero zero one, a follow-up": that "a" isn't part of it.
    match = _BODY.fullmatch(body) or _BODY.fullmatch(body.removesuffix("a"))
    if match is None:
        return None
    return f"bk_seed_{match['number']}" if match["seeded"] else f"bk_{match[0]}"
