"""Number-to-words helpers shared by the TTS and WER normalizers.

American English, deterministic, no locale dependency.  ``hyphen=True`` joins
compound tens ("eighty-five", for speech synthesis); ``hyphen=False`` keeps
words separate ("eighty five", for word-error-rate comparison, where hyphens
would otherwise be stripped and merged anyway).
"""

from __future__ import annotations

import re
from typing import Final

__all__ = ["digits_to_words", "int_to_words", "ordinal_to_words"]

_UNITS: Final = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS: Final = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
_SCALES: Final = (
    (10**12, "trillion"),
    (10**9, "billion"),
    (10**6, "million"),
    (10**3, "thousand"),
)

_ORDINAL_WORDS: Final = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
    "twenty": "twentieth",
    "thirty": "thirtieth",
    "forty": "fortieth",
    "fifty": "fiftieth",
    "sixty": "sixtieth",
    "seventy": "seventieth",
    "eighty": "eightieth",
    "ninety": "ninetieth",
    "hundred": "hundredth",
    "thousand": "thousandth",
    "million": "millionth",
    "billion": "billionth",
    "trillion": "trillionth",
}

_LAST_WORD_RE: Final = re.compile(r"[A-Za-z]+$")


def _join_tens(tens_word: str, unit: str | None, hyphen: bool) -> str:
    if unit is None:
        return tens_word
    return f"{tens_word}-{unit}" if hyphen else f"{tens_word} {unit}"


def _under_1000(n: int, hyphen: bool) -> str:
    parts: list[str] = []
    if n >= 100:
        parts.append(f"{_UNITS[n // 100]} hundred")
        n %= 100
    if n >= 20:
        tens, unit = divmod(n, 10)
        parts.append(_join_tens(_TENS[tens], _UNITS[unit] if unit else None, hyphen))
    elif n:
        parts.append(_UNITS[n])
    return " ".join(parts)


def int_to_words(n: int, *, hyphen: bool = True) -> str:
    """Render a non-negative integer in words ("1200" -> "one thousand two hundred")."""
    if n < 0:
        raise ValueError("int_to_words expects a non-negative integer")
    if n == 0:
        return "zero"
    parts: list[str] = []
    for scale, name in _SCALES:
        if n >= scale:
            count, n = divmod(n, scale)
            parts.append(f"{_under_1000(count, hyphen)} {name}")
    if n:
        parts.append(_under_1000(n, hyphen))
    return " ".join(parts)


def ordinal_to_words(n: int, *, hyphen: bool = True) -> str:
    """Render a non-negative integer as an ordinal ("21" -> "twenty-first")."""
    words = int_to_words(n, hyphen=hyphen)
    match = _LAST_WORD_RE.search(words)
    if match is None:  # pragma: no cover - every rendered word ends with a letter
        return words
    last = match.group()
    if last in _ORDINAL_WORDS:
        ordinal = _ORDINAL_WORDS[last]
    elif last.endswith("y"):
        ordinal = last[:-1] + "ieth"
    else:
        ordinal = last + "th"
    return words[: match.start()] + ordinal


def digits_to_words(digits: str) -> str:
    """Read a digit string one digit at a time ("0142" -> "zero one four two")."""
    return " ".join(_UNITS[int(char)] for char in digits)
