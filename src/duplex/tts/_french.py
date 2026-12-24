"""Write numbers, times, prices, dates and short forms out in French words.

The French voice reads "14 h 30" as "quatorze ache trente" and a phone number as
one huge number. Times keep the 24-hour clock, as the clinic writes them.
"""

from __future__ import annotations

import re
from typing import Final

__all__ = ["french_words", "number_words", "ordinal_words"]

_UNITS: Final = [
    "zéro",
    "un",
    "deux",
    "trois",
    "quatre",
    "cinq",
    "six",
    "sept",
    "huit",
    "neuf",
    "dix",
    "onze",
    "douze",
    "treize",
    "quatorze",
    "quinze",
    "seize",
    "dix-sept",
    "dix-huit",
    "dix-neuf",
]
_TENS: Final = ("", "", "vingt", "trente", "quarante", "cinquante", "soixante")
_MONTHS: Final = (
    "janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre"
)
#: Words after which "1" and "21" end in "une".
_FEMININE: Final = r"heures?|minutes?|secondes?|séances?|semaines?|années?|fois|personnes?|visites?"

# Thousands are split by a space, which may be a no-break one: "1 200".
_NUMBER: Final = r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+"
_ENGLISH_NUMBER: Final = r"\d{1,3}(?:,\d{3})+|\d+"
_START: Final = r"(?<![\d.,:])"

_PHONE_RE: Final = re.compile(
    r"(?<![\d-])(\+?1[\s.-]?)?\(?(\d{3})\)?[\s.-]?(\d{3})[\s.-]?(\d{4})(?![\d-])"
)
_HELPLINE_RE: Final = re.compile(
    _START + r"(?:9-1-1|8-1-1|911|811|988)(?![\d$]|[ \u00a0]\$|[.,]\d)"
)
_DOLLARS_AFTER_RE: Final = re.compile(rf"{_START}({_NUMBER})(?:[.,](\d{{2}}))?\s?\$")
_DOLLARS_BEFORE_RE: Final = re.compile(rf"\$\s?({_ENGLISH_NUMBER})(?:[.,](\d{{2}}))?(?!\d)")
_CLOCK: Final = r"([01]?\d|2[0-4])(?:\s?h(?:\s?([0-5]\d))?|:([0-5]\d))(?![\w:])"
_TIME_RE: Final = re.compile(_START + _CLOCK + r"(?:\s?([ap])\.?m\b\.?)?", re.IGNORECASE)
_TIME_RANGE_RE: Final = re.compile(rf"({_START}{_CLOCK})\s*[-\u2013]\s*(?={_CLOCK})", re.IGNORECASE)
_DATE_RE: Final = re.compile(rf"{_START}(\d{{1,2}})(er)?\s+(?=(?:{_MONTHS})\b)", re.IGNORECASE)
_ORDINAL_RE: Final = re.compile(_START + r"(\d+)\s?(er|re|ère|e|ème|eme)\b")
_PERCENT_RE: Final = re.compile(r"\s?%")
_DECIMAL_RE: Final = re.compile(rf"{_START}({_NUMBER})[.,](\d+)(?![.,]?\d)")
_FEMININE_RE: Final = re.compile(rf"{_START}({_NUMBER})(?=\s+(?:{_FEMININE})\b)")
_NUMBER_RE: Final = re.compile(rf"({_NUMBER})")

_SHORT_FORMS: Final = tuple(
    (re.compile(pattern), words)
    for pattern, words in (
        (r"(?<=\d)\s?min\b\.?", " minutes"),
        (r"\bM\.(?=\s+[A-ZÉÈ])", "Monsieur"),
        (r"\bMM\.(?=\s+[A-ZÉÈ])", "Messieurs"),
        (r"\bMme\b\.?", "Madame"),
        (r"\bMmes\b\.?", "Mesdames"),
        (r"\bMlle\b\.?", "Mademoiselle"),
        (r"\bDre\b\.?", "Docteure"),
        (r"\bDr\b\.?", "Docteur"),
        (r"\bSte[-.]\s?(?=[A-ZÉÈ])", "Sainte-"),
        (r"\bSt[-.]\s?(?=[A-ZÉÈ])", "Saint-"),
        (r"\bboul\.", "boulevard"),
        (r"\bav\.", "avenue"),
        (r"\bbur\.", "bureau"),
        (r"\btél\.", "téléphone"),
        (r"\bp\.\s?ex\.", "par exemple"),
        (r"\bc\.-à-d\.", "c'est-à-dire"),
        (r"\betc\b\.?", "et cétéra"),
        (r"\b[nN](?:°|º|o)\s?(?=\d)", "numéro "),
        (r"\s*&\s*", " et "),
    )
)


def _below_hundred(number: int) -> str:
    if number < 20:
        return _UNITS[number]
    if number < 70:
        ten, unit = divmod(number, 10)
        joint = " et " if unit == 1 else "-"
        return _TENS[ten] + (joint + _UNITS[unit] if unit else "")
    if number < 80:
        return "soixante" + (" et " if number == 71 else "-") + _UNITS[number - 60]
    return "quatre-vingts" if number == 80 else "quatre-vingt-" + _UNITS[number - 80]


def number_words(number: int) -> str:
    """``number`` in words, below a billion; larger ones digit by digit."""
    if number < 100:
        return _below_hundred(number)
    if number < 1000:
        hundreds, rest = divmod(number, 100)
        words = "cent" if hundreds == 1 else f"{_UNITS[hundreds]} cent"
        if rest:
            return f"{words} {_below_hundred(rest)}"
        return words + ("s" if hundreds > 1 else "")
    if number < 1_000_000:
        thousands, rest = divmod(number, 1000)
        words = "mille"
        if thousands > 1:
            # "quatre-vingts" and "deux cents" lose their s before "mille".
            before = number_words(thousands)
            if thousands % 100 == 80 or (thousands % 100 == 0 and thousands > 100):
                before = before.removesuffix("s")
            words = f"{before} mille"
        return words + (f" {number_words(rest)}" if rest else "")
    if number < 1_000_000_000:
        millions, rest = divmod(number, 1_000_000)
        words = number_words(millions) + (" million" if millions == 1 else " millions")
        return words + (f" {number_words(rest)}" if rest else "")
    return _digits(str(number))


def ordinal_words(number: int) -> str:
    """ "deuxième", "vingt et unième"; the first is "premier"."""
    if number == 1:
        return "premier"
    words = number_words(number)
    if number % 100 == 80 or (number % 100 == 0 and number > 100 and number % 1000):
        words = words.removesuffix("s")
    if words.endswith("cinq"):
        words += "u"
    elif words.endswith("neuf"):
        words = words[:-1] + "v"
    return words.removesuffix("e") + "ième"


def _digits(text: str) -> str:
    return " ".join(_UNITS[int(char)] for char in text if char.isdigit())


def _value(text: str) -> int:
    return int(re.sub(r"\D", "", text))


def _feminine(number: int) -> str:
    words = number_words(number)
    return words + "e" if words == "un" or words.endswith(" un") else words


def _phone(match: re.Match[str]) -> str:
    groups = ", ".join(_digits(match.group(index)) for index in (2, 3, 4))
    return f"un, {groups}" if match.group(1) else groups


def _dollars(match: re.Match[str]) -> str:
    whole, cents = _value(match.group(1)), int(match.group(2) or 0)
    of = "de " if whole and whole % 1_000_000 == 0 else ""
    words = f"{number_words(whole)} {of}{'dollar' if whole < 2 else 'dollars'}"
    if cents:
        words += f" et {number_words(cents)} {'cent' if cents == 1 else 'cents'}"
    return words


def _time(match: re.Match[str]) -> str:
    hour, minute = int(match.group(1)), int(match.group(2) or match.group(3) or 0)
    if half := match.group(4):
        hour = hour % 12 + (12 if half.lower() == "p" else 0)
    words = f"{_feminine(hour)} {'heure' if hour < 2 else 'heures'}"
    return f"{words} {_feminine(minute)}" if minute else words


def _day(match: re.Match[str]) -> str:
    day = int(match.group(1))
    return f"{'premier' if day == 1 else number_words(day)} "


def _ordinal(match: re.Match[str]) -> str:
    number = int(match.group(1))
    if number == 1:
        return "premier" if match.group(2) == "er" else "première"
    return ordinal_words(number)


def _decimal(match: re.Match[str]) -> str:
    fraction = match.group(2)
    zeros = len(fraction) - len(fraction.lstrip("0"))
    rest = fraction[zeros:]
    after = ["zéro"] * zeros + ([number_words(int(rest))] if rest else [])
    return f"{number_words(_value(match.group(1)))} virgule {' '.join(after)}"


def french_words(text: str) -> str:
    """``text`` with everything written out that the voice would read wrongly.

    The order matters: a phone number, a price or a time is a plain number to
    the rules after it.
    """
    for pattern, words in _SHORT_FORMS:
        text = pattern.sub(words, text)
    text = _PHONE_RE.sub(_phone, text)
    text = _HELPLINE_RE.sub(lambda match: _digits(match.group(0)), text)
    text = _DOLLARS_AFTER_RE.sub(_dollars, text)
    text = _DOLLARS_BEFORE_RE.sub(_dollars, text)
    text = _TIME_RANGE_RE.sub(r"\1 à ", text)
    text = _TIME_RE.sub(_time, text)
    text = _DATE_RE.sub(_day, text)
    text = _ORDINAL_RE.sub(_ordinal, text)
    text = _PERCENT_RE.sub(" pour cent", text)
    text = _DECIMAL_RE.sub(_decimal, text)
    text = _FEMININE_RE.sub(lambda match: _feminine(_value(match.group(1))), text)
    return _NUMBER_RE.sub(lambda match: number_words(_value(match.group(1))), text)
