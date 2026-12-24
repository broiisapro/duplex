"""Normalize LLM text into speakable text for speech synthesis.

``normalize_for_tts`` rewrites the pieces a speech synthesizer would read
wrongly: prices, times, dates, ordinals, phone numbers, percentages and common
abbreviations, strips markdown and emoji, and collapses whitespace.  It is
deterministic and does not touch anything it does not recognize.

Order matters: money, phone numbers, times, percentages, dates and ordinals are
consumed before plain numbers so that "$1,200", "613-555-0142", "3:30 pm" and
"Oct. 21" are read the way a person says them.
"""

from __future__ import annotations

import re
from typing import Final

from duplex.tts._french import french_words
from duplex.tts._numwords import digits_to_words, int_to_words, ordinal_to_words

__all__ = ["normalize_for_tts"]

_MONTH_NAMES: Final = {
    "jan": "January",
    "feb": "February",
    "mar": "March",
    "apr": "April",
    "may": "May",
    "jun": "June",
    "jul": "July",
    "aug": "August",
    "sep": "September",
    "oct": "October",
    "nov": "November",
    "dec": "December",
}
#: "may" and "march" are also verbs, so these two need their capital letter.
_MONTH_PATTERN: Final = (
    r"Jan(?:uary)?|Feb(?:ruary)?|(?-i:Mar(?:ch)?|MAR(?:CH)?|May|MAY)|Apr(?:il)?|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
_SUFFIX_PATTERN: Final = r"(a\.m\.|p\.m\.|am|pm)"

_MONEY_RE: Final = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?(?!\d)")
_PHONE_RE: Final = re.compile(
    r"(?<![\d-])(\+?1[\s.-]?)?\(?(\d{3})\)?[\s.-]?(\d{3})[\s.-]?(\d{4})(?![\d-])"
)
_TIME_RE: Final = re.compile(
    r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])(?:\s*" + _SUFFIX_PATTERN + r"(?!\w))?"
)
_HOUR_SUFFIX_RE: Final = re.compile(r"(?<![\d:])(\d{1,2})\s*" + _SUFFIX_PATTERN + r"(?!\w)")
_PERCENT_RE: Final = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%")
_DATE_RE: Final = re.compile(
    rf"\b({_MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?!\d|\.\d)", re.IGNORECASE
)
_ORDINAL_RE: Final = re.compile(r"(?<![\w.])(\d+)(st|nd|rd|th)\b", re.IGNORECASE)
_GROUPED_NUMBER_RE: Final = re.compile(r"(?<![\d,.])(\d{1,3}(?:,\d{3})+)(?!\d|\.\d)")
_DECIMAL_RE: Final = re.compile(r"(?<![\d.])(\d+)\.(\d+)(?!\.\d)")
#: Emergency, health and crisis lines, which people say digit by digit.
_HELPLINE_RE: Final = re.compile(r"(?<![\d,.])(911|811|988)(?!\d|,\d|\.\d)")
_PLAIN_NUMBER_RE: Final = re.compile(r"(?<![\d,.])(\d+)(?!\d|,\d|\.\d)")

_STREET_AFTER_WORD_RE: Final = re.compile(r"(?<=[A-Za-z0-9])\s+St\.")
_SAINT_BEFORE_NAME_RE: Final = re.compile(r"\bSt\.(?=\s+[A-Z])")
_STREET_FALLBACK_RE: Final = re.compile(r"\bSt\.")

# "No." as in number ("No. 5" -> "Number five"); capital N only, so a sentence
# ending in "no." is left alone.
_NUMBER_ABBREV_RE: Final = re.compile(r"\bNo\.(?=\s*\d)")

_ABBREVIATIONS: Final = (
    (re.compile(r"\bDr\.", re.IGNORECASE), "Doctor"),
    (re.compile(r"\bProf\.", re.IGNORECASE), "Professor"),
    (re.compile(r"\bRev\.", re.IGNORECASE), "Reverend"),
    (re.compile(r"\bHon\.", re.IGNORECASE), "Honorable"),
    (re.compile(r"\bGen\.", re.IGNORECASE), "General"),
    (re.compile(r"\bCapt\.", re.IGNORECASE), "Captain"),
    (re.compile(r"\bLt\.", re.IGNORECASE), "Lieutenant"),
    (re.compile(r"\bSgt\.", re.IGNORECASE), "Sergeant"),
    (re.compile(r"\bMrs\.", re.IGNORECASE), "Missus"),
    (re.compile(r"\bMs\.", re.IGNORECASE), "Miss"),
    (re.compile(r"\bMr\.", re.IGNORECASE), "Mister"),
    (re.compile(r"\bJr\.", re.IGNORECASE), "Junior"),
    (re.compile(r"\bSr\.", re.IGNORECASE), "Senior"),
    (re.compile(r"\bAve\.", re.IGNORECASE), "Avenue"),
    (re.compile(r"\bRd\.", re.IGNORECASE), "Road"),
    (re.compile(r"\bBlvd\.", re.IGNORECASE), "Boulevard"),
    (re.compile(r"\bDept\.", re.IGNORECASE), "Department"),
    (re.compile(r"\bapprox\.", re.IGNORECASE), "approximately"),
    (re.compile(r"\bFigs\.", re.IGNORECASE), "Figures"),
    (re.compile(r"\bFig\.", re.IGNORECASE), "Figure"),
    (re.compile(r"\bVol\.", re.IGNORECASE), "Volume"),
    (re.compile(r"\bCh\.", re.IGNORECASE), "Chapter"),
    (re.compile(r"\bpp\.", re.IGNORECASE), "pages"),
    (re.compile(r"\betc\.", re.IGNORECASE), "et cetera"),
    (re.compile(r"\be\.g\.", re.IGNORECASE), "for example"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "that is"),
    (re.compile(r"\bvs\.", re.IGNORECASE), "versus"),
    (re.compile(r"\ba\.m\.", re.IGNORECASE), "A M"),
    (re.compile(r"\bp\.m\.", re.IGNORECASE), "P M"),
)

_EMOJI_RANGES: Final = (
    (0x1F000, 0x1FAFF),
    (0x1F1E6, 0x1F1FF),
    (0x2600, 0x27BF),
    (0x2B00, 0x2BFF),
    (0xFE00, 0xFE0F),
    (0x200D, 0x200D),
    (0x20E3, 0x20E3),
)

_HTML_RE: Final = re.compile(r"<[^>]+>")
_IMAGE_RE: Final = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK_RE: Final = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HEADING_RE: Final = re.compile(r"(?m)^\s{0,3}#{1,6}\s*")
_QUOTE_RE: Final = re.compile(r"(?m)^\s{0,3}>\s?")
_BULLET_RE: Final = re.compile(r"(?m)^\s{0,3}[-*+]\s+")
_ORDERED_RE: Final = re.compile(r"(?m)^\s{0,3}\d+[.)]\s+")


def _strip_markdown(text: str) -> str:
    text = text.replace("```", " ")
    text = _IMAGE_RE.sub(r"\1", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _HTML_RE.sub(" ", text)
    text = _HEADING_RE.sub("", text)
    text = _QUOTE_RE.sub("", text)
    text = _BULLET_RE.sub("", text)
    text = _ORDERED_RE.sub("", text)
    text = text.replace("**", "").replace("__", "").replace("~~", "")
    text = text.replace("*", "").replace("_", " ")
    text = text.replace("`", "").replace("#", "")
    return text


def _strip_emoji(text: str) -> str:
    return "".join(
        char for char in text if not any(low <= ord(char) <= high for low, high in _EMOJI_RANGES)
    )


def _dollars_words(amount: int, *, hyphen: bool = True) -> str:
    if 1100 <= amount <= 1900 and amount % 100 == 0:
        return f"{int_to_words(amount // 100, hyphen=hyphen)} hundred"
    return int_to_words(amount, hyphen=hyphen)


def _money_words(whole: int, cents: int, *, hyphen: bool = True) -> str:
    parts: list[str] = []
    if whole or not cents:
        parts.append(
            f"{_dollars_words(whole, hyphen=hyphen)} {'dollar' if whole == 1 else 'dollars'}"
        )
    if cents:
        parts.append(f"{int_to_words(cents, hyphen=hyphen)} {'cent' if cents == 1 else 'cents'}")
    return " and ".join(parts)


def _clock_words(
    hour: int, minute: int, suffix: str | None, *, hyphen: bool = True, uppercase: bool = True
) -> str:
    marker = ""
    if suffix:
        marker = "AM" if suffix[:1].lower() == "a" else "PM"
    if hour == 0:
        hour, marker = 12, marker or "AM"
    elif hour > 12:
        hour, marker = hour - 12, "PM"
    hour_words = int_to_words(hour, hyphen=hyphen)
    if minute == 0:
        body = f"{hour_words} o'clock" if not marker else f"{hour_words} {marker}"
    else:
        minute_words = (
            f"oh {int_to_words(minute, hyphen=hyphen)}"
            if minute < 10
            else int_to_words(minute, hyphen=hyphen)
        )
        body = f"{hour_words} {minute_words}" + (f" {marker}" if marker else "")
    return body if uppercase else body.lower()


def _money_repl(match: re.Match[str]) -> str:
    whole = int(match.group(1).replace(",", ""))
    cents_text = match.group(2)
    cents = int(cents_text.ljust(2, "0")) if cents_text else 0
    return _money_words(whole, cents)


def _phone_repl(match: re.Match[str]) -> str:
    groups = [digits_to_words(match.group(index)) for index in (2, 3, 4)]
    prefix = "one, " if match.group(1) else ""
    return prefix + ", ".join(groups)


def _time_repl(match: re.Match[str]) -> str:
    hour, minute = int(match.group(1)), int(match.group(2))
    if hour > 23:
        return match.group(0)
    return _clock_words(hour, minute, match.group(3))


def _hour_suffix_repl(match: re.Match[str]) -> str:
    hour = int(match.group(1))
    if hour > 23:
        return match.group(0)
    marker = "AM" if match.group(2)[:1].lower() == "a" else "PM"
    if hour == 0:
        hour, marker = 12, "AM"
    elif hour > 12:
        hour, marker = hour - 12, "PM"
    return f"{int_to_words(hour)} {marker}"


def _number_words(value: str, *, hyphen: bool = True) -> str:
    if "." in value:
        whole, fraction = value.split(".", 1)
        return f"{int_to_words(int(whole), hyphen=hyphen)} point {digits_to_words(fraction)}"
    return int_to_words(int(value.replace(",", "")), hyphen=hyphen)


def _percent_repl(match: re.Match[str]) -> str:
    return f"{_number_words(match.group(1))} percent"


def _date_repl(match: re.Match[str]) -> str:
    day = int(match.group(2))
    if not 1 <= day <= 31:
        return match.group(0)
    month = _MONTH_NAMES[match.group(1)[:3].lower()]
    return f"{month} {ordinal_to_words(day)}"


def _ordinal_repl(match: re.Match[str]) -> str:
    return ordinal_to_words(int(match.group(1)))


def _helpline_repl(match: re.Match[str]) -> str:
    return digits_to_words(match.group(1))


def _plain_number_repl(match: re.Match[str]) -> str:
    return int_to_words(int(match.group(1)))


def _grouped_number_repl(match: re.Match[str]) -> str:
    return int_to_words(int(match.group(1).replace(",", "")))


def _decimal_repl(match: re.Match[str]) -> str:
    return f"{int_to_words(int(match.group(1)))} point {digits_to_words(match.group(2))}"


def _expand_abbreviations(text: str) -> str:
    text = _STREET_AFTER_WORD_RE.sub(" Street", text)
    text = _SAINT_BEFORE_NAME_RE.sub("Saint", text)
    text = _STREET_FALLBACK_RE.sub("Street", text)
    for pattern, replacement in _ABBREVIATIONS:
        text = pattern.sub(replacement, text)
    return text


def normalize_for_tts(text: str, *, language: str = "en") -> str:
    """Rewrite text so a speech synthesizer reads it the way a person would.

    ``language`` is ``"en"`` or ``"fr"``, the language the voice speaks.
    """
    text = _strip_emoji(_strip_markdown(text))
    text = french_words(text) if language == "fr" else _english_words(text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([,.!?;:])", r"\1", text)


def _english_words(text: str) -> str:
    text = _NUMBER_ABBREV_RE.sub("Number ", text)
    text = _MONEY_RE.sub(_money_repl, text)
    text = _PHONE_RE.sub(_phone_repl, text)
    text = _TIME_RE.sub(_time_repl, text)
    text = _HOUR_SUFFIX_RE.sub(_hour_suffix_repl, text)
    text = _PERCENT_RE.sub(_percent_repl, text)
    text = _DATE_RE.sub(_date_repl, text)
    text = _ORDINAL_RE.sub(_ordinal_repl, text)
    text = _GROUPED_NUMBER_RE.sub(_grouped_number_repl, text)
    text = _DECIMAL_RE.sub(_decimal_repl, text)
    text = _HELPLINE_RE.sub(_helpline_repl, text)
    text = _PLAIN_NUMBER_RE.sub(_plain_number_repl, text)
    text = _expand_abbreviations(text)
    return re.sub(r"\s*&\s*", " and ", text)
