"""Conservative English text normalizer for word-error-rate comparison.

``normalize_en`` maps a transcript and its reference into the same canonical
form so WER compares meaning rather than notation:

* lower-case, punctuation removed (apostrophes inside words kept);
* numbers, times, money, percentages, ordinals and dates spelled out the way a
  person says them ("3:30" -> "three thirty", "$85" -> "eighty five dollars");
* common spelling variants unified ("okay"/"ok" -> "okay", "mm-hm"/"mhm"/
  "mm hmm" -> "mm hm", "uh-huh" -> "uh huh");
* whitespace collapsed.

The function is idempotent: ``normalize_en(normalize_en(text)) ==
normalize_en(text)`` for any input.  It is deliberately conservative — it never
drops or reorders words — because it feeds the WER metric.
"""

from __future__ import annotations

import re
from typing import Final

from duplex.tts._numwords import digits_to_words, int_to_words, ordinal_to_words

__all__ = ["normalize_en"]

_MONTH_NUMBERS: Final = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_MONTH_NAMES: Final = (
    "",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
_MONTH_PATTERN: Final = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_SUFFIX_PATTERN: Final = r"(a\.m\.|p\.m\.|am|pm)"

_MONEY_RE: Final = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?(?!\d)")
_PHONE_RE: Final = re.compile(
    r"(?<![\d-])(\+?1[\s.-]?)?\(?(\d{3})\)?[\s.-]?(\d{3})[\s.-]?(\d{4})(?![\d-])"
)
_TIME_RE: Final = re.compile(
    r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])(?:\s*" + _SUFFIX_PATTERN + r"(?!\w))?", re.IGNORECASE
)
_HOUR_SUFFIX_RE: Final = re.compile(
    r"(?<![\d:])(\d{1,2})\s*" + _SUFFIX_PATTERN + r"(?!\w)", re.IGNORECASE
)
_PERCENT_RE: Final = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%")
_DATE_RE: Final = re.compile(
    rf"\b({_MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?!\d|\.\d)", re.IGNORECASE
)
_ORDINAL_RE: Final = re.compile(r"(?<![\w.])(\d+)(st|nd|rd|th)\b", re.IGNORECASE)
_GROUPED_NUMBER_RE: Final = re.compile(r"(?<![\d,.])(\d{1,3}(?:,\d{3})+)(?!\d|\.\d)")
_DECIMAL_RE: Final = re.compile(r"(?<![\d.])(\d+)\.(\d+)(?!\.\d)")
_PLAIN_NUMBER_RE: Final = re.compile(r"(?<![\d,.])(\d+)(?!\d|,\d|\.\d)")

_STREET_AFTER_WORD_RE: Final = re.compile(r"(?<=[A-Za-z0-9])\s+St\.", re.IGNORECASE)
_SAINT_BEFORE_NAME_RE: Final = re.compile(r"\bSt\.(?=\s+[A-Z])")
_STREET_FALLBACK_RE: Final = re.compile(r"\bSt\.", re.IGNORECASE)

# "No." as in number ("No. 5" -> "number five"); capital N only, so a sentence
# ending in "no." is left alone.
_NUMBER_ABBREV_RE: Final = re.compile(r"\bNo\.(?=\s*\d)")

_ABBREVIATIONS: Final = (
    (re.compile(r"\bDr\.", re.IGNORECASE), "doctor"),
    (re.compile(r"\bProf\.", re.IGNORECASE), "professor"),
    (re.compile(r"\bRev\.", re.IGNORECASE), "reverend"),
    (re.compile(r"\bMrs\.", re.IGNORECASE), "missus"),
    (re.compile(r"\bMs\.", re.IGNORECASE), "miss"),
    (re.compile(r"\bMr\.", re.IGNORECASE), "mister"),
    (re.compile(r"\bJr\.", re.IGNORECASE), "junior"),
    (re.compile(r"\bSr\.", re.IGNORECASE), "senior"),
    (re.compile(r"\bAve\.", re.IGNORECASE), "avenue"),
    (re.compile(r"\bRd\.", re.IGNORECASE), "road"),
    (re.compile(r"\bBlvd\.", re.IGNORECASE), "boulevard"),
    (re.compile(r"\betc\.", re.IGNORECASE), "et cetera"),
    (re.compile(r"\be\.g\.", re.IGNORECASE), "for example"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "that is"),
    (re.compile(r"\bvs\.", re.IGNORECASE), "versus"),
    (re.compile(r"\ba\.m\.", re.IGNORECASE), "am"),
    (re.compile(r"\bp\.m\.", re.IGNORECASE), "pm"),
)

_VARIANTS: Final = (
    (re.compile(r"\b(?:mm[\s-]?h+m+|m+h+m+)\b", re.IGNORECASE), "mm hm"),
    (re.compile(r"\buh[\s-]?huh\b", re.IGNORECASE), "uh huh"),
    (re.compile(r"\b(?:okay|ok)\b", re.IGNORECASE), "okay"),
    (re.compile(r"\b(?:yep|yup)\b", re.IGNORECASE), "yeah"),
)

_PUNCTUATION_RE: Final = re.compile(r"[^a-z0-9' ]+")
_LEFTOVER_DIGITS_RE: Final = re.compile(r"\d+")
_EDGE_APOSTROPHE_RE: Final = re.compile(r"(?<![a-z0-9])'|'(?![a-z0-9])")
_WHITESPACE_RE: Final = re.compile(r"\s+")


def _dollars_words(amount: int) -> str:
    if 1100 <= amount <= 1900 and amount % 100 == 0:
        return f"{int_to_words(amount // 100, hyphen=False)} hundred"
    return int_to_words(amount, hyphen=False)


def _money_repl(match: re.Match[str]) -> str:
    whole = int(match.group(1).replace(",", ""))
    cents_text = match.group(2)
    cents = int(cents_text.ljust(2, "0")) if cents_text else 0
    parts: list[str] = []
    if whole or not cents:
        parts.append(f"{_dollars_words(whole)} {'dollar' if whole == 1 else 'dollars'}")
    if cents:
        parts.append(f"{int_to_words(cents, hyphen=False)} {'cent' if cents == 1 else 'cents'}")
    return " and ".join(parts)


def _phone_repl(match: re.Match[str]) -> str:
    groups = [digits_to_words(match.group(index)) for index in (2, 3, 4)]
    if match.group(1):
        groups.insert(0, "one")
    return " ".join(groups)


def _clock_words(hour: int, minute: int, suffix: str | None) -> str:
    marker = ""
    if suffix:
        marker = "am" if suffix[:1].lower() == "a" else "pm"
    if hour == 0:
        hour, marker = 12, marker or "am"
    elif hour > 12:
        hour, marker = hour - 12, "pm"
    hour_words = int_to_words(hour, hyphen=False)
    if minute == 0:
        body = f"{hour_words} o'clock" if not marker else f"{hour_words} {marker}"
    else:
        minute_words = (
            f"oh {int_to_words(minute, hyphen=False)}"
            if minute < 10
            else int_to_words(minute, hyphen=False)
        )
        body = f"{hour_words} {minute_words}" + (f" {marker}" if marker else "")
    return body


def _time_repl(match: re.Match[str]) -> str:
    hour, minute = int(match.group(1)), int(match.group(2))
    if hour > 23:
        return match.group(0)
    return _clock_words(hour, minute, match.group(3))


def _hour_suffix_repl(match: re.Match[str]) -> str:
    hour = int(match.group(1))
    if hour > 23:
        return match.group(0)
    marker = "am" if match.group(2)[:1].lower() == "a" else "pm"
    if hour == 0:
        hour, marker = 12, "am"
    elif hour > 12:
        hour, marker = hour - 12, "pm"
    return f"{int_to_words(hour, hyphen=False)} {marker}"


def _number_words(value: str) -> str:
    if "." in value:
        whole, fraction = value.split(".", 1)
        return f"{int_to_words(int(whole), hyphen=False)} point {digits_to_words(fraction)}"
    return int_to_words(int(value.replace(",", "")), hyphen=False)


def _percent_repl(match: re.Match[str]) -> str:
    return f"{_number_words(match.group(1))} percent"


def _date_repl(match: re.Match[str]) -> str:
    day = int(match.group(2))
    if not 1 <= day <= 31:
        return match.group(0)
    month = _MONTH_NAMES[_MONTH_NUMBERS[match.group(1)[:3].lower()]]
    return f"{month} {ordinal_to_words(day, hyphen=False)}"


def _ordinal_repl(match: re.Match[str]) -> str:
    return ordinal_to_words(int(match.group(1)), hyphen=False)


def _plain_number_repl(match: re.Match[str]) -> str:
    return int_to_words(int(match.group(1)), hyphen=False)


def _grouped_number_repl(match: re.Match[str]) -> str:
    return int_to_words(int(match.group(1).replace(",", "")), hyphen=False)


def _decimal_repl(match: re.Match[str]) -> str:
    return (
        f"{int_to_words(int(match.group(1)), hyphen=False)} point {digits_to_words(match.group(2))}"
    )


def _expand_abbreviations(text: str) -> str:
    text = _STREET_AFTER_WORD_RE.sub(" street", text)
    text = _SAINT_BEFORE_NAME_RE.sub("saint", text)
    text = _STREET_FALLBACK_RE.sub(" street", text)
    for pattern, replacement in _ABBREVIATIONS:
        text = pattern.sub(replacement, text)
    return text


def _unify_variants(text: str) -> str:
    for pattern, replacement in _VARIANTS:
        text = pattern.sub(replacement, text)
    return text


def normalize_en(text: str) -> str:
    """Canonical English form for WER comparison; idempotent."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = _NUMBER_ABBREV_RE.sub("number ", text)
    text = _MONEY_RE.sub(_money_repl, text)
    text = _PHONE_RE.sub(_phone_repl, text)
    text = _TIME_RE.sub(_time_repl, text)
    text = _HOUR_SUFFIX_RE.sub(_hour_suffix_repl, text)
    text = _PERCENT_RE.sub(_percent_repl, text)
    text = _DATE_RE.sub(_date_repl, text)
    text = _ORDINAL_RE.sub(_ordinal_repl, text)
    text = _GROUPED_NUMBER_RE.sub(_grouped_number_repl, text)
    text = _DECIMAL_RE.sub(_decimal_repl, text)
    text = _PLAIN_NUMBER_RE.sub(_plain_number_repl, text)
    text = _expand_abbreviations(text)
    text = text.replace("&", " and ")
    text = text.lower()
    text = _unify_variants(text)
    text = _PUNCTUATION_RE.sub(" ", text)
    # Punctuation removal can expose digit runs the context patterns skipped
    # (".5", "3,.5"); spelling them out here keeps the output digit-free and
    # therefore idempotent.
    text = _LEFTOVER_DIGITS_RE.sub(lambda m: int_to_words(int(m.group()), hyphen=False), text)
    text = _EDGE_APOSTROPHE_RE.sub("", text)
    return _WHITESPACE_RE.sub(" ", text).strip()
