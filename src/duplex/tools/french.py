"""French appointments: how they are read back, and what a caller's French means.

The clinic's summaries stay in English, and so does the check that a caller heard
one before anything is booked. :func:`read_back` says a summary in French, and
:func:`in_english` turns the days, times, services and the word "annuler" of a
French sentence back into English, so that :class:`duplex.tools.policy.ToolPolicy`
needs only one check for both languages.

:func:`agrees_in_french` decides whether an answer is a yes. It is strict: every
word must be agreement or name this very appointment. Any other word ("non",
"mais", "plutôt", "demain") means that the agent asks again.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from typing import Final

from duplex.asr.normalize import normalize_en
from duplex.tools.answers import Change

__all__ = [
    "agrees_in_french",
    "claim_in_english",
    "day_in_french",
    "in_english",
    "plain_words",
    "read_back",
    "service_in_french",
    "time_in_french",
]

#: English name: the French one with "un"/"une", and with "le"/"la"/"l'".
_SERVICES: Final[dict[str, tuple[str, str]]] = {
    "Initial Assessment": ("une évaluation initiale", "l'évaluation initiale"),
    "Follow-up Treatment": ("un traitement de suivi", "le traitement de suivi"),
    "Sports Massage": ("un massage sportif", "le massage sportif"),
    "Vestibular Assessment": ("une évaluation vestibulaire", "l'évaluation vestibulaire"),
    "Acupuncture": ("une séance d'acupuncture", "la séance d'acupuncture"),
    "Therapeutic Massage": ("un massage thérapeutique", "le massage thérapeutique"),
}
_WEEKDAYS: Final[dict[str, str]] = {
    "Monday": "lundi",
    "Tuesday": "mardi",
    "Wednesday": "mercredi",
    "Thursday": "jeudi",
    "Friday": "vendredi",
    "Saturday": "samedi",
    "Sunday": "dimanche",
}
_MONTHS: Final[dict[str, str]] = {
    "January": "janvier",
    "February": "février",
    "March": "mars",
    "April": "avril",
    "May": "mai",
    "June": "juin",
    "July": "juillet",
    "August": "août",
    "September": "septembre",
    "October": "octobre",
    "November": "novembre",
    "December": "décembre",
}
_SUMMARY: Final = re.compile(
    r"(?P<cancel>cancel the )?(?:an? )?(?P<service>.+?) with (?P<who>.+?) on (?P<weekday>\w+day), "
    r"(?P<month>\w+) (?P<day>\d+) at (?P<hour>\d+):(?P<minute>\d\d) (?P<half>AM|PM)"
)


def _plain(text: str) -> str:
    """Lower case without accents; apostrophes and hyphens become spaces."""
    letters = unicodedata.normalize(
        "NFD", text.lower().replace("\N{LATIN SMALL LIGATURE OE}", "oe")
    )
    plain = "".join(c for c in letters if not unicodedata.combining(c))
    return re.sub(r"[\s'\u2019\u00a0-]+", " ", plain).strip()


def plain_words(text: str) -> str:
    """Lower-case words without accents and punctuation."""
    return re.sub(r"[^a-z0-9]+", " ", _plain(text)).strip()


def _number_words() -> dict[str, int]:
    small = [
        "zero",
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
    ]
    words = {word: number for number, word in enumerate(small)}
    words |= {"une": 1, "dix sept": 17, "dix huit": 18, "dix neuf": 19}
    for tens, start in (("vingt", 20), ("trente", 30), ("quarante", 40), ("cinquante", 50)):
        words |= {tens: start, f"{tens} et un": start + 1, f"{tens} et une": start + 1}
        words |= {f"{tens} {small[unit]}": start + unit for unit in range(2, 10)}
    return words


_NUMBERS: Final = _number_words()
_NUMBER: Final = rf"(?:\d{{1,2}}|{'|'.join(sorted(_NUMBERS, key=len, reverse=True))})"
_CLOCK: Final = re.compile(
    rf"\b(?P<at>a )?(?P<hour>{_NUMBER}) ?h(?:eures?)?(?![a-z])"
    rf"(?: ?(?P<minute>{_NUMBER}|et demie?|et quart|moins (?:le )?quart)\b)?"
    r"(?: (?P<part>du matin|de l apres midi|du soir)\b)?"
)
_NOON: Final = re.compile(r"\b(?P<at>a )?(?<!apres )midi(?P<half> et demie?)?\b")
_MONTH: Final = "|".join(_plain(month) for month in _MONTHS.values())
_DATE: Final = re.compile(rf"\b(?P<day>1er|premier|{_NUMBER}) (?P<month>{_MONTH})\b")
_DAY_ALONE: Final = re.compile(rf"\ble (?P<day>{_NUMBER})\b")
_WEEKDAY: Final = re.compile(
    rf"\b(?:le )?(?P<day>{'|'.join(_WEEKDAYS.values())})\b(?P<next> prochain)?"
    r"(?P<week> (?:de )?la semaine prochaine)?"
)
_ENGLISH_WEEKDAYS: Final = {french: english for english, french in _WEEKDAYS.items()}
_ENGLISH_MONTHS: Final = {_plain(french): english for english, french in _MONTHS.items()}
#: Whole names first, then the short ones that callers use.
_SERVICE_NAMES: Final[tuple[tuple[str, str], ...]] = (
    (r"evaluation initiale", "initial assessment"),
    (r"evaluation vestibulaire", "vestibular assessment"),
    (r"(?:traitement|rendez vous|seance) de suivi|suivi", "follow-up treatment"),
    (r"massage (?:sportif|de sport)", "sports massage"),
    (r"massage therapeutique", "therapeutic massage"),
    (r"(?:seance d )?acupuncture", "acupuncture"),
    (r"evaluation", "assessment"),
)
_OTHER_WORDS: Final[tuple[tuple[str, str], ...]] = (
    (r"annul\w+ (?:le|la|l|votre|mon) ", "cancel the "),
    (r"annul\w+\b", "cancel"),
    (r"avec\b", "with"),
    (r"apres demain\b", "day after tomorrow"),
    (r"demain\b", "tomorrow"),
    (r"aujourd hui\b", "today"),
    (r"(?:en |dans l |l )?apres midi\b", "in the afternoon"),
    (r"(?:le |au )?matin\b", "in the morning"),
    (r"(?:le |en )?soir(?:ee)?\b", "in the evening"),
)


def _number(words: str) -> int:
    if words in ("1er", "premier"):
        return 1
    return int(words) if words.isdigit() else _NUMBERS[words]


def _ordinal(number: int) -> str:
    ending = "th" if 10 < number < 20 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{ending}"


def _clock_in_english(match: re.Match[str], *, by_caller: bool) -> str:
    hour, said, part = _number(match["hour"]), match["minute"] or "", match["part"] or ""
    if said.startswith("moins"):
        hour, minute = hour - 1, 45
    else:
        minute = {"et demi": 30, "et demie": 30, "et quart": 15}.get(said, -1)
        minute = minute if minute >= 0 else _number(said or "zero")
    if not 0 <= hour <= 23 or minute > 59:
        return match[0]
    lead = "at " if match["at"] else ""
    if part and hour < 13:
        half = "AM" if part == "du matin" else "PM"
    elif by_caller and 0 < hour < 13:  # "deux heures" may well be 14:00
        return f"{lead}{hour}:{minute:02d}" if minute else f"{lead}{hour} o'clock"
    else:
        half = "AM" if hour < 12 else "PM"
    return f"{lead}{hour % 12 or 12}:{minute:02d} {half}"


def _weekday_in_english(match: re.Match[str]) -> str:
    following = "next " if match["next"] else ""
    return f"on {following}{_ENGLISH_WEEKDAYS[match['day']]}{' next week' if match['week'] else ''}"


def in_english(text: str, *, by_caller: bool = False) -> str:
    """``text`` with its appointment words in English; everything else stays French.

    The agent says times on the 24-hour clock. With ``by_caller``, an hour up to
    twelve is left without "AM" or "PM".
    """
    said = _plain(text)
    for pattern, name in _SERVICE_NAMES:
        said = re.sub(rf"\b(?:{pattern})\b", name, said)
    said = _CLOCK.sub(lambda m: _clock_in_english(m, by_caller=by_caller), said)
    said = _NOON.sub(
        lambda m: f"{'at ' if m['at'] else ''}12:{'30' if m['half'] else '00'} PM", said
    )
    said = _DATE.sub(lambda m: f"{_ENGLISH_MONTHS[m['month']]} {_number(m['day'])}", said)
    said = _DAY_ALONE.sub(lambda m: f"on the {_ordinal(_number(m['day']))}", said)
    said = _WEEKDAY.sub(_weekday_in_english, said)
    for pattern, english in _OTHER_WORDS:
        said = re.sub(rf"\b{pattern}", english, said)
    return said


def time_in_french(hour: int, minute: int) -> str:
    """A time on the 24-hour clock, written so that a voice reads it well."""
    return f"{hour} heure{'s' if hour > 1 else ''}" + (f" {minute:02d}" if minute else "")


def day_in_french(day: date) -> str:
    """ "mardi 20 octobre"."""
    month = list(_MONTHS.values())[day.month - 1]
    return f"{list(_WEEKDAYS.values())[day.weekday()]} {'1er' if day.day == 1 else day.day} {month}"


def service_in_french(name: str, *, definite: bool = False) -> str:
    """ "Sports Massage" as "un massage sportif", or "le massage sportif"."""
    known = _SERVICES.get(name)
    if known is None:
        return f"{'le' if definite else 'un'} rendez-vous pour {name}"
    return known[definite]


def read_back(summary: str) -> str:
    """The clinic's summary of a booking or a cancellation, in French.

    A cancellation starts with "annuler". An unknown form comes back unchanged.
    """
    match = _SUMMARY.fullmatch(summary)
    if match is None or match["weekday"] not in _WEEKDAYS or match["month"] not in _MONTHS:
        return summary
    cancels = match["cancel"] is not None
    hour = int(match["hour"]) % 12 + (12 if match["half"] == "PM" else 0)
    day = "1er" if match["day"] == "1" else match["day"]
    return (
        f"{'annuler ' if cancels else ''}{service_in_french(match['service'], definite=cancels)} "
        f"avec {match['who']} le {_WEEKDAYS[match['weekday']]} {day} {_MONTHS[match['month']]} "
        f"à {time_in_french(hour, int(match['minute']))}"
    )


_DAYS: Final = "|".join(_WEEKDAYS.values())
#: A clear yes, to anything that was read back.
_YES: Final = re.compile(
    r"\b(?:oui|ouais|yes|yeah|ok|okay|d accord|parfait|excellent|entendu|volontiers|avec plaisir"
    r"|certainement|absolument|exactement|effectivement|tout a fait|bien sur|c est ca|allez y"
    r"|vas y|pas de (?:probleme|souci)|(?:je )?confirme[rz]?)\b"
)
#: A yes to booking only: after "shall I cancel it?", these may mean "leave it".
_SUITS: Final = re.compile(
    r"\b(?:c est (?:bon|beau|correct)|ca (?:marche|me va|me convient|fonctionne)|me convient)\b"
)
#: The same, but clear enough to stand beside a "merci".
_TAKES_IT: Final = re.compile(
    r"\b(?:(?:oui |parfait )?tres bien|impeccable|super|je (?:le|la) prends|on fait ca|va pour(?: (?:ca|le))?"
    r"|ca (?:fait mon affaire|me convient (?:parfaitement|tres bien))"
    r"|(?:je )?confirme[rz]? (?:le|mon|ce) rendez vous|(?:je )?confirme[rz]? la reservation)\b"
)
_CONFIRMS_THE_CANCELLATION: Final = re.compile(r"\b(?:je )?confirme[rz]? l annulation\b")
_IT: Final = r"(?: (?:(?:le|mon|ce) rendez vous|le|la|l|ca|cela))?"
_BOOK: Final = re.compile(rf"\b(?:l )?reserve[rz]?{_IT}\b")
_CANCEL: Final = re.compile(rf"\b(?:l )?(?:annule|supprime)[rz]?{_IT}(?: de(?= (?:{_DAYS})\b))?")
_MOVE: Final = re.compile(rf"\b(?:l )?(?:deplace|change|reporte)[rz]?{_IT}\b")
#: Words that change nothing beside a yes.
_FILLER: Final = frozenset(
    [
        "s",
        "il",
        "vous",
        "te",
        "plait",
        "please",
        "merci",
        "beaucoup",
        "bien",
        "tres",
        "je",
        "ca",
        "c",
        "est",
        "le",
        "la",
        "l",
        "pour",
        "moi",
        "pouvez",
        "alors",
        "donc",
        "madame",
        "monsieur",
        "a",
        "et",
        "on",
    ]
)
_FIRST_ONE: Final = re.compile(
    r"\ble premier(?: creneau| rendez vous)? (?:me (?:va|convient)|est (?:bon|parfait|correct))\b"
)
#: "Oui, et ..." isn't finished, so it's no yes yet.
_CUT_OFF: Final = re.compile(
    r"\b(?:et(?: vous)?|donc|alors(?: l[ea]?)?|je|un|une|avec|pour|c est)$"
)
#: "Vous confirmez mardi" asks, also without a question mark.
_ASKS: Final = re.compile(r"\bvous (?:me |le )?(?:confirmez|reservez|annulez|deplacez)\b")
#: "Oui, jeudi à treize heures." agrees; "Jeudi, c'est parfait." and "À jeudi." keep it.
_ONLY_YES: Final = re.compile(
    r"(?:oui|c est ca)\b(?!.*\b(?:parfait|excellent|pour|confirme[rz]?|d accord|ok|okay)\b)(?! a (?:lundi|mardi|mercredi|jeudi|vendredi)\b)"
)
#: After "je vais annuler ...", as likely "fine, leave it" as a yes.
_POLITE_NO: Final = re.compile(r"(?:c est )?(?:parfait|excellent)(?: merci(?: beaucoup)?)?")
_AROUND: Final = re.compile(r"\b(?:avec|(?:en |dans l |l )?apres midi|(?:le |au )?matin)\b")


def agrees_in_french(
    answer: str, change: Change, *, cancels: bool, moves_from: Change | None
) -> bool:
    """Whether ``answer`` is a clear yes to ``change`` and holds nothing else.

    The arguments are those of :func:`duplex.tools.answers.agrees`.
    """
    if "?" in answer:
        return False
    said = plain_words(answer)
    # "avec plaisir" and "pas de problème" must go before "avec" and "pas" are read.
    books = not cancels and moves_from is None
    first = _TAKES_IT if books else _CONFIRMS_THE_CANCELLATION if cancels else None
    rest, clear = first.subn(" ", said) if first else (said, 0)
    rest, yes = _YES.subn(" ", rest)
    yes += clear
    if books:  # beside a yes only: "Le premier créneau me va. Oui."
        rest = _FIRST_ONE.sub(" ", rest)
    if moves_from is not None:  # "de jeudi à mardi", "mardi au lieu de jeudi"
        old = _WEEKDAYS.get(moves_from.weekday.capitalize(), "")
        rest = re.sub(rf"\b(?:au lieu )?de {old}\b(?: a(?= (?:{_DAYS})\b))?", " ", rest)
    if change.differs(normalize_en(in_english(rest, by_caller=True))):
        return False
    if books:
        rest, suits = _SUITS.subn(" ", rest)
        # "C'est bon, merci." alone can be a polite no.
        yes += suits if "merci" not in said.split() else 0
    echo = _BOOK if books else _CANCEL if cancels else _MOVE
    rest = echo.sub(" ", rest)
    for pattern in (_CLOCK, _NOON, _DATE, _DAY_ALONE, _WEEKDAY):
        rest = pattern.sub(lambda m: m["next"] or " " if "next" in m.groupdict() else " ", rest)
    for name, _ in _SERVICE_NAMES:
        rest = re.sub(rf"\b(?:un |une )?(?:{name}|massage)\b", " ", rest)
    words = set(_AROUND.sub(" ", rest).split())
    if _ASKS.search(said) or _CUT_OFF.search(said):
        return False
    if cancels and moves_from is None and not echo.search(said):
        # Besides a plain yes, words about the appointment itself keep it.
        kept = any(p.search(said) for p in (_CLOCK, _NOON, _DATE, _DAY_ALONE, _WEEKDAY))
        kept = kept or bool(set(said.split()) & set(_plain(change.practitioner).split()))
        if (kept or "rendez vous" in said) and not _ONLY_YES.match(said):
            return False
    if cancels and moves_from is None and _POLITE_NO.fullmatch(said):
        return False
    if re.search(r"\bc est (?:moi|tout|vous)\b", said):
        return False
    return yes > 0 and words <= _FILLER | set(_plain(change.practitioner).split())


_BOOKED: Final = r"(?:reserve|confirme|inscrit|note|planifie|enregistre)e?s?"
_DONE: Final = r"(?:fait|regle|termine|complete|effectue)e?s?"
_MOVED: Final = r"(?:deplace|change|reporte|modifie)e?s?"
_ADVERBS: Final = r"(?: (?:maintenant|bien|deja|tout|donc))*"
#: Only these forms, with their accents, can claim in French that something is done.
_MAY_CLAIM: Final = re.compile(
    r"\b(?:r[ée]serv[ée]|confirm[ée]|inscrit|not[ée]|planifi[ée]|enregistr[ée]|annul[ée]|d[ée]plac[ée]"
    r"|chang[ée]|report[ée]|modifi[ée]|(?:c'est|est) (?:fait|r[ée]gl[ée]|termin[ée])|tout est (?:pr[êe]t|en ordre))"
    r"(?:e?s?)\b(?!r)",
    re.IGNORECASE,
)
_FRENCH_WORD: Final = re.compile(
    r"\b(?:c est|est|ete|j ai|je|l ai|vous etes|votre|vos|le|la|rendez vous|avec|tout)\b"
)
_CLAIM_WORDS: Final[tuple[tuple[str, str], ...]] = (
    # Not done, or not yet: "n'est pas encore réservé", "je n'ai pas pu annuler".
    (
        r"\bn (?:est|a|ai|avez|etes|ont|sont) (?:pas|plus|jamais)(?: encore)?(?: ete| pu)?\b",
        "is not",
    ),
    (r"\b(?:pas|jamais) encore\b", "not"),
    (r"\b(?:je vais|je peux|je pourrais|je voudrais|on va|nous allons)\b", "i will"),
    (
        r"\b(?:une fois|des|quand|lorsque|si|avant)\b(?= (?:que|vous|c est|ce sera|votre|le))",
        "once you confirm",
    ),
    (rf"\b(?:je l|nous l|on l) (?:ai|avons|a){_ADVERBS} {_BOOKED}\b", "i've booked it"),
    (
        rf"\b(?:je l|nous l|on l) (?:ai|avons|a){_ADVERBS} (?:annulee?|cancel)\b",
        "i've cancelled it",
    ),
    (rf"\b(?:je l|nous l|on l) (?:ai|avons|a){_ADVERBS} {_MOVED}\b", "i've moved it"),
    (rf"\b(?:j ai|nous avons|on a){_ADVERBS} {_BOOKED}\b", "i've booked"),
    (rf"\b(?:j ai|nous avons|on a){_ADVERBS} (?:annule|cancel)\b", "i've cancelled"),
    (rf"\b(?:j ai|nous avons|on a){_ADVERBS} {_MOVED}\b", "i've moved"),
    (rf"\bvous etes{_ADVERBS} {_BOOKED}\b", "you're booked"),
    (rf"\bvous avez{_ADVERBS} (?:un|votre) rendez vous{_ADVERBS} {_BOOKED}\b", "you're booked"),
    (rf"\bc est{_ADVERBS} {_BOOKED}\b", "it's booked"),
    (rf"\bc est{_ADVERBS} (?:annulee?|cancel)\b", "it's cancelled"),
    (rf"\bc est{_ADVERBS} {_MOVED}\b", "it's moved"),
    (rf"\bc est{_ADVERBS} {_DONE}\b", "it's done"),
    (r"\btout est (?:pret|en ordre|regle|fait|confirme|reserve)\b", "you're all set"),
    (rf"\b(?:est|(?:a|ont)(?: bien)? ete|sont){_ADVERBS} {_BOOKED}\b", "is booked"),
    (rf"\b(?:est|(?:a|ont)(?: bien)? ete|sont){_ADVERBS} (?:annulee?s?|cancel)\b", "is cancelled"),
    (rf"\b(?:est|(?:a|ont)(?: bien)? ete|sont){_ADVERBS} {_MOVED}\b", "is moved"),
    (rf"\b(?:est|a(?: bien)? ete){_ADVERBS} {_DONE}\b", "is done"),
    (r"\b(?:votre|vos)\b", "your"),
    (r"\b(?:nouveau |ancien )?rendez vous\b", "appointment"),
    (r"\breservation\b", "booking"),
    (r"\bannulation\b", "cancellation"),
    (rf"^{_BOOKED}(?=[.!, ]|$)", "it's booked"),
    (r"^(?:annulee?|cancel)(?=[.!]|$)", "it's cancelled"),
    (
        r"\b(?:le|la|l) (?=(?:appointment|booking|cancellation|initial|vestibular|sports|therapeutic|follow|acup))",
        "the ",
    ),
)


def claim_in_english(sentence: str) -> str:
    """A French sentence that may say something is booked or cancelled, in English.

    The guard against untrue claims then judges it like an English one. A sentence
    without such a word, or one that isn't French, comes back unchanged.
    """
    plain = _plain(sentence)
    if _MAY_CLAIM.search(sentence) is None or _FRENCH_WORD.search(plain) is None:
        alone = re.fullmatch(rf"(?:{_BOOKED}|annulee?s?)[ .!]*", plain)
        if alone is None or plain == sentence.lower().strip():
            return sentence
    said = in_english(sentence)
    for pattern, english in _CLAIM_WORDS:
        said = re.sub(pattern, english, said)
    return said
