"""French text for the voice: numbers, times, prices, dates and short forms."""

from __future__ import annotations

import pytest

from duplex.tts._french import number_words, ordinal_words
from duplex.tts.chunker import SentenceChunker
from duplex.tts.textnorm import normalize_for_tts

NUMBERS = {
    0: "zéro",
    1: "un",
    16: "seize",
    17: "dix-sept",
    21: "vingt et un",
    22: "vingt-deux",
    61: "soixante et un",
    70: "soixante-dix",
    71: "soixante et onze",
    77: "soixante-dix-sept",
    80: "quatre-vingts",
    81: "quatre-vingt-un",
    91: "quatre-vingt-onze",
    99: "quatre-vingt-dix-neuf",
    100: "cent",
    101: "cent un",
    200: "deux cents",
    215: "deux cent quinze",
    1000: "mille",
    1980: "mille neuf cent quatre-vingts",
    2026: "deux mille vingt-six",
    80_000: "quatre-vingt mille",
    200_000: "deux cent mille",
    1_000_000: "un million",
    2_300_000: "deux millions trois cent mille",
}

TEXTS = [
    # Times
    ("à 14 h 30", "à quatorze heures trente"),
    ("à 14h30", "à quatorze heures trente"),
    ("à 14:30", "à quatorze heures trente"),
    ("à 14\u00a0h\u00a030.", "à quatorze heures trente."),
    ("à 9 h", "à neuf heures"),
    ("à 1 h", "à une heure"),
    ("à 21 h 45", "à vingt et une heures quarante-cinq"),
    ("à 14 h 05", "à quatorze heures cinq"),
    ("à 9:00", "à neuf heures"),
    ("à 2:30 PM", "à quatorze heures trente"),
    ("à 12:15 am", "à zéro heure quinze"),
    ("de 9 h à 17 h", "de neuf heures à dix-sept heures"),
    ("de 9 h - 17 h 30", "de neuf heures à dix-sept heures trente"),
    ("à 9 h - appelez avant 10 h", "à neuf heures - appelez avant dix heures"),
    ("24 h avant", "vingt-quatre heures avant"),
    ("à 25:10", "à vingt-cinq:dix"),
    # Prices
    ("85 $", "quatre-vingt-cinq dollars"),
    ("1 $", "un dollar"),
    ("80 $", "quatre-vingts dollars"),
    ("85,50 $", "quatre-vingt-cinq dollars et cinquante cents"),
    ("85,00 $", "quatre-vingt-cinq dollars"),
    ("1 200 $", "mille deux cents dollars"),
    ("1\u202f200,75 $", "mille deux cents dollars et soixante-quinze cents"),
    ("$85", "quatre-vingt-cinq dollars"),
    ("$1,200.50", "mille deux cents dollars et cinquante cents"),
    ("1 000 000 $", "un million de dollars"),
    # Dates
    ("le 3 mars", "le trois mars"),
    ("le 1er mars", "le premier mars"),
    ("le 1 mars", "le premier mars"),
    ("mardi 21 octobre 2026", "mardi vingt et un octobre deux mille vingt-six"),
    ("le 11 août", "le onze août"),
    ("le 31 décembre à 8 h", "le trente et un décembre à huit heures"),
    # Other numbers
    ("la 2e séance", "la deuxième séance"),
    ("la 1re séance", "la première séance"),
    ("1 séance", "une séance"),
    ("21 minutes", "vingt et une minutes"),
    ("45 min", "quarante-cinq minutes"),
    ("15 %", "quinze pour cent"),
    ("2,5 km", "deux virgule cinq km"),
    ("3,05", "trois virgule zéro cinq"),
    ("613-555-0142", "six un trois, cinq cinq cinq, zéro un quatre deux"),
    ("1 800 555 0142", "un, huit zéro zéro, cinq cinq cinq, zéro un quatre deux"),
    ("le 911", "le neuf un un"),
    ("le 9-1-1", "le neuf un un"),
    ("au 811", "au huit un un"),
    ("123, rue Main", "cent vingt-trois, rue Main"),
    # Short forms
    ("M. Tremblay", "Monsieur Tremblay"),
    ("Mme Roy et la Dre Roy", "Madame Roy et la Docteure Roy"),
    ("le Dr Roy", "le Docteur Roy"),
    ("boul. St-Laurent", "boulevard Saint-Laurent"),
    ("p. ex. mardi", "par exemple mardi"),
    ("physio & massage", "physio et massage"),
    ("**Oui**, ça vous convient ?", "Oui, ça vous convient?"),
    ("Je m'appelle Dana.", "Je m'appelle Dana."),
]


@pytest.mark.parametrize(("number", "words"), NUMBERS.items())
def test_numbers(number: int, words: str) -> None:
    assert number_words(number) == words


@pytest.mark.parametrize(
    ("number", "words"),
    [
        (2, "deuxième"),
        (4, "quatrième"),
        (5, "cinquième"),
        (9, "neuvième"),
        (21, "vingt et unième"),
        (80, "quatre-vingtième"),
        (200, "deux centième"),
        (1000, "millième"),
    ],
)
def test_ordinals(number: int, words: str) -> None:
    assert ordinal_words(number) == words


@pytest.mark.parametrize(("text", "spoken"), TEXTS)
def test_french_text(text: str, spoken: str) -> None:
    assert normalize_for_tts(text, language="fr") == spoken


@pytest.mark.parametrize(
    "text",
    [
        "Je peux vous proposer un rendez-vous avec notre physiothérapeute mardi à 14 h 30, ça va ?",
        "Le premier rendez-vous avec notre équipe de physiothérapie coûte en tout 1 200 $ par personne.",
        "Vous avez donc un rendez-vous de physiothérapie avec nous mardi le 3 mars à midi.",
        "Votre rendez-vous de mardi est avec M. Tremblay, au 12 boul. Saint-Laurent.",
    ],
)
def test_a_time_a_price_or_a_name_stays_in_one_piece(text: str) -> None:
    chunker = SentenceChunker()
    pieces = [piece for char in text for piece in chunker.push(char)] + chunker.flush()
    assert " ".join(pieces) == text
    for whole in ("14 h 30", "1 200 $", "3 mars", "M. Tremblay", "boul. Saint-Laurent"):
        assert whole not in text or any(whole in piece for piece in pieces), pieces
