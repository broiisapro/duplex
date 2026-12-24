"""normalize_en table, idempotency and notation-equivalence tests."""

from __future__ import annotations

import random

import pytest

from duplex.asr.normalize import normalize_en

CASES: list[tuple[str, str, str]] = [
    ("hello", "Hello, world!", "hello world"),
    ("contraction", "DON'T STOP", "don't stop"),
    ("curly_apostrophe", "It\u2019s fine", "it's fine"),
    ("question", "Is it fine? Yes, it's fine.", "is it fine yes it's fine"),
    ("whitespace", "  too   many\nspaces ", "too many spaces"),
    ("punctuation_only", "...", ""),
    # --- numbers and measures -------------------------------------------------
    ("number", "Room 101", "room one hundred one"),
    ("grouped_number", "1,200 dollars", "one thousand two hundred dollars"),
    ("decimal", "3.5", "three point five"),
    ("percent", "50%", "fifty percent"),
    ("percent_decimal", "3.5%", "three point five percent"),
    ("ordinal", "21st", "twenty first"),
    ("money", "$85", "eighty five dollars"),
    ("money_cents_zero", "$85.00", "eighty five dollars"),
    ("money_thousands", "$1,200", "twelve hundred dollars"),
    ("money_cents_only", "$0.50", "fifty cents"),
    ("money_one_cent", "$1.01", "one dollar and one cent"),
    ("time", "3:30", "three thirty"),
    ("time_pm", "3:30 pm", "three thirty pm"),
    ("time_oclock", "10:00", "ten o'clock"),
    ("time_compact", "2pm", "two pm"),
    ("time_minutes", "10:15", "ten fifteen"),
    ("time_oh_minutes", "3:05", "three oh five"),
    ("time_before_a_word", "2:30 works, yes", "two thirty works yes"),
    ("time_before_an_am_word", "3:30 ambulance", "three thirty ambulance"),
    ("time_pm_before_a_word", "3:30 p.m. works", "three thirty pm works"),
    ("two_times", "2:30 and 3:30", "two thirty and three thirty"),
    ("date", "Oct. 21", "october twenty first"),
    ("phone_dashed", "613-555-0142", "six one three five five five zero one four two"),
    ("phone_parenthesised", "(613) 555 0142", "six one three five five five zero one four two"),
    ("ampersand", "Tom & Jerry", "tom and jerry"),
    # --- abbreviations --------------------------------------------------------
    ("doctor", "Dr. Chen", "doctor chen"),
    ("street", "Main St.", "main street"),
    ("saint", "St. John", "saint john"),
    ("no_number", "No. 5", "number five"),
    ("no_negation", "the answer is no.", "the answer is no"),
    ("am_pm_standalone", "5 p.m.", "five pm"),
    # --- spelling variants ----------------------------------------------------
    ("okay", "Okay", "okay"),
    ("ok", "OK", "okay"),
    ("mm_hm_hyphen", "mm-hm", "mm hm"),
    ("mhm", "mhm", "mm hm"),
    ("mm_hmm", "mm hmm", "mm hm"),
    ("uh_huh_hyphen", "uh-huh", "uh huh"),
    ("uh_huh_spaced", "uh huh", "uh huh"),
    ("variants_mixed_case", "Mm-Hm! Uh-Huh?", "mm hm uh huh"),
    ("yep", "yep", "yeah"),
    ("yeah", "yeah", "yeah"),
    ("i_see", "I see", "i see"),
    ("got_it", "Got it!", "got it"),
]


@pytest.mark.parametrize(
    ("text", "expected"), [(c[1], c[2]) for c in CASES], ids=[c[0] for c in CASES]
)
def test_normalize_en_table(text: str, expected: str) -> None:
    assert normalize_en(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"), [(c[1], c[2]) for c in CASES], ids=[c[0] for c in CASES]
)
def test_normalize_en_table_output_is_idempotent(text: str, expected: str) -> None:
    assert normalize_en(expected) == expected


def test_normalize_en_notation_variants_agree() -> None:
    pairs = [
        ("3:30 PM", "three thirty pm"),
        ("$85.00", "eighty-five dollars"),
        ("eighty five dollars", "eighty-five dollars"),
        ("OK", "okay"),
        ("ok", "Okay"),
        ("mm-hm", "mhm"),
        ("mm-hm", "mm hmm"),
        ("uh-huh", "uh huh"),
        ("Oct. 21", "October 21st"),
        ("(613) 555 0142", "613-555-0142"),
    ]
    for left, right in pairs:
        assert normalize_en(left) == normalize_en(right), (left, right)


def test_normalize_en_idempotent_property() -> None:
    rng = random.Random(20261017)
    tokens = [
        "okay",
        "OK",
        "3:30",
        "10:15",
        "$85.00",
        "$1,200",
        "50%",
        "Oct.",
        "21",
        "21st",
        "Dr.",
        "Chen",
        "613-555-0142",
        "(613)",
        "555",
        "0142",
        "mm-hm",
        "uh-huh",
        "yep",
        "don't",
        "it's",
        "3.5",
        ",",
        ".",
        "?",
        "!",
        "&",
        "the",
        "clinic",
        "is",
        "open",
        "at",
        "five",
        "p.m.",
        "2026",
        "room",
        "101",
    ]
    punctuation = ",.!?&$%"
    for _ in range(500):
        parts: list[str] = []
        for _ in range(rng.randint(1, 25)):
            token = rng.choice(tokens)
            parts.append(token)
            if rng.random() < 0.3:
                parts.append(rng.choice(punctuation))
        text = " ".join(parts)
        once = normalize_en(text)
        assert normalize_en(once) == once, text


def test_normalize_en_keeps_word_content() -> None:
    # Every alphabetic token of the input survives in some form: nothing is
    # dropped apart from punctuation and notation.
    text = "Please book Tuesday at three thirty with doctor Chen."
    assert normalize_en(text) == "please book tuesday at three thirty with doctor chen"
