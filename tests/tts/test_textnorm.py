"""normalize_for_tts table and behaviour tests."""

from __future__ import annotations

import pytest

from duplex.agent.prompts import EMERGENCY_TEXT
from duplex.tts.textnorm import normalize_for_tts

CASES: list[tuple[str, str, str]] = [
    # --- prices ---------------------------------------------------------------
    ("price_dollars", "$85.00", "eighty-five dollars"),
    ("price_thousands", "$1,200", "twelve hundred dollars"),
    ("price_cents_only", "$0.50", "fifty cents"),
    ("price_dollars_and_cents", "$85.50", "eighty-five dollars and fifty cents"),
    ("price_one_dollar_one_cent", "$1.01", "one dollar and one cent"),
    (
        "price_in_sentence",
        "The fee is $85, payable at the desk.",
        "The fee is eighty-five dollars, payable at the desk.",
    ),
    (
        "price_with_minutes",
        "The assessment costs $85.00 and takes 45 minutes.",
        "The assessment costs eighty-five dollars and takes forty-five minutes.",
    ),
    # --- times ----------------------------------------------------------------
    ("time_pm", "3:30 pm", "three thirty PM"),
    ("time_oclock", "10:00", "ten o'clock"),
    ("time_compact", "2pm", "two PM"),
    ("time_minutes", "10:15", "ten fifteen"),
    ("time_oh_minutes", "3:05", "three oh five"),
    ("time_before_a_word", "How about 2:30 on Tuesday?", "How about two thirty on Tuesday?"),
    ("time_before_an_am_word", "3:30 ambulance", "three thirty ambulance"),
    ("two_times", "2:30 and 3:30 pm", "two thirty and three thirty PM"),
    ("time_24h", "15:30", "three thirty PM"),
    ("time_midnight", "0:30", "twelve thirty AM"),
    ("time_noon", "12:00 pm", "twelve PM"),
    ("time_am", "10:00 am", "ten AM"),
    ("time_with_period_suffix", "5 p.m.", "five PM"),
    # --- dates and ordinals ---------------------------------------------------
    ("date_abbreviated", "Oct. 21", "October twenty-first"),
    ("date_full", "January 5", "January fifth"),
    ("date_in_may", "May 3 or March 12", "May third or March twelfth"),
    ("date_lower_case", "oct 21", "October twenty-first"),
    ("may_as_a_verb", "You may 3 times try.", "You may three times try."),
    ("march_as_a_verb", "They march 5 miles.", "They march five miles."),
    ("ordinal", "21st", "twenty-first"),
    ("ordinals_in_list", "1st and 3rd", "first and third"),
    ("ordinal_22nd", "22nd", "twenty-second"),
    # --- abbreviations --------------------------------------------------------
    ("doctor", "Dr. Chen", "Doctor Chen"),
    ("mister", "Mr. Lee", "Mister Lee"),
    ("missus", "Mrs. Patel", "Missus Patel"),
    ("miss", "Ms. Ray", "Miss Ray"),
    ("street_after_word", "Main St.", "Main Street"),
    ("saint_before_name", "St. John", "Saint John"),
    ("avenue", "Wellington Ave.", "Wellington Avenue"),
    ("junior", "Jr.", "Junior"),
    ("et_cetera", "etc.", "et cetera"),
    ("for_example", "e.g. Tuesday", "for example Tuesday"),
    ("that_is", "i.e. today", "that is today"),
    ("versus", "plan A vs. plan B", "plan A versus plan B"),
    ("number_abbrev", "No. 5", "Number five"),
    ("figure", "See Fig. 3", "See Figure three"),
    ("approximately", "approx. 5", "approximately five"),
    ("standalone_am", "a.m.", "A M"),
    # --- phone numbers --------------------------------------------------------
    ("phone_dashed", "613-555-0142", "six one three, five five five, zero one four two"),
    ("phone_parenthesised", "(613) 555 0142", "six one three, five five five, zero one four two"),
    (
        "phone_country_code",
        "+1 613 555 0142",
        "one, six one three, five five five, zero one four two",
    ),
    (
        "phone_toll_free",
        "1-800-555-0142",
        "one, eight zero zero, five five five, zero one four two",
    ),
    (
        "phone_in_sentence",
        "Call 613-555-0142, please.",
        "Call six one three, five five five, zero one four two, please.",
    ),
    # --- percentages, symbols, numbers ---------------------------------------
    ("percent", "50%", "fifty percent"),
    ("percent_decimal", "3.5%", "three point five percent"),
    ("ampersand", "Tom & Jerry", "Tom and Jerry"),
    ("decimal", "3.5", "three point five"),
    ("grouped_number", "1,200", "one thousand two hundred"),
    ("hundred", "100", "one hundred"),
    ("zero", "0", "zero"),
    ("year_style_number", "2026", "two thousand twenty-six"),
    # --- markdown and emoji ---------------------------------------------------
    ("markdown_bold_italic", "**bold** and *italic*", "bold and italic"),
    ("markdown_code", "Use `code` now", "Use code now"),
    ("markdown_heading", "# Heading", "Heading"),
    ("markdown_bullets", "- item one\n- item two", "item one item two"),
    ("markdown_ordered", "1. item one\n2. item two", "item one item two"),
    ("markdown_link", "[the clinic](https://example.com)", "the clinic"),
    ("emoji", "Hello 👋 there", "Hello there"),
    ("newlines", "text\n\nFirst line.\nSecond line.", "text First line. Second line."),
    # --- untouched text -------------------------------------------------------
    (
        "plain_sentence",
        "I can help you book a physiotherapy session.",
        "I can help you book a physiotherapy session.",
    ),
    ("apostrophe", "I can't help.", "I can't help."),
    ("greeting", "Harbourview Physio, how can I help?", "Harbourview Physio, how can I help?"),
    ("email_untouched", "Email jane.doe@example.com please.", "Email jane.doe@example.com please."),
]


@pytest.mark.parametrize(
    ("text", "expected"), [(c[1], c[2]) for c in CASES], ids=[c[0] for c in CASES]
)
def test_normalize_for_tts_table(text: str, expected: str) -> None:
    assert normalize_for_tts(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Please hang up and call 911 now.", "Please hang up and call nine one one now."),
        ("Call 911.", "Call nine one one."),
        ("Call or text 988, any time.", "Call or text nine eight eight, any time."),
        ("For advice, call 811.", "For advice, call eight one one."),
        ("That is $911.", "That is nine hundred eleven dollars."),
        ("911.5", "nine hundred eleven point five"),
        ("1911", "one thousand nine hundred eleven"),
    ],
)
def test_emergency_numbers_are_read_digit_by_digit(text: str, expected: str) -> None:
    assert normalize_for_tts(text) == expected


def test_the_emergency_reply_says_nine_one_one() -> None:
    assert "call nine one one" in normalize_for_tts(EMERGENCY_TEXT)


def test_normalize_for_tts_is_deterministic() -> None:
    text = "Book with Dr. Chen on Oct. 21 at 3:30 pm for $85.00, call 613-555-0142."
    first = normalize_for_tts(text)
    for _ in range(5):
        assert normalize_for_tts(text) == first


def test_normalize_for_tts_collapses_whitespace() -> None:
    assert normalize_for_tts("  lots \n\t of   space  ") == "lots of space"


def test_normalize_for_tts_handles_empty_input() -> None:
    assert normalize_for_tts("") == ""
    assert normalize_for_tts("   ") == ""
