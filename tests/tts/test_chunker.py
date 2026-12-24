"""SentenceChunker tests: the table, split-point invariance and the cost of a push."""

from __future__ import annotations

import random
import sys
from collections.abc import Callable
from types import CodeType

import pytest

from duplex.tts.chunker import SentenceChunker

CASES: list[tuple[str, str, list[str]]] = [
    # --- basic sentences and the four-word minimum ---------------------------
    ("short_reply", "I can help.", ["I can help."]),
    (
        "two_sentences",
        "I can help you. What day works?",
        ["I can help you.", "What day works?"],
    ),
    (
        "short_first_sentence_waits",
        "Sure, I can book that for you.",
        ["Sure, I can book that for you."],
    ),
    (
        "clause_first",
        "I can definitely help, if you'd like.",
        ["I can definitely help,", "if you'd like."],
    ),
    (
        "three_sentences",
        "First sentence is right here. Second one follows. Third ends it.",
        ["First sentence is right here.", "Second one follows.", "Third ends it."],
    ),
    (
        "later_short_sentences",
        "I can help you. Yes. No. Maybe.",
        ["I can help you.", "Yes.", "No.", "Maybe."],
    ),
    ("single_word_sentence", "Really?!", ["Really?!"]),
    ("short_pair", "Yes, please.", ["Yes, please."]),
    # --- the twelve-word cap on the first chunk ------------------------------
    (
        "twelve_word_cap",
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen.",
        ["one two three four five six seven eight nine ten eleven twelve", "thirteen fourteen."],
    ),
    (
        "twelve_word_cap_words_only",
        "a b c d e f g h i j k l m n o p",
        ["a b c d e f g h i j k l", "m n o p"],
    ),
    (
        "cap_then_sentence",
        "one two three four five six seven eight nine ten eleven twelve. Next sentence here.",
        [
            "one two three four five six seven eight nine ten eleven twelve.",
            "Next sentence here.",
        ],
    ),
    (
        "cap_extends_over_phone_number",
        "one two three four five six seven eight nine (613) 555 0142 and then we stop.",
        [
            "one two three four five six seven eight nine (613) 555 0142",
            "and then we stop.",
        ],
    ),
    (
        "cap_extends_over_abbreviation",
        "one two three four five six seven eight nine ten eleven Dr. Smith is here. See you.",
        [
            "one two three four five six seven eight nine ten eleven Dr. Smith",
            "is here.",
            "See you.",
        ],
    ),
    (
        "cap_extends_over_month_date",
        "one two three four five six seven eight nine ten eleven Oct. 21 works. See you.",
        [
            "one two three four five six seven eight nine ten eleven Oct. 21",
            "works.",
            "See you.",
        ],
    ),
    # --- abbreviations --------------------------------------------------------
    ("dr_abbreviation", "I saw Dr. Smith today.", ["I saw Dr. Smith today."]),
    (
        "mr_mrs_abbreviations",
        "Mr. and Mrs. Lee arrived. We said hello.",
        ["Mr. and Mrs. Lee arrived.", "We said hello."],
    ),
    (
        "st_abbreviation",
        "The clinic is on Main St. and it opens at nine.",
        ["The clinic is on Main St. and it opens at nine."],
    ),
    (
        "ave_abbreviation",
        "Turn right on Ave. Road, then left.",
        ["Turn right on Ave. Road,", "then left."],
    ),
    (
        "eg_ie_abbreviations",
        "I will send it via e.g. email, i.e. today, ok?",
        ["I will send it via e.g. email,", "i.e. today, ok?"],
    ),
    (
        "vs_abbreviation",
        "We compared plan A vs. plan B at the clinic.",
        ["We compared plan A vs. plan B at the clinic."],
    ),
    (
        "initial_letter",
        "John F. Kennedy was here.",
        ["John F. Kennedy was here."],
    ),
    ("dotted_acronym", "The U.S.A. is big.", ["The U.S.A. is big."]),
    (
        "am_pm_abbreviations",
        "The slot is at 10:15 a.m. on Tuesday.",
        ["The slot is at 10:15 a.m. on Tuesday."],
    ),
    (
        "pm_sentence_end",
        "Her flight is at 6:45 p.m. tomorrow.",
        ["Her flight is at 6:45 p.m. tomorrow."],
    ),
    (
        "sentence_end_after_no",
        "The answer is no. Then she left.",
        ["The answer is no.", "Then she left."],
    ),
    ("number_abbreviation", "No. 5 is next.", ["No. 5 is next."]),
    (
        "ordinal_date_with_period",
        "The party is on the 21st. of March today.",
        ["The party is on the 21st. of March today."],
    ),
    (
        "figures",
        "See Fig. 3 for details. It shows the setup.",
        ["See Fig. 3 for details.", "It shows the setup."],
    ),
    # --- times, prices, decimals, phone numbers, URLs -------------------------
    (
        "time_and_price",
        "The appointment is at 3:30 pm and costs $85.00, so book it.",
        ["The appointment is at 3:30 pm and costs $85.00,", "so book it."],
    ),
    (
        "time_and_price_with_colon_clause",
        "The initial assessment is at 3:30 pm, which works.",
        ["The initial assessment is at 3:30 pm,", "which works."],
    ),
    (
        "date_and_time",
        "We can do Oct. 21 at 10:15. Does that work?",
        ["We can do Oct. 21 at 10:15.", "Does that work?"],
    ),
    (
        "date_and_time_with_abbreviation",
        "Dr. Smith said to book Oct. 21, 2026 at 3:30 p.m. sharp.",
        ["Dr. Smith said to book Oct. 21,", "2026 at 3:30 p.m. sharp."],
    ),
    ("decimal", "The dose is 3.5 mg.", ["The dose is 3.5 mg."]),
    (
        "decimal_costs",
        "It costs 3.50 dollars, not 3.5 million.",
        ["It costs 3.50 dollars,", "not 3.5 million."],
    ),
    (
        "price_with_thousands",
        "The price is $1,200, which is fine.",
        ["The price is $1,200,", "which is fine."],
    ),
    (
        "price_with_cents",
        "I paid $1,200.50 for it. It was worth it.",
        ["I paid $1,200.50 for it.", "It was worth it."],
    ),
    (
        "phone_dashed",
        "Call (613) 555 0142 or 613-555-0143, thanks.",
        ["Call (613) 555 0142 or 613-555-0143,", "thanks."],
    ),
    (
        "phone_before_clause",
        "Ring 613-555-0142 right now, please.",
        ["Ring 613-555-0142 right now,", "please."],
    ),
    ("time_only", "It is 10:15 now.", ["It is 10:15 now."]),
    (
        "time_before_sentence_end",
        "The cost is $85.00. That is fine.",
        ["The cost is $85.00.", "That is fine."],
    ),
    (
        "url",
        "Go to https://example.com/docs and read it.",
        ["Go to https://example.com/docs and read it."],
    ),
    (
        "email",
        "Email jane.doe@example.com please.",
        ["Email jane.doe@example.com please."],
    ),
    (
        "version_number",
        "Version 3.5.1 is out. Update now.",
        ["Version 3.5.1 is out.", "Update now."],
    ),
    (
        "ratio",
        "The ratio is 3:1, which is fine.",
        ["The ratio is 3:1,", "which is fine."],
    ),
    (
        "time_in_list",
        "The slots are 9:00 a.m., 10:15 a.m. and 3:30 p.m. Which works?",
        [
            "The slots are 9:00 a.m.,",
            "10:15 a.m. and 3:30 p.m. Which works?",
        ],
    ),
    (
        "time_before_comma_clause",
        "Meet me at 10:15, okay?",
        ["Meet me at 10:15,", "okay?"],
    ),
    ("range_and_dash", "The range is 3—5 meters.", ["The range is 3—5 meters."]),
    (
        "abbreviation_before_em_dash",
        "Meet at 5 p.m.—that works.",
        ["Meet at 5 p.m.—", "that works."],
    ),
    # --- em dash, semicolon, colon, quotes, ellipsis --------------------------
    (
        "em_dash_clause",
        "I can certainly help—just tell me.",
        ["I can certainly help—", "just tell me."],
    ),
    (
        "colon_clause",
        "The plan is simple: book the slot.",
        ["The plan is simple:", "book the slot."],
    ),
    (
        "semicolon_clause_first_chunk",
        "I can help you book; just tell me when.",
        ["I can help you book;", "just tell me when."],
    ),
    (
        "semicolon_does_not_end_later_chunk",
        "I can help you book. Then I can email you; just say when.",
        ["I can help you book.", "Then I can email you; just say when."],
    ),
    (
        "quoted_sentence",
        'The receptionist said "hello." Then she left.',
        ['The receptionist said "hello."', "Then she left."],
    ),
    (
        "quoted_comma",
        'He said, "I can help." Then he left.',
        ['He said, "I can help."', "Then he left."],
    ),
    (
        "apostrophe_possessive",
        "The Smiths' house is nearby. We can meet there.",
        ["The Smiths' house is nearby.", "We can meet there."],
    ),
    ("ellipsis", "Well... I think so.", ["Well... I think so."]),
    (
        "clause_with_be",
        "No, that does not work for me. Can we do Wednesday instead?",
        ["No, that does not work for me.", "Can we do Wednesday instead?"],
    ),
    (
        "two_clauses_first_chunk",
        "The appointment, which is on Tuesday, is confirmed. Anything else?",
        ["The appointment, which is on Tuesday,", "is confirmed.", "Anything else?"],
    ),
    (
        "question_then_statement",
        "May I help you? Yes I can.",
        ["May I help you?", "Yes I can."],
    ),
    # --- whitespace -----------------------------------------------------------
    (
        "whitespace_normalized",
        "  spaced   out   text.   New sentence.  ",
        ["spaced out text. New sentence."],
    ),
    (
        "newlines",
        "\n\nFirst line.\nSecond line.\n",
        ["First line. Second line."],
    ),
]


def _push_in_pieces(text: str, pieces: list[str]) -> list[str]:
    assert "".join(pieces) == text
    chunker = SentenceChunker()
    chunks: list[str] = []
    for piece in pieces:
        chunks.extend(chunker.push(piece))
    chunks.extend(chunker.flush())
    return chunks


@pytest.mark.parametrize(
    ("text", "expected"), [(c[1], c[2]) for c in CASES], ids=[c[0] for c in CASES]
)
def test_table_single_string(text: str, expected: list[str]) -> None:
    assert _push_in_pieces(text, [text]) == expected


@pytest.mark.parametrize(
    ("text", "expected"), [(c[1], c[2]) for c in CASES], ids=[c[0] for c in CASES]
)
def test_table_character_by_character(text: str, expected: list[str]) -> None:
    assert _push_in_pieces(text, list(text)) == expected


@pytest.mark.parametrize(
    ("text", "expected"), [(c[1], c[2]) for c in CASES], ids=[c[0] for c in CASES]
)
def test_table_random_splits(text: str, expected: list[str]) -> None:
    for seed in range(5):
        rng = random.Random(seed)
        pieces: list[str] = []
        rest = text
        while rest:
            size = rng.randint(1, 6)
            pieces.append(rest[:size])
            rest = rest[size:]
        assert _push_in_pieces(text, pieces) == expected, f"seed {seed}"


def test_no_split_inside_time_price_abbrev() -> None:
    """A chunk boundary never lands inside a time, price or abbreviation."""
    cases: list[tuple[str, tuple[str, ...]]] = [
        ("The appointment is at 3:30 pm, so arrive early.", ("3:30 pm",)),
        ("We can do Oct. 21 at 10:15, which is fine.", ("Oct. 21", "10:15")),
        ("Dr. Chen's fee is $85.00, payable at the desk.", ("Dr. Chen", "$85.00")),
        ("Call (613) 555 0142 or 613-555-0143, thanks.", ("(613) 555 0142", "613-555-0143")),
        ("The price is $1,200, which is a discount.", ("$1,200",)),
    ]
    for text, protected in cases:
        one_shot = _push_in_pieces(text, [text])
        assert one_shot == _push_in_pieces(text, list(text)), text
        for phrase in protected:
            assert any(phrase in chunk for chunk in one_shot), (text, phrase, one_shot)


def test_flush_returns_remainder_and_clears() -> None:
    chunker = SentenceChunker()
    assert chunker.push("Hello there,") == []
    assert chunker.flush() == ["Hello there,"]
    assert chunker.flush() == []
    assert chunker.push("A new stream starts. It works now anyway.") == ["A new stream starts."]
    assert chunker.flush() == ["It works now anyway."]


def test_reset_drops_buffered_text() -> None:
    chunker = SentenceChunker()
    chunker.push("I can definitely help,")
    chunker.reset()
    assert chunker.push("New text. It works.") == []
    assert chunker.flush() == ["New text. It works."]


def test_empty_and_whitespace_deltas() -> None:
    chunker = SentenceChunker()
    assert chunker.push("") == []
    assert chunker.push("   \n  ") == []
    assert chunker.flush() == []
    assert chunker.push("Done.") == []
    assert chunker.flush() == ["Done."]


def test_no_empty_chunks_in_table() -> None:
    for _, text, expected in CASES:
        assert all(chunk and chunk.strip() == chunk for chunk in expected), text
        joined = "".join(chunk.replace(" ", "") for chunk in expected)
        assert joined == "".join(text.split()), text


def test_whitespace_only_stream_yields_no_chunks() -> None:
    chunker = SentenceChunker()
    chunks = chunker.push("   ") + chunker.push("\n\t ") + chunker.flush()
    assert chunks == []


def test_custom_thresholds() -> None:
    chunker = SentenceChunker(clause_min_words=2, first_chunk_max_words=3)
    assert chunker.push("Hello there, friend and colleague.") == ["Hello there,"]
    assert chunker.flush() == ["friend and colleague."]
    chunker.reset()
    assert chunker.push("one two three four five six") == ["one two three"]
    assert chunker.flush() == ["four five six"]


def test_invalid_thresholds() -> None:
    with pytest.raises(ValueError, match="clause_min_words"):
        SentenceChunker(clause_min_words=0)
    with pytest.raises(ValueError, match="first_chunk_max_words"):
        SentenceChunker(clause_min_words=5, first_chunk_max_words=4)


def test_random_text_split_invariance() -> None:
    tokens = [
        "I",
        "can",
        "help",
        "you",
        "book",
        "Tuesday",
        "at",
        "3:30",
        "pm",
        "for",
        "$85.00",
        "Dr.",
        "Smith",
        "Oct.",
        "21",
        "e.g.",
        "well",
        "no",
        ".",
        ",",
        "?",
        "!",
        "—",
        "and",
        "then",
        "we",
        "left",
        "Mr.",
        "Mrs.",
        "St.",
        "Ave.",
        "etc.",
        "vs.",
        "a.m.",
        "p.m.",
        "No.",
        "5",
        "613-555-0142",
        "(613)",
        "555",
        "0142",
        "$1,200",
        "3.5",
        "10:15",
        "U.S.A.",
        "J.",
        "F.",
        "March",
        "of",
        "yes",
        "2pm",
        "100",
    ]
    rng = random.Random(20261017)
    for _ in range(300):
        text = " ".join(rng.choice(tokens) for _ in range(rng.randint(1, 40)))
        expected = _push_in_pieces(text, [text])
        pieces: list[str] = []
        rest = text
        while rest:
            size = rng.randint(1, 8)
            pieces.append(rest[:size])
            rest = rest[size:]
        assert _push_in_pieces(text, pieces) == expected, text


def _work(fn: Callable[[], None], counts: Callable[[CodeType], bool]) -> int:
    """Count the lines run and the calls made in the code that ``counts`` picks.

    The count is the same on every run and every machine, which a timing isn't.
    """
    monitoring = sys.monitoring
    events = monitoring.events
    tool_id = next(i for i in range(6) if monitoring.get_tool(i) is None)
    count = 0

    def on_event(code: CodeType, *_: object) -> None:
        nonlocal count
        if counts(code):
            count += 1

    monitoring.use_tool_id(tool_id, "chunker-work")
    try:
        monitoring.register_callback(tool_id, events.LINE, on_event)
        monitoring.register_callback(tool_id, events.CALL, on_event)
        monitoring.set_events(tool_id, events.LINE | events.CALL)
        fn()
    finally:
        monitoring.set_events(tool_id, events.NO_EVENTS)
        monitoring.register_callback(tool_id, events.LINE, None)
        monitoring.register_callback(tool_id, events.CALL, None)
        monitoring.free_tool_id(tool_id)
    return count


def test_push_latency_typical_delta() -> None:
    """Pushing a 6-character delta costs a small multiple of scanning it.

    Both sides are counted in lines and calls, not timed, so a busy machine
    can't change the result. The ratio is 10 today; reading the buffer from
    the start on every push makes it 23.
    """
    text = "Sure, I can help you with that. How about Tuesday at three thirty? "
    deltas = [text[i : i + 6] for i in range(0, len(text), 6)]

    def push_all() -> None:
        chunker = SentenceChunker()
        for delta in deltas:
            chunker.push(delta)
        chunker.flush()

    def scan_all() -> None:
        for delta in deltas:
            delta.find(".")
            delta.find("?")
            delta.rfind(" ")
        "".join(deltas)

    chunker_file = SentenceChunker.push.__code__.co_filename
    pushing = _work(push_all, lambda code: code.co_filename == chunker_file)
    scanning = _work(scan_all, lambda code: code is scan_all.__code__)
    ratio = pushing / scanning
    assert ratio < 15, f"a chunker push costs {ratio:.1f}x a plain scan of the same text"
