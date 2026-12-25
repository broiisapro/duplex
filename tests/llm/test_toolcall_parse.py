"""``ToolCallParser`` table tests (PRD FR-1.7).

Every case is parsed three ways — whole text, every two-chunk split, and
character by character — because a 4B model's tags regularly split across
tokens. Malformed payloads get one repair attempt and then raise.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import pytest

from duplex.core.types import LLMEvent, TextDelta, ToolCallEvent, ToolCallStarted
from duplex.llm.toolcall_parse import ToolCallParseError, ToolCallParser, parse_tool_calls


def args_json(**arguments: object) -> str:
    return json.dumps(arguments, sort_keys=True, ensure_ascii=False)


def call(index: int, name: str, **arguments: object) -> ToolCallEvent:
    return ToolCallEvent(id=f"call_{index}", name=name, args_json=args_json(**arguments))


def merged(events: Sequence[LLMEvent]) -> list[LLMEvent]:
    """Coalesce adjacent text deltas: chunk boundaries are not part of the contract."""
    merged_events: list[LLMEvent] = []
    for event in events:
        previous = merged_events[-1] if merged_events else None
        if isinstance(event, TextDelta) and isinstance(previous, TextDelta):
            merged_events[-1] = TextDelta(previous.text + event.text)
        else:
            merged_events.append(event)
    return merged_events


CALL_FIND = (
    '<tool_call>{"name": "find_slots", "arguments": '
    '{"service": "initial_assessment", "day": "tuesday"}}</tool_call>'
)
CALL_END = '<tool_call>{"name": "end_call", "arguments": {}}</tool_call>'

CASES: list[tuple[str, str, list[LLMEvent]]] = [
    ("empty_text", "", []),
    ("plain_text", "Hello there.", [TextDelta("Hello there.")]),
    ("whitespace_text", " ", [TextDelta(" ")]),
    (
        "call_only",
        CALL_FIND,
        [call(1, "find_slots", day="tuesday", service="initial_assessment")],
    ),
    (
        "call_with_newlines",
        '<tool_call>\n{"name": "find_slots", "arguments": {"day": "tuesday"}}\n</tool_call>',
        [call(1, "find_slots", day="tuesday")],
    ),
    (
        "text_before_call",
        f"One moment. {CALL_END}",
        [TextDelta("One moment. "), call(1, "end_call")],
    ),
    (
        "text_after_call",
        f"{CALL_END} Goodbye.",
        [call(1, "end_call"), TextDelta(" Goodbye.")],
    ),
    (
        "text_around_call",
        f"Sure. {CALL_END} Bye.",
        [TextDelta("Sure. "), call(1, "end_call"), TextDelta(" Bye.")],
    ),
    (
        "two_adjacent_calls",
        f"{CALL_FIND}{CALL_END}",
        [call(1, "find_slots", day="tuesday", service="initial_assessment"), call(2, "end_call")],
    ),
    (
        "two_calls_newline_between",
        f"{CALL_FIND}\n{CALL_END}",
        [
            call(1, "find_slots", day="tuesday", service="initial_assessment"),
            TextDelta("\n"),
            call(2, "end_call"),
        ],
    ),
    (
        "two_calls_text_between",
        f"{CALL_FIND} And also: {CALL_END}",
        [
            call(1, "find_slots", day="tuesday", service="initial_assessment"),
            TextDelta(" And also: "),
            call(2, "end_call"),
        ],
    ),
    (
        "trailing_comma_object",
        '<tool_call>{"name": "find_slots", "arguments": {"day": "tuesday",}}</tool_call>',
        [call(1, "find_slots", day="tuesday")],
    ),
    (
        "trailing_comma_array",
        '<tool_call>{"name": "find_slots", "arguments": {"days": ["monday", "tuesday",]}}</tool_call>',
        [call(1, "find_slots", days=["monday", "tuesday"])],
    ),
    (
        "single_quotes",
        "<tool_call>{'name': 'find_slots', 'arguments': {'day': 'tuesday'}}</tool_call>",
        [call(1, "find_slots", day="tuesday")],
    ),
    (
        "unclosed_braces",
        '<tool_call>{"name": "find_slots", "arguments": {"day": "tuesday"</tool_call>',
        [call(1, "find_slots", day="tuesday")],
    ),
    (
        "unclosed_string_and_brace",
        '<tool_call>{"name": "find_slots", "arguments": {"day": "tues</tool_call>',
        [call(1, "find_slots", day="tues")],
    ),
    (
        "missing_arguments_defaults_to_empty",
        '<tool_call>{"name": "end_call"}</tool_call>',
        [call(1, "end_call")],
    ),
    (
        "null_arguments_defaults_to_empty",
        '<tool_call>{"name": "end_call", "arguments": null}</tool_call>',
        [call(1, "end_call")],
    ),
    (
        "extra_envelope_fields_ignored",
        '<tool_call>{"id": "abc", "name": "end_call", "arguments": {}}</tool_call>',
        [call(1, "end_call")],
    ),
    (
        "argument_order_is_canonicalised",
        '<tool_call>{"name": "find_slots", "arguments": {"day": "tuesday", "service": "follow_up"}}</tool_call>',
        [call(1, "find_slots", day="tuesday", service="follow_up")],
    ),
    (
        "unicode_is_preserved",
        '<tool_call>{"name": "clinic_faq", "arguments": {"q": "ouvert à midi?"}}</tool_call>',
        [call(1, "clinic_faq", q="ouvert à midi?")],
    ),
    (
        "nested_arguments",
        '<tool_call>{"name": "find_slots", "arguments": {"filters": {"days": ["tue"], "after": "12:00"}}}</tool_call>',
        [call(1, "find_slots", filters={"days": ["tue"], "after": "12:00"})],
    ),
    ("angle_brackets_are_text", "a < b and c > d", [TextDelta("a < b and c > d")]),
    ("near_prefix_is_text", "hello <tool_x end", [TextDelta("hello <tool_x end")]),
    ("stray_close_tag_is_text", "done </tool_call> now", [TextDelta("done </tool_call> now")]),
]


@pytest.mark.parametrize(("name", "text", "expected"), CASES, ids=[case[0] for case in CASES])
def test_whole_text(name: str, text: str, expected: list[LLMEvent]) -> None:
    assert parse_tool_calls(text) == expected


@pytest.mark.parametrize(("name", "text", "expected"), CASES, ids=[case[0] for case in CASES])
def test_any_token_split_yields_the_same_events(
    name: str, text: str, expected: list[LLMEvent]
) -> None:
    for split in range(len(text) + 1):
        parser = ToolCallParser()
        events = [*parser.feed(text[:split]), *parser.feed(text[split:]), *parser.flush()]
        assert merged(events) == expected, f"split at {split}"


@pytest.mark.parametrize(("name", "text", "expected"), CASES, ids=[case[0] for case in CASES])
def test_character_by_character_yields_the_same_events(
    name: str, text: str, expected: list[LLMEvent]
) -> None:
    parser = ToolCallParser()
    events: list[LLMEvent] = []
    for character in text:
        events.extend(parser.feed(character))
    events.extend(parser.flush())
    assert merged(events) == expected


def test_partial_tags_are_never_emitted_as_text() -> None:
    text = f"Hi. {CALL_FIND} Bye."
    parser = ToolCallParser()
    events: list[LLMEvent] = []
    for character in text:
        for event in parser.feed(character):
            if isinstance(event, TextDelta):
                assert "<" not in event.text
                assert "tool_call" not in event.text
            events.append(event)
    events.extend(parser.flush())
    assert merged(events) == [
        TextDelta("Hi. "),
        call(1, "find_slots", day="tuesday", service="initial_assessment"),
        TextDelta(" Bye."),
    ]


def test_truncated_partial_tag_is_dropped_at_flush() -> None:
    assert parse_tool_calls("hello <tool") == [TextDelta("hello ")]
    assert parse_tool_calls("hello <") == [TextDelta("hello ")]
    assert parse_tool_calls("hello </tool") == [TextDelta("hello </tool")]


def test_truncated_block_without_close_tag_is_parsed_at_flush() -> None:
    assert parse_tool_calls('<tool_call>{"name": "end_call", "arguments": {}}') == [
        call(1, "end_call")
    ]


def test_whitespace_only_block_yields_nothing() -> None:
    assert parse_tool_calls("<tool_call>\n</tool_call>") == []
    assert parse_tool_calls("<tool_call>   ") == []
    assert parse_tool_calls("<tool_call>") == []


def test_ids_are_deterministic_and_numbered() -> None:
    events = parse_tool_calls(f"{CALL_END}{CALL_END}{CALL_END}")
    assert [event.id for event in events if isinstance(event, ToolCallEvent)] == [
        "call_1",
        "call_2",
        "call_3",
    ]


def test_first_id_continues_a_session_counter() -> None:
    events = parse_tool_calls(f"{CALL_END}{CALL_END}", first_id=7)
    assert [event.id for event in events if isinstance(event, ToolCallEvent)] == [
        "call_7",
        "call_8",
    ]


def test_next_id_exposes_the_counter() -> None:
    parser = ToolCallParser(first_id=3)
    parser.feed(CALL_END)
    assert parser.next_id == 4
    parser.feed(CALL_END)
    assert parser.next_id == 5


def test_first_id_must_be_positive() -> None:
    with pytest.raises(ValueError, match="first_id"):
        ToolCallParser(first_id=0)


ERROR_PAYLOADS: list[tuple[str, str]] = [
    ("not_json", "hello"),
    ("json_array", "[1, 2]"),
    ("json_string", '"find_slots"'),
    ("missing_name", '{"arguments": {"day": "tuesday"}}'),
    ("empty_name", '{"name": "", "arguments": {}}'),
    ("name_not_string", '{"name": 7, "arguments": {}}'),
    ("arguments_not_object", '{"name": "find_slots", "arguments": "tuesday"}'),
    ("mixed_quotes", "{'name': 'find_slots', 'arguments': {'day': \"tuesday\"}}"),
    ("unquoted_value", '{"name": "find_slots", "arguments": {"day": tuesday}}'),
    ("garbage_after_json", '{"name": "end_call"} trailing'),
]


@pytest.mark.parametrize(
    ("name", "payload"), ERROR_PAYLOADS, ids=[case[0] for case in ERROR_PAYLOADS]
)
def test_malformed_payloads_raise_parse_error(name: str, payload: str) -> None:
    with pytest.raises(ToolCallParseError):
        parse_tool_calls(f"<tool_call>{payload}</tool_call>")


def _feed_split(text: str, split: int) -> list[LLMEvent]:
    parser = ToolCallParser()
    return [*parser.feed(text[:split]), *parser.feed(text[split:]), *parser.flush()]


@pytest.mark.parametrize(
    ("name", "payload"), ERROR_PAYLOADS, ids=[case[0] for case in ERROR_PAYLOADS]
)
def test_malformed_payloads_raise_at_any_split(name: str, payload: str) -> None:
    text = f"<tool_call>{payload}</tool_call>"
    for split in range(len(text) + 1):
        with pytest.raises(ToolCallParseError):
            _feed_split(text, split)


def test_parse_error_carries_the_raw_and_repaired_payload() -> None:
    with pytest.raises(ToolCallParseError) as excinfo:
        parse_tool_calls("<tool_call>not json</tool_call>")
    assert "not json" in excinfo.value.raw
    assert excinfo.value.repaired is not None


def test_parse_error_is_a_value_error() -> None:
    assert issubclass(ToolCallParseError, ValueError)


# -- a call written out as text -----------------------------------------------

NAMES = ("confirm_booking", "find_slots", "end_call")
WRITTEN = 'confirm_booking({"proposal_id": "prop_1"})'


def read(text: str, *, step: int = 0) -> list[LLMEvent]:
    """Parse ``text`` whole, or in pieces of ``step`` characters."""
    parser = ToolCallParser(tool_names=NAMES)
    pieces = [text] if not step else [text[i : i + step] for i in range(0, len(text), step)]
    return [*(event for piece in pieces for event in parser.feed(piece)), *parser.flush()]


def spoken(events: list[LLMEvent]) -> str:
    return "".join(event.text for event in events if isinstance(event, TextDelta))


def called(events: list[LLMEvent]) -> list[tuple[str, str]]:
    return [(event.name, event.args_json) for event in events if isinstance(event, ToolCallEvent)]


@pytest.mark.parametrize("step", [0, 1, 3, 7])
@pytest.mark.parametrize(
    ("text", "speech", "calls"),
    [
        (WRITTEN, "", [("confirm_booking", '{"proposal_id": "prop_1"}')]),
        (f"Sure. {WRITTEN}", "Sure. ", [("confirm_booking", '{"proposal_id": "prop_1"}')]),
        ("end_call()", "", [("end_call", "{}")]),
        ("end_call( {} )", "", [("end_call", "{}")]),
        (
            'find_slots({"service": "a (b)", "day": "friday",})',
            "",
            [("find_slots", '{"day": "friday", "service": "a (b)"}')],
        ),
        (
            f"{WRITTEN}\nend_call({{}})",
            "\n",
            [("confirm_booking", '{"proposal_id": "prop_1"}'), ("end_call", "{}")],
        ),
        # Without the round brackets.
        ("end_call{}", "", [("end_call", "{}")]),
        ("Take care. end_call {}", "Take care. ", [("end_call", "{}")]),
        (
            'find_slots{"service": "a }", "day": "friday"} One moment.',
            " One moment.",
            [("find_slots", '{"day": "friday", "service": "a }"}')],
        ),
        ('find_slots{"day": "friday"', "", [("find_slots", '{"day": "friday"}')]),
        # The generation stopped before the closing bracket.
        (WRITTEN[:-2], "", [("confirm_booking", '{"proposal_id": "prop_1"}')]),
    ],
)
def test_a_written_call_is_made_and_never_spoken(
    text: str, speech: str, calls: list[tuple[str, str]], step: int
) -> None:
    events = read(text, step=step)
    assert spoken(events) == speech
    assert called(events) == calls


@pytest.mark.parametrize("step", [0, 1, 3])
@pytest.mark.parametrize(
    "text",
    [
        "Could you confirm",
        "Shall I find another time? Friday (the sixth) is free.",
        "I can confirm it (or not) at the end",
        "The code word is preconfirm_booking(1).",
        "e",
    ],
)
def test_ordinary_speech_is_left_alone(text: str, step: int) -> None:
    events = read(text, step=step)
    assert spoken(events) == text
    assert called(events) == []


def test_an_unreadable_written_call_is_an_error_and_not_speech() -> None:
    parser = ToolCallParser(tool_names=NAMES)
    with pytest.raises(ToolCallParseError):
        parser.feed("confirm_booking(the first one)")


def test_a_tagged_call_still_works_next_to_a_written_one() -> None:
    events = read(f'<tool_call>{{"name": "end_call", "arguments": {{}}}}</tool_call>{WRITTEN}')
    assert [name for name, _ in called(events)] == ["end_call", "confirm_booking"]
    assert [event.id for event in events if isinstance(event, ToolCallEvent)] == [
        "call_1",
        "call_2",
    ]
    assert spoken(events) == ""


TAGGED = '<tool_call>\n{"name": "find_slots", "arguments": {"day": "friday"}}\n</tool_call>'


@pytest.mark.parametrize("step", [0, 1, 3, 7])
@pytest.mark.parametrize("text", [TAGGED, 'find_slots({"day": "friday"})', 'find_slots{"day": 1}'])
def test_a_call_is_announced_once_and_before_it_is_complete(text: str, step: int) -> None:
    parser = ToolCallParser(tool_names=NAMES, announce=True)
    pieces = [text[i : i + step] for i in range(0, len(text), step)] if step else [text]
    told = [parser.feed(piece) for piece in pieces]
    events = [event for some in told for event in some]
    assert events[0] == ToolCallStarted("find_slots")
    assert [type(event) for event in events[1:]] == [ToolCallEvent]
    if step:
        at = next(i for i, some in enumerate(told) if some)
        assert "friday" not in "".join(pieces[: at + 1])


def test_every_call_of_an_answer_is_announced() -> None:
    parser = ToolCallParser(tool_names=NAMES, announce=True)
    events = parser.feed(f"{TAGGED}{TAGGED}")
    assert [type(event) for event in events] == [ToolCallStarted, ToolCallEvent] * 2


@pytest.mark.parametrize(
    "text",
    [
        '<tool_call>{"name": "find_',  # not complete yet
        '<tool_call>{"name": "make_coffee", "arguments": {',  # no such tool
        '<tool_call>{"arguments": {"name": "find_slots"',  # an argument
        "Shall I find another time?",
    ],
)
def test_only_a_whole_name_of_an_offered_tool_is_announced(text: str) -> None:
    events = ToolCallParser(tool_names=NAMES, announce=True).feed(text)
    assert not [event for event in events if isinstance(event, ToolCallStarted)]


def test_without_tool_names_text_stays_text() -> None:
    assert spoken(parse_tool_calls(WRITTEN)) == WRITTEN


def test_the_end_of_a_longer_word_is_not_a_tool_name() -> None:
    parser = ToolCallParser(tool_names=NAMES)
    events = [*parser.feed("The word is pre"), *parser.feed("confirm_booking(1)."), *parser.flush()]
    assert spoken(events) == "The word is preconfirm_booking(1)."
    assert called(events) == []


@pytest.mark.parametrize("step", [0, 1, 5])
@pytest.mark.parametrize(
    ("text", "speech"),
    [("end_call", ""), ("I'll check that for you.\nfind_slots\n", "I'll check that for you.\n")],
)
def test_a_tool_name_alone_at_the_end_is_a_call(text: str, speech: str, step: int) -> None:
    events = read(text, step=step)
    assert spoken(events) == speech
    assert called(events) == [(text.split()[-1], "{}")]


def test_one_word_that_starts_like_a_tool_name_is_speech() -> None:
    assert spoken(read("The end")) == "The end"
    assert called(read("The end")) == []
