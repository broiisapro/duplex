"""PII masking: the table, the attribute walker and the PRD export test.

The table pins the exact output for every phone, email and caller-name shape
the agent can see.  The final test is the PRD FR-1.18 acceptance check: a
session's spans exported through the real ``setup_tracing`` path contain no
10-digit sequence in any attribute or span event.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from duplex.core.config import Settings
from duplex.telemetry.otel import setup_tracing
from duplex.telemetry.pii import MASKED_EMAIL, MASKED_NAME, mask_attrs, mask_phone, mask_text

PHONE_CASES: list[tuple[str, str]] = [
    ("604-555-0142", "***-***-0142"),
    ("604.555.0142", "***-***-0142"),
    ("604 555 0142", "***-***-0142"),
    ("(604) 555-0142", "***-***-0142"),
    ("(604)555-0142", "***-***-0142"),
    ("+1 604 555 0142", "***-***-0142"),
    ("+1-604-555-0142", "***-***-0142"),
    ("+1 (604) 555-0142", "***-***-0142"),
    ("1-604-555-0142", "***-***-0142"),
    ("16045550142", "***-***-0142"),
    ("6045550142", "***-***-0142"),
    ("+1 555 010 0134", "***-***-0134"),
    ("(250) 555 0100", "***-***-0100"),
    ("778.555.0199", "***-***-0199"),
    ("call 604-555-0142 now", "call ***-***-0142 now"),
    ("tel:+16045550142", "tel:***-***-0142"),
    ("phone: (604) 555-0142.", "phone: ***-***-0142."),
    ('{"phone": "604-555-0142"}', '{"phone": "***-***-0142"}'),
    ("604-555-0142 ext 12", "***-***-0142 ext 12"),
]

NON_PHONE_CASES: list[str] = [
    "the appointment is at 2:00 pm",
    "Tuesday 2026-11-02 at 14:00",
    "slot-tue-1400-dana",
    "the price is $85.00",
    "555-0142 is a local number without an area code",
    "booking bk_01HZZ8F2A1",
]

EMAIL_CASES: list[tuple[str, str]] = [
    ("jane.doe@example.com", MASKED_EMAIL),
    ("Email jane+clinic@mail.example.co.uk please", f"Email {MASKED_EMAIL} please"),
    ("no-reply@harbourview.physio", MASKED_EMAIL),
    ("JANE@EXAMPLE.COM", MASKED_EMAIL),
    ("mailto:jane@example.com", f"mailto:{MASKED_EMAIL}"),
    ("jane@example.com and bob@example.org", f"{MASKED_EMAIL} and {MASKED_EMAIL}"),
]

NAME_CASES: list[tuple[str, str]] = [
    ("caller_name=Jane Doe", "caller_name=[name]"),
    ("caller_name: Jane Doe", "caller_name: [name]"),
    ('caller_name="Jane Doe"', 'caller_name="[name]"'),
    ("caller_name='Jane Doe'", "caller_name='[name]'"),
    (
        '{"caller_name": "Jane Doe", "phone": "604-555-0142"}',
        '{"caller_name": "[name]", "phone": "***-***-0142"}',
    ),
    (
        "propose_booking(service=initial_assessment, caller_name=Jane Doe, phone=604-555-0142)",
        "propose_booking(service=initial_assessment, caller_name=[name], phone=***-***-0142)",
    ),
    (
        "caller_name: Jane Doe, phone: 604-555-0142",
        "caller_name: [name], phone: ***-***-0142",
    ),
]


@pytest.mark.parametrize(("raw", "masked"), PHONE_CASES)
def test_phone_numbers_are_masked_keeping_last_four(raw: str, masked: str) -> None:
    assert mask_text(raw) == masked


@pytest.mark.parametrize("raw", NON_PHONE_CASES)
def test_text_that_is_not_pii_is_untouched(raw: str) -> None:
    assert mask_text(raw) == raw


@pytest.mark.parametrize(("raw", "masked"), EMAIL_CASES)
def test_email_addresses_are_masked(raw: str, masked: str) -> None:
    assert mask_text(raw) == masked


@pytest.mark.parametrize(("raw", "masked"), NAME_CASES)
def test_caller_names_are_masked(raw: str, masked: str) -> None:
    assert mask_text(raw) == masked


def test_mask_phone_keeps_at_most_four_digits() -> None:
    assert mask_phone("+1 (604) 555-0142") == "***-***-0142"
    assert mask_phone("42") == "***-***-****"
    assert mask_phone("") == "***-***-****"


@pytest.mark.parametrize(
    "raw",
    [
        "604-555-0142",
        "jane.doe@example.com",
        "caller_name=Jane Doe",
        '"caller_name": "Jane Doe", phone 604.555.0142',
    ],
)
def test_masking_is_idempotent(raw: str) -> None:
    once = mask_text(raw)
    assert mask_text(once) == once


def test_mask_attrs_masks_values_and_returns_a_copy() -> None:
    attributes: dict[str, Any] = {
        "session_id": "s-0001",
        "turn_id": 3,
        "caller_name": "Jane Doe",
        "args.caller_name": "Jane Doe",
        "args": {"phone": "604-555-0142", "email": "jane@example.com"},
        "args_json": '{"phone": "604-555-0142"}',
        "phones": ["604-555-0142", "unrelated"],
        "ok": True,
        "none": None,
        "nested": [{"contact": {"email": "jane@example.com"}}],
    }
    before = json.dumps(attributes, sort_keys=True)

    masked = mask_attrs(attributes)

    assert json.dumps(attributes, sort_keys=True) == before
    assert masked["session_id"] == "s-0001"
    assert masked["turn_id"] == 3
    assert masked["caller_name"] == MASKED_NAME
    assert masked["args.caller_name"] == MASKED_NAME
    assert masked["args"] == {"phone": "***-***-0142", "email": MASKED_EMAIL}
    assert masked["args_json"] == '{"phone": "***-***-0142"}'
    assert masked["phones"] == ["***-***-0142", "unrelated"]
    assert masked["ok"] is True
    assert masked["none"] is None
    assert masked["nested"] == [{"contact": {"email": MASKED_EMAIL}}]


def test_mask_attrs_leaves_non_caller_name_keys_alone() -> None:
    masked = mask_attrs({"name": "Jane Doe", "summary": "initial assessment booked"})
    assert masked["name"] == "Jane Doe"
    assert masked["summary"] == "initial assessment booked"


def test_mask_attrs_accepts_none() -> None:
    assert mask_attrs(None) == {}


def _span_text(span: Any) -> str:
    """Every string the session put on a span: its name, attributes and events.

    Resource attributes are excluded: they are produced by the SDK
    (``service.instance.id`` is a UUID that can contain a ten-digit run) and
    never carry caller data.
    """
    parts: list[str] = [span.name, json.dumps(span.attributes, default=str)]
    for event in span.events:
        parts.append(event.name)
        parts.append(json.dumps(event.attributes, default=str))
    return "\n".join(parts)


async def test_session_spans_exported_through_setup_contain_no_phone_or_name() -> None:
    """PRD FR-1.18: nothing exported from a tool-using session carries caller PII."""
    settings = Settings(port_base=17_000)
    handle = setup_tracing(settings, exporter="memory")
    tracer = handle.tracer()

    raw_phone = "+1 (604) 555-0142"
    raw_name = "Jane Doe"
    raw_email = "jane.doe@example.com"

    # A miniature session: one completed turn with two tool calls.  This is the
    # same masking boundary TurnTrace uses (attributes go through mask_attrs).
    with tracer.start_as_current_span(
        "turn",
        attributes=mask_attrs({"session_id": "s-0042", "turn_id": 1, "caller_name": raw_name}),
    ) as root:
        root.add_event(
            "tool.call",
            mask_attrs(
                {
                    "call_id": "call-1",
                    "name": "propose_booking",
                    "args": json.dumps(
                        {"caller_name": raw_name, "phone": raw_phone, "email": raw_email}
                    ),
                }
            ),
        )
        with tracer.start_as_current_span(
            "tool.call",
            attributes=mask_attrs(
                {
                    "call_id": "call-1",
                    "name": "propose_booking",
                    "args_masked": json.dumps(
                        {"caller_name": raw_name, "phone": raw_phone, "email": raw_email}
                    ),
                }
            ),
        ):
            pass
        with tracer.start_as_current_span(
            "asr.final",
            attributes=mask_attrs({"transcript": f"call me on {raw_phone} or {raw_email}"}),
        ):
            pass

    handle.shutdown()
    spans = handle.memory_exporter.get_finished_spans()
    assert {span.name for span in spans} == {"turn", "tool.call", "asr.final"}

    exported = "\n".join(_span_text(span) for span in spans)
    assert not re.search(r"\d{10,}", exported), exported
    assert raw_phone not in exported
    assert raw_name not in exported
    assert raw_email not in exported
    assert not re.search(r"\d{3}[-. ]\d{3}[-. ]\d{4}", exported), exported
    assert "***-***-0142" in exported
    assert MASKED_NAME in exported
    assert MASKED_EMAIL in exported
