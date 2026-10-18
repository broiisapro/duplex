"""Read-back summaries: stable format, exact example, time/article edge cases."""

from __future__ import annotations

from datetime import datetime

from clinic.models import CLINIC_TZ, Booking, Practitioner, Service, Slot
from clinic.summary import (
    format_cancellation_summary,
    format_day,
    format_summary,
    format_time,
    with_article,
)

SERVICE = Service(
    id="initial_assessment",
    name="Initial Assessment",
    duration_min=60,
    price_cents=14500,
    description="A one-hour first visit.",
)
PRACTITIONER = Practitioner(
    id="dana_whitfield",
    name="Dana Whitfield",
    title="Physiotherapist",
    service_ids=("initial_assessment",),
)
SLOT = Slot(
    id="slot_dana_whitfield_20261020_1400",
    practitioner_id="dana_whitfield",
    service_ids=("initial_assessment",),
    start=datetime(2026, 10, 20, 14, 0, tzinfo=CLINIC_TZ),
    end=datetime(2026, 10, 20, 15, 0, tzinfo=CLINIC_TZ),
)


def test_summary_matches_the_contract_example() -> None:
    assert (
        format_summary(SERVICE, PRACTITIONER, SLOT)
        == "an Initial Assessment with Dana Whitfield on Tuesday, October 20 at 2:00 PM"
    )


def test_summary_always_contains_service_practitioner_day_and_time() -> None:
    summary = format_summary(SERVICE, PRACTITIONER, SLOT)
    assert SERVICE.name in summary
    assert PRACTITIONER.name in summary
    assert "Tuesday" in summary
    assert "October 20" in summary
    assert "2:00 PM" in summary


def test_cancellation_summary_matches_the_same_fields() -> None:
    booking = Booking(
        booking_id="bk_1234",
        slot=SLOT,
        service=SERVICE,
        practitioner=PRACTITIONER,
        status="booked",
        created_at=datetime(2026, 10, 19, 8, 30, tzinfo=CLINIC_TZ),
    )
    assert (
        format_cancellation_summary(booking) == "cancel the Initial Assessment with Dana Whitfield "
        "on Tuesday, October 20 at 2:00 PM"
    )


def test_article_follows_the_first_letter() -> None:
    assert with_article("Initial Assessment") == "an Initial Assessment"
    assert with_article("Acupuncture") == "an Acupuncture"
    assert with_article("Follow-up Treatment") == "a Follow-up Treatment"
    assert with_article("Sports Massage") == "a Sports Massage"


def test_time_formatting_edge_cases() -> None:
    def moment(hour: int, minute: int) -> datetime:
        return datetime(2026, 10, 20, hour, minute, tzinfo=CLINIC_TZ)

    assert format_time(moment(9, 5)) == "9:05 AM"
    assert format_time(moment(12, 0)) == "12:00 PM"
    assert format_time(moment(0, 30)) == "12:30 AM"
    assert format_time(moment(17, 45)) == "5:45 PM"


def test_day_formatting_has_no_year() -> None:
    day = datetime(2026, 10, 20, 14, 0, tzinfo=CLINIC_TZ)
    assert format_day(day) == "Tuesday, October 20"
