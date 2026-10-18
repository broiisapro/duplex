"""The seed generator is deterministic and produces a coherent calendar.

Harbourview Physio is a fictional demo clinic; the generator invents every
service, practitioner, slot and pre-booking from ``(seed, today)`` alone.
"""

from __future__ import annotations

import hashlib
import itertools
from datetime import date, time, timedelta

import pytest

from clinic.models import CLINIC_TZ, ClinicData, Slot
from clinic.seed import (
    DAYS,
    DEFAULT_SEED,
    PRACTITIONERS,
    PREBOOK_PROBABILITY,
    SERVICES,
    generate,
    resolve_today,
)

REQUIRED_SERVICES = {
    "initial_assessment",
    "follow_up",
    "sports_massage",
    "vestibular_assessment",
    "acupuncture",
}


def _booked_slot_ids(data: ClinicData) -> set[str]:
    return {booking.slot.id for booking in data.bookings if booking.status == "booked"}


def test_services_include_the_required_five_with_canadian_prices() -> None:
    by_id = {service.id: service for service in SERVICES}
    assert set(by_id) >= REQUIRED_SERVICES
    for service in SERVICES:
        assert service.name
        assert service.description
        assert service.duration_min > 0
        assert 5000 <= service.price_cents <= 30000, "prices look like a Canadian clinic"


def test_four_practitioners_offer_known_services_only() -> None:
    service_ids = {service.id for service in SERVICES}
    assert len(PRACTITIONERS) == 4
    assert len({practitioner.id for practitioner in PRACTITIONERS}) == 4
    for practitioner in PRACTITIONERS:
        assert practitioner.name
        assert practitioner.title
        assert set(practitioner.service_ids) <= service_ids
    covered = {
        service_id for practitioner in PRACTITIONERS for service_id in practitioner.service_ids
    }
    assert covered == service_ids, "every service is offered by at least one practitioner"


def test_same_seed_and_today_are_byte_identical() -> None:
    first = generate(DEFAULT_SEED, date(2026, 10, 19))
    second = generate(DEFAULT_SEED, date(2026, 10, 19))
    first_json = first.model_dump_json()
    second_json = second.model_dump_json()
    assert first_json == second_json
    first_hash = hashlib.sha256(first_json.encode()).hexdigest()
    second_hash = hashlib.sha256(second_json.encode()).hexdigest()
    assert first_hash == second_hash


def test_different_seed_changes_the_calendar() -> None:
    first = generate(1234, date(2026, 10, 19))
    other = generate(4321, date(2026, 10, 19))
    assert first.model_dump_json() != other.model_dump_json()


def test_different_today_shifts_the_window() -> None:
    first = generate(1234, date(2026, 10, 19))
    other = generate(1234, date(2026, 10, 20))
    assert first.model_dump_json() != other.model_dump_json()
    assert {slot.start.date() for slot in other.slots} != {
        slot.start.date() for slot in first.slots
    }


def test_window_is_fourteen_days_starting_today() -> None:
    today = date(2026, 10, 19)
    data = generate(DEFAULT_SEED, today)
    days = {slot.start.date() for slot in data.slots}
    assert min(days) == today
    assert max(days) < today + timedelta(days=DAYS)
    assert data.today == today


def test_no_slots_on_sunday_or_outside_clinic_hours() -> None:
    data = generate(DEFAULT_SEED, date(2026, 10, 19))
    weekday_windows = ((time(8, 0), time(12, 0)), (time(13, 0), time(18, 0)))
    saturday_windows = ((time(9, 0), time(13, 0)),)
    for slot in data.slots:
        local_start = slot.start.astimezone(CLINIC_TZ)
        assert local_start.weekday() != 6, "closed on Sundays"
        windows = saturday_windows if local_start.weekday() == 5 else weekday_windows
        start = local_start.time()
        end = slot.end.astimezone(CLINIC_TZ).time()
        assert any(
            window_open <= start and end <= window_close for window_open, window_close in windows
        ), (
            slot.id,
            start,
            end,
        )


def test_every_slot_service_is_offered_by_its_practitioner() -> None:
    data = generate(DEFAULT_SEED, date(2026, 10, 19))
    by_id = {practitioner.id: practitioner for practitioner in data.practitioners}
    for slot in data.slots:
        practitioner = by_id[slot.practitioner_id]
        assert set(slot.service_ids) <= set(practitioner.service_ids)
        assert len(slot.service_ids) == 1


def test_slots_of_one_practitioner_never_overlap() -> None:
    data = generate(DEFAULT_SEED, date(2026, 10, 19))
    by_practitioner: dict[str, list[Slot]] = {}
    for slot in data.slots:
        by_practitioner.setdefault(slot.practitioner_id, []).append(slot)
    for practitioner_id, slots in by_practitioner.items():
        ordered = sorted(slots, key=lambda slot: slot.start)
        for previous, current in itertools.pairwise(ordered):
            assert previous.end <= current.start, (practitioner_id, previous.id, current.id)


def test_slot_ids_are_unique_and_datetimes_are_toronto_aware() -> None:
    data = generate(DEFAULT_SEED, date(2026, 10, 19))
    ids = [slot.id for slot in data.slots]
    assert len(ids) == len(set(ids))
    for slot in data.slots:
        assert slot.start.tzinfo is not None
        assert slot.end.tzinfo is not None
        assert slot.start.utcoffset() == slot.start.astimezone(CLINIC_TZ).utcoffset()
        assert slot.start < slot.end


def test_every_service_has_a_free_slot_on_every_open_day() -> None:
    today = date(2026, 10, 19)
    data = generate(DEFAULT_SEED, today)
    booked = _booked_slot_ids(data)
    for offset in range(DAYS):
        day = today + timedelta(days=offset)
        if day.weekday() == 6:
            continue
        for service in data.services:
            free = [
                slot
                for slot in data.slots
                if slot.start.date() == day
                and service.id in slot.service_ids
                and slot.id not in booked
            ]
            assert free, f"no free {service.id} slot on {day}"


def test_prebooked_slots_look_real_but_leave_room() -> None:
    data = generate(DEFAULT_SEED, date(2026, 10, 19))
    booked = _booked_slot_ids(data)
    assert 0 < len(data.bookings) < len(data.slots)
    assert len(booked) == len(data.bookings)
    assert 0.1 < len(booked) / len(data.slots) < 0.5, "roughly a third pre-booked"
    slot_ids = {slot.id for slot in data.slots}
    for booking in data.bookings:
        assert booking.booking_id.startswith("bk_seed_")
        assert booking.status == "booked"
        assert booking.slot.id in slot_ids
        assert booking.service.id in booking.slot.service_ids
        assert booking.practitioner.id == booking.slot.practitioner_id


def test_bookings_json_is_deterministic_too() -> None:
    first = generate(7, date(2027, 1, 4))
    second = generate(7, date(2027, 1, 4))
    assert first.bookings == second.bookings
    assert len(first.bookings) > 0


def test_resolve_today_reads_clinic_today(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLINIC_TODAY", "2026-12-24")
    assert resolve_today() == date(2026, 12, 24)


def test_resolve_today_rejects_unparseable_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLINIC_TODAY", "not-a-date")
    with pytest.raises(ValueError, match="CLINIC_TODAY"):
        resolve_today()


def test_resolve_today_without_env_is_a_real_date() -> None:
    resolved = resolve_today({})
    assert isinstance(resolved, date)


def test_generate_uses_resolved_today_when_omitted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLINIC_TODAY", "2026-11-02")
    data = generate(3)
    assert data.today == date(2026, 11, 2)
    assert min(slot.start for slot in data.slots).date() == date(2026, 11, 2)


def test_prebook_probability_is_a_documented_constant() -> None:
    assert 0 < PREBOOK_PROBABILITY < 1
