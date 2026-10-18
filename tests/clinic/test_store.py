"""The store indexes generated data and derives slot availability."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta

import pytest

from clinic.errors import ClinicError
from clinic.models import CLINIC_TZ
from clinic.seed import DEFAULT_SEED
from clinic.store import ClinicStore

TODAY = date(2026, 10, 19)


@pytest.fixture
def store() -> ClinicStore:
    return ClinicStore(seed=DEFAULT_SEED, today=TODAY)


def test_services_and_practitioners_are_listed(store: ClinicStore) -> None:
    assert [service.id for service in store.services()][:2] == [
        "initial_assessment",
        "follow_up",
    ]
    assert len(store.practitioners()) == 4


def test_find_slots_filters_by_service(store: ClinicStore) -> None:
    slots = store.find_slots(service_id="acupuncture")
    assert slots
    assert all("acupuncture" in slot.service_ids for slot in slots)
    assert [slot.start for slot in slots] == sorted(slot.start for slot in slots)


def test_find_slots_filters_by_practitioner_and_window(store: ClinicStore) -> None:
    slots = store.find_slots(practitioner_id="dana_whitfield")
    assert slots
    assert all(slot.practitioner_id == "dana_whitfield" for slot in slots)
    first_day = slots[0].start.date()
    window = [slot for slot in slots if slot.start.date() == first_day]
    narrowed = store.find_slots(
        practitioner_id="dana_whitfield", start=window[0].start, end=window[-1].start
    )
    assert narrowed == window


def test_find_slots_free_only_skips_prebooked_slots(store: ClinicStore) -> None:
    everything = store.find_slots(free_only=False)
    free = store.find_slots()
    booked = [slot for slot in everything if not store.is_slot_free(slot.id)]
    assert booked, "the seed pre-books some slots"
    assert len(free) == len(everything) - len(booked)
    assert {slot.id for slot in free}.isdisjoint({slot.id for slot in booked})


def test_find_slots_honours_the_limit(store: ClinicStore) -> None:
    assert len(store.find_slots(limit=7)) == 7


def test_unknown_ids_raise_typed_errors(store: ClinicStore) -> None:
    for call, code in (
        (lambda: store.get_service("nope"), "unknown_service"),
        (lambda: store.get_practitioner("nope"), "unknown_practitioner"),
        (lambda: store.get_slot("nope"), "unknown_slot"),
        (lambda: store.get_booking("nope"), "unknown_booking"),
    ):
        with pytest.raises(ClinicError) as info:
            call()
        assert info.value.code == code
        assert info.value.status_code == 404


def test_seeded_bookings_are_retrievable(store: ClinicStore) -> None:
    bookings = store.list_bookings()
    assert bookings
    booking = store.get_booking(bookings[0].booking_id)
    assert booking.status == "booked"
    assert booking.slot.id in {slot.id for slot in store.find_slots(free_only=False)}


def test_snapshot_reports_consistent_counts(store: ClinicStore) -> None:
    state = store.snapshot()
    assert state.seed == DEFAULT_SEED
    assert state.today == TODAY
    assert state.counts.services == len(state.services)
    assert state.counts.practitioners == len(state.practitioners)
    assert state.counts.slots == len(state.slots)
    assert state.counts.free_slots == sum(1 for slot in state.slots if slot.status == "free")
    assert state.counts.bookings == len(state.bookings)
    assert state.counts.active_bookings == sum(
        1 for booking in state.bookings if booking.status == "booked"
    )
    assert state.counts.free_slots + state.counts.active_bookings == state.counts.slots


def test_snapshot_slot_status_matches_store(store: ClinicStore) -> None:
    for slot in store.snapshot().slots:
        assert (slot.status == "free") is store.is_slot_free(slot.id)


def test_reset_keeps_current_values_when_omitted(store: ClinicStore) -> None:
    before = store.snapshot()
    after = store.reset()
    assert after.seed == before.seed
    assert after.today == before.today
    assert [slot.status for slot in after.slots] == [slot.status for slot in before.slots]
    assert len(after.bookings) == len(before.bookings)


def test_reset_with_new_values_regenerates_everything(store: ClinicStore) -> None:
    state = store.reset(seed=99, today=date(2027, 1, 4))
    assert state.seed == 99
    assert state.today == date(2027, 1, 4)
    assert store.seed == 99
    assert store.today == date(2027, 1, 4)
    assert {slot.start.date() for slot in state.slots} >= {date(2027, 1, 4)}


def test_store_clock_is_injected() -> None:
    times = [datetime(2026, 10, 19, 8, 30, tzinfo=CLINIC_TZ)]

    def clock() -> datetime:
        return times[0]

    typed_clock: Callable[[], datetime] = clock
    store = ClinicStore(seed=DEFAULT_SEED, today=TODAY, clock=typed_clock)
    assert store.now() == times[0]
    times[0] = times[0] + timedelta(minutes=5)
    assert store.now() == times[0]
