"""In-memory store for the Harbourview Physio mock clinic (fictional clinic).

No persistence: the store holds one generated :class:`~clinic.models.ClinicData`
and is rebuilt from :func:`clinic.seed.generate` on construction and on
``reset``. Every method takes the store's re-entrant lock because FastAPI may
call the store from concurrent request handlers; the methods themselves never
await, so a lock section is atomic on the event loop and across threads.

Availability is derived, not stored on the shared slot objects: a slot is
booked when ``_active_booking_by_slot`` maps it to a booking with status
``booked``. Cancelling removes that mapping, which frees the slot again.
Rescheduling is modelled as a cancellation followed by a new booking.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import date, datetime

from clinic.errors import not_found
from clinic.models import (
    CLINIC_TZ,
    Booking,
    ClinicData,
    ClinicState,
    ClinicStateCounts,
    Practitioner,
    Proposal,
    Service,
    Slot,
    SlotAvailability,
)
from clinic.seed import DEFAULT_SEED, generate, resolve_today

#: How "now" is read for proposal expiry (injectable for tests).
Clock = Callable[[], datetime]


def _default_clock() -> datetime:
    """The real current time, aware, in the clinic timezone."""
    return datetime.now(CLINIC_TZ)


class ClinicStore:
    """Concurrency-safe in-memory clinic data and booking state."""

    def __init__(
        self,
        seed: int = DEFAULT_SEED,
        today: date | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._clock: Clock = clock if clock is not None else _default_clock
        self._seed = seed
        self._today = resolve_today() if today is None else today
        self._data = generate(seed, self._today)
        self._load(self._data)

    # -- construction helpers ------------------------------------------------

    def _load(self, data: ClinicData) -> None:
        """Index generated data and clear all derived booking state."""
        self._data = data
        self._services_by_id = {service.id: service for service in data.services}
        self._practitioners_by_id = {
            practitioner.id: practitioner for practitioner in data.practitioners
        }
        self._slots_by_id = {slot.id: slot for slot in data.slots}
        self._bookings_by_id: dict[str, Booking] = {
            booking.booking_id: booking for booking in data.bookings
        }
        self._active_booking_by_slot: dict[str, str] = {
            booking.slot_id: booking.booking_id for booking in data.bookings
        }
        self._proposals: dict[str, Proposal] = {}
        self._proposal_results: dict[str, str] = {}

    # -- clock ---------------------------------------------------------------

    def now(self) -> datetime:
        """The store's current time (the injected clock in tests)."""
        return self._clock()

    # -- properties ----------------------------------------------------------

    @property
    def seed(self) -> int:
        """The seed of the currently loaded data."""
        return self._seed

    @property
    def today(self) -> date:
        """The first day of the currently loaded 14-day window."""
        return self._today

    # -- lookups -------------------------------------------------------------

    def get_service(self, service_id: str) -> Service:
        """Return the service or raise ``unknown_service`` (404)."""
        service = self._services_by_id.get(service_id)
        if service is None:
            raise not_found("unknown_service", f"no service with id {service_id!r}")
        return service

    def get_practitioner(self, practitioner_id: str) -> Practitioner:
        """Return the practitioner or raise ``unknown_practitioner`` (404)."""
        practitioner = self._practitioners_by_id.get(practitioner_id)
        if practitioner is None:
            raise not_found("unknown_practitioner", f"no practitioner with id {practitioner_id!r}")
        return practitioner

    def get_slot(self, slot_id: str) -> Slot:
        """Return the slot or raise ``unknown_slot`` (404)."""
        slot = self._slots_by_id.get(slot_id)
        if slot is None:
            raise not_found("unknown_slot", f"no slot with id {slot_id!r}")
        return slot

    def get_booking(self, booking_id: str) -> Booking:
        """Return the booking (booked or cancelled) or raise ``unknown_booking`` (404)."""
        booking = self._bookings_by_id.get(booking_id)
        if booking is None:
            raise not_found("unknown_booking", f"no booking with id {booking_id!r}")
        return booking

    def is_slot_free(self, slot_id: str) -> bool:
        """True when no active booking holds ``slot_id``."""
        with self._lock:
            return slot_id not in self._active_booking_by_slot

    # -- collections ---------------------------------------------------------

    def services(self) -> list[Service]:
        """Every service, in the generator's fixed order."""
        with self._lock:
            return list(self._data.services)

    def practitioners(self) -> list[Practitioner]:
        """Every practitioner, in the generator's fixed order."""
        with self._lock:
            return list(self._data.practitioners)

    def find_slots(
        self,
        *,
        service_id: str | None = None,
        practitioner_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        free_only: bool = True,
        limit: int | None = None,
    ) -> list[Slot]:
        """Filter slots by service, practitioner and start-time window.

        ``start``/``end`` filter on the slot's start instant (inclusive), so a
        caller passing an end-of-day instant sees every slot that day. Results
        keep the generator's sort order (start, then practitioner id).
        """
        with self._lock:
            slots = []
            for slot in self._data.slots:
                if free_only and slot.id in self._active_booking_by_slot:
                    continue
                if service_id is not None and service_id not in slot.service_ids:
                    continue
                if practitioner_id is not None and slot.practitioner_id != practitioner_id:
                    continue
                if start is not None and slot.start < start:
                    continue
                if end is not None and slot.start > end:
                    continue
                slots.append(slot)
                if limit is not None and len(slots) >= limit:
                    break
            return slots

    def list_bookings(self, *, active_only: bool = False) -> list[Booking]:
        """All bookings (insertion order), or only ``booked`` ones."""
        with self._lock:
            bookings = list(self._bookings_by_id.values())
            if active_only:
                bookings = [booking for booking in bookings if booking.status == "booked"]
            return bookings

    # -- state ---------------------------------------------------------------

    def snapshot(self) -> ClinicState:
        """The full admin-visible state, including per-slot availability."""
        with self._lock:
            slots = [
                SlotAvailability(
                    **slot.model_dump(),
                    status="booked" if slot.id in self._active_booking_by_slot else "free",
                )
                for slot in self._data.slots
            ]
            bookings = list(self._bookings_by_id.values())
            return ClinicState(
                seed=self._seed,
                today=self._today,
                services=list(self._data.services),
                practitioners=list(self._data.practitioners),
                slots=slots,
                bookings=bookings,
                counts=ClinicStateCounts(
                    services=len(self._data.services),
                    practitioners=len(self._data.practitioners),
                    slots=len(slots),
                    free_slots=sum(1 for slot in slots if slot.status == "free"),
                    bookings=len(bookings),
                    active_bookings=sum(1 for booking in bookings if booking.status == "booked"),
                ),
            )

    def reset(self, seed: int | None = None, today: date | None = None) -> ClinicState:
        """Rebuild the clinic from the seed generator and clear all state.

        ``None`` keeps the current value; passing either regenerates the data,
        drops every pending or confirmed proposal and returns the fresh
        snapshot.
        """
        with self._lock:
            self._seed = self._seed if seed is None else seed
            self._today = self._today if today is None else today
            self._load(generate(self._seed, self._today))
            return self.snapshot()
