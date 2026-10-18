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

Booking and cancellation follow the propose/confirm protocol: propose creates
an expiring :class:`~clinic.models.Proposal` with the read-back summary the
agent must speak; confirm creates exactly one booking (or cancellation) even
when the same proposal is confirmed many times concurrently. Confirmed
proposals are remembered forever, so a repeated confirm is idempotent and
returns the same ``booking_id``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import date, datetime, timedelta
from uuid import uuid4

from clinic.errors import conflict, gone, not_found, unprocessable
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
from clinic.summary import format_cancellation_summary, format_summary

#: How "now" is read for proposal expiry (injectable for tests).
Clock = Callable[[], datetime]

#: How long a proposal stays confirmable.
PROPOSAL_TTL = timedelta(minutes=5)


def _default_clock() -> datetime:
    """The real current time, aware, in the clinic timezone."""
    return datetime.now(CLINIC_TZ)


def _new_id(prefix: str) -> str:
    """A fresh opaque id, e.g. ``prop_3f9c1a2b4d5e``."""
    return f"{prefix}_{uuid4().hex[:12]}"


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

    # -- booking and cancellation -------------------------------------------

    def propose_booking(
        self,
        *,
        service_id: str,
        slot_id: str,
        caller_name: str | None = None,
        phone: str | None = None,
    ) -> Proposal:
        """Create an expiring proposal for a free slot.

        Errors: ``unknown_service`` / ``unknown_slot`` (404),
        ``slot_service_mismatch`` (422) and ``slot_taken`` (409).
        """
        with self._lock:
            service = self.get_service(service_id)
            slot = self.get_slot(slot_id)
            if service_id not in slot.service_ids:
                raise unprocessable(
                    "slot_service_mismatch",
                    f"slot {slot_id!r} is for {list(slot.service_ids)!r}, not {service_id!r}",
                )
            if slot.id in self._active_booking_by_slot:
                raise conflict("slot_taken", f"slot {slot_id!r} is already booked")
            practitioner = self._practitioners_by_id[slot.practitioner_id]
            proposal = Proposal(
                proposal_id=_new_id("prop"),
                kind="book",
                slot_id=slot.id,
                caller_name=caller_name,
                phone=phone,
                summary=format_summary(service, practitioner, slot),
                expires_at=self.now() + PROPOSAL_TTL,
            )
            self._proposals[proposal.proposal_id] = proposal
            return proposal

    def confirm_booking(self, proposal_id: str) -> Booking:
        """Confirm a booking proposal; idempotent per proposal.

        Errors: ``proposal_not_found`` (404), ``wrong_proposal_kind`` (409),
        ``proposal_expired`` (410) and ``slot_taken`` (409, when another
        proposal for the same slot was confirmed first).
        """
        with self._lock:
            proposal = self._proposals.get(proposal_id)
            if proposal is None:
                raise not_found("proposal_not_found", f"no proposal with id {proposal_id!r}")
            if proposal.kind != "book":
                raise conflict(
                    "wrong_proposal_kind",
                    f"proposal {proposal_id!r} is a {proposal.kind} proposal",
                )
            confirmed = self._proposal_results.get(proposal_id)
            if confirmed is not None:
                return self._bookings_by_id[confirmed]
            if self.now() >= proposal.expires_at:
                raise gone("proposal_expired", f"proposal {proposal_id!r} has expired")
            slot_id = proposal.slot_id
            if slot_id is None:  # pragma: no cover - the model validator forbids this
                raise conflict("wrong_proposal_kind", f"proposal {proposal_id!r} has no slot")
            slot = self._slots_by_id[slot_id]
            holder = self._active_booking_by_slot.get(slot.id)
            if holder is not None:
                raise conflict("slot_taken", f"slot {slot.id!r} is already booked")
            booking = Booking(
                booking_id=_new_id("bk"),
                slot=slot,
                service=self._services_by_id[slot.service_ids[0]],
                practitioner=self._practitioners_by_id[slot.practitioner_id],
                status="booked",
                created_at=self.now(),
            )
            self._bookings_by_id[booking.booking_id] = booking
            self._active_booking_by_slot[slot.id] = booking.booking_id
            self._proposal_results[proposal_id] = booking.booking_id
            return booking

    def propose_cancellation(self, booking_id: str) -> Proposal:
        """Create an expiring proposal to cancel a booked appointment.

        Errors: ``unknown_booking`` (404) and ``already_cancelled`` (409).
        """
        with self._lock:
            booking = self.get_booking(booking_id)
            if booking.status != "booked":
                raise conflict("already_cancelled", f"booking {booking_id!r} is already cancelled")
            proposal = Proposal(
                proposal_id=_new_id("prop"),
                kind="cancel",
                booking_id=booking.booking_id,
                summary=format_cancellation_summary(booking),
                expires_at=self.now() + PROPOSAL_TTL,
            )
            self._proposals[proposal.proposal_id] = proposal
            return proposal

    def confirm_cancellation(self, booking_id: str, proposal_id: str) -> Booking:
        """Confirm a cancellation proposal; idempotent per proposal.

        Errors: ``unknown_booking`` / ``proposal_not_found`` (404),
        ``wrong_proposal_kind`` / ``proposal_booking_mismatch`` /
        ``already_cancelled`` (409) and ``proposal_expired`` (410).
        """
        with self._lock:
            booking = self.get_booking(booking_id)
            proposal = self._proposals.get(proposal_id)
            if proposal is None:
                raise not_found("proposal_not_found", f"no proposal with id {proposal_id!r}")
            if proposal.kind != "cancel":
                raise conflict(
                    "wrong_proposal_kind",
                    f"proposal {proposal_id!r} is a {proposal.kind} proposal",
                )
            if proposal.booking_id != booking.booking_id:
                raise conflict(
                    "proposal_booking_mismatch",
                    f"proposal {proposal_id!r} is not for booking {booking_id!r}",
                )
            confirmed = self._proposal_results.get(proposal_id)
            if confirmed is not None:
                return self._bookings_by_id[confirmed]
            if self.now() >= proposal.expires_at:
                raise gone("proposal_expired", f"proposal {proposal_id!r} has expired")
            if booking.status != "booked":
                raise conflict("already_cancelled", f"booking {booking_id!r} is already cancelled")
            cancelled = booking.model_copy(update={"status": "cancelled"})
            self._bookings_by_id[booking.booking_id] = cancelled
            self._active_booking_by_slot.pop(booking.slot.id, None)
            self._proposal_results[proposal_id] = booking.booking_id
            return cancelled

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
