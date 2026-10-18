"""Deterministic seed data for the Harbourview Physio mock clinic.

**Harbourview Physio is a fictional demo clinic.** The services, the four
practitioners and every slot in this module are invented for the Duplex demo;
no real clinic, clinician, address or price list is involved.

``generate(seed, today)`` is a pure function of its arguments: it never reads
the wall clock, so the same ``(seed, today)`` always produces byte-identical
data (the tests compare JSON dump hashes). The only wall-clock read in this
module is ``resolve_today``, which the store calls once at startup:

* ``CLINIC_TODAY`` (ISO ``YYYY-MM-DD``) wins when set — this is how tests and
  the eval harness pin "today";
* otherwise the current local date in ``America/Toronto`` is used.

Schedule rules (clinic-local time):

* Monday-Friday 08:00-12:00 and 13:00-18:00 (the 12:00-13:00 lunch gap is not
  bookable);
* Saturday 09:00-13:00;
* Sunday closed.

The 14-day window starts at ``today``. Slots are generated per practitioner
per day, tiling each open window back-to-back with the services that
practitioner offers — always the service used least that day (ties broken by
the seed) so every offered service appears every open day and no two slots of
one practitioner overlap. Roughly a third of the slots are then pre-booked
pseudo-randomly from the seed so the calendar looks lived-in while every
service keeps at least one free slot on every open day. The store removes
pre-booked slots from the free set; cancel a pre-booked booking and its slot
comes back.
"""

from __future__ import annotations

import os
import random
from collections.abc import Mapping
from datetime import date, datetime, time, timedelta

from clinic.models import (
    CLINIC_TZ,
    Booking,
    ClinicData,
    Practitioner,
    Service,
    Slot,
)

#: Default seed for the clinic, matching the PRD's global ``--seed`` default.
DEFAULT_SEED = 1234

#: Length of the generated slot window, in days starting at ``today``.
DAYS = 14

#: Probability that a generated slot starts out pre-booked.
PREBOOK_PROBABILITY = 0.3

#: Environment variable that pins "today" as an ISO date.
TODAY_ENV = "CLINIC_TODAY"


SERVICES: tuple[Service, ...] = (
    Service(
        id="initial_assessment",
        name="Initial Assessment",
        duration_min=60,
        price_cents=14500,
        description=(
            "A one-hour first visit: history, physical assessment and a "
            "treatment plan with a physiotherapist."
        ),
    ),
    Service(
        id="follow_up",
        name="Follow-up Treatment",
        duration_min=30,
        price_cents=8500,
        description="A half-hour treatment session for an existing plan of care.",
    ),
    Service(
        id="sports_massage",
        name="Sports Massage",
        duration_min=60,
        price_cents=12000,
        description="A one-hour deep-tissue massage focused on sport-related tightness.",
    ),
    Service(
        id="vestibular_assessment",
        name="Vestibular Assessment",
        duration_min=60,
        price_cents=17500,
        description="A one-hour assessment for dizziness, vertigo and balance concerns.",
    ),
    Service(
        id="acupuncture",
        name="Acupuncture",
        duration_min=45,
        price_cents=9500,
        description="A 45-minute acupuncture session with a registered acupuncturist.",
    ),
    Service(
        id="therapeutic_massage",
        name="Therapeutic Massage",
        duration_min=45,
        price_cents=10500,
        description="A 45-minute massage for general muscle tension and recovery.",
    ),
)

#: Four practitioners with clearly invented names.
PRACTITIONERS: tuple[Practitioner, ...] = (
    Practitioner(
        id="dana_whitfield",
        name="Dana Whitfield",
        title="Physiotherapist",
        service_ids=("initial_assessment", "follow_up", "vestibular_assessment"),
    ),
    Practitioner(
        id="marcus_bellamy",
        name="Marcus Bellamy",
        title="Registered Massage Therapist",
        service_ids=("sports_massage", "therapeutic_massage"),
    ),
    Practitioner(
        id="priya_chandrasekhar",
        name="Priya Chandrasekhar",
        title="Physiotherapist",
        service_ids=("initial_assessment", "follow_up", "vestibular_assessment"),
    ),
    Practitioner(
        id="yusuf_adeyemi",
        name="Yusuf Adeyemi",
        title="Registered Massage Therapist & Acupuncturist",
        service_ids=("acupuncture", "therapeutic_massage"),
    ),
)

_WEEKDAY_WINDOWS: tuple[tuple[time, time], ...] = (
    (time(8, 0), time(12, 0)),
    (time(13, 0), time(18, 0)),
)
_SATURDAY_WINDOWS: tuple[tuple[time, time], ...] = ((time(9, 0), time(13, 0)),)


def resolve_today(env: Mapping[str, str] | None = None) -> date:
    """Return the clinic's "today": ``CLINIC_TODAY`` when set, else the real date."""
    source = os.environ if env is None else env
    raw = source.get(TODAY_ENV, "").strip()
    if raw:
        try:
            return date.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError(f"{TODAY_ENV} must be an ISO date (YYYY-MM-DD), got {raw!r}") from exc
    return datetime.now(CLINIC_TZ).date()


def _windows_for(day: date) -> tuple[tuple[time, time], ...]:
    """Opening windows of the fictional clinic for ``day`` (empty on Sunday)."""
    if day.weekday() == 6:  # Sunday
        return ()
    if day.weekday() == 5:  # Saturday
        return _SATURDAY_WINDOWS
    return _WEEKDAY_WINDOWS


def _build_slots(
    rng: random.Random,
    first_day: date,
    services_by_id: Mapping[str, Service],
) -> list[Slot]:
    """Tile every practitioner's open windows with services, without overlap."""
    slots: list[Slot] = []
    for offset in range(DAYS):
        day = first_day + timedelta(days=offset)
        windows = _windows_for(day)
        if not windows:
            continue
        for practitioner in PRACTITIONERS:
            offered = [services_by_id[service_id] for service_id in practitioner.service_ids]
            usage: dict[str, int] = {service.id: 0 for service in offered}
            for window_start, window_end in windows:
                closes = datetime.combine(day, window_end, tzinfo=CLINIC_TZ)
                cursor = datetime.combine(day, window_start, tzinfo=CLINIC_TZ)
                while True:
                    fits = [
                        service
                        for service in offered
                        if cursor + timedelta(minutes=service.duration_min) <= closes
                    ]
                    if not fits:
                        break
                    lowest = min(usage[service.id] for service in fits)
                    candidates = [service for service in fits if usage[service.id] == lowest]
                    service = rng.choice(candidates)
                    usage[service.id] += 1
                    end = cursor + timedelta(minutes=service.duration_min)
                    slots.append(
                        Slot(
                            id=f"slot_{practitioner.id}_{day:%Y%m%d}_{cursor:%H%M}",
                            practitioner_id=practitioner.id,
                            service_ids=(service.id,),
                            start=cursor,
                            end=end,
                        )
                    )
                    cursor = end
    slots.sort(key=lambda slot: (slot.start, slot.practitioner_id))
    return slots


def _prebook(
    rng: random.Random,
    first_day: date,
    slots: list[Slot],
    services_by_id: Mapping[str, Service],
    practitioners_by_id: Mapping[str, Practitioner],
) -> tuple[Booking, ...]:
    """Hold back a seeded subset of slots as existing bookings.

    Every ``(day, service)`` group keeps at least one free slot, so the tests
    (and the agent) always have something bookable for every service every
    open day.
    """
    booked: dict[str, bool] = {slot.id: rng.random() < PREBOOK_PROBABILITY for slot in slots}

    by_day_service: dict[tuple[date, str], list[Slot]] = {}
    for slot in slots:
        by_day_service.setdefault((slot.start.date(), slot.service_ids[0]), []).append(slot)
    for key in sorted(by_day_service, key=lambda item: (item[0], item[1])):
        group = by_day_service[key]
        if all(booked[slot.id] for slot in group):
            booked[group[0].id] = False

    created_at = datetime.combine(first_day, time(7, 30), tzinfo=CLINIC_TZ)
    bookings: list[Booking] = []
    for slot in slots:
        if not booked[slot.id]:
            continue
        bookings.append(
            Booking(
                booking_id=f"bk_seed_{len(bookings) + 1:04d}",
                slot=slot,
                service=services_by_id[slot.service_ids[0]],
                practitioner=practitioners_by_id[slot.practitioner_id],
                status="booked",
                created_at=created_at,
            )
        )
    return tuple(bookings)


def generate(seed: int = DEFAULT_SEED, today: date | None = None) -> ClinicData:
    """Build the complete fictional clinic for ``(seed, today)``.

    Pure function of its arguments (``today`` defaults to :func:`resolve_today`
    when omitted): tests assert two calls with the same arguments produce the
    same JSON serialisation, byte for byte.
    """
    if today is None:
        today = resolve_today()
    rng = random.Random(seed)
    services_by_id = {service.id: service for service in SERVICES}
    practitioners_by_id = {practitioner.id: practitioner for practitioner in PRACTITIONERS}
    slots = _build_slots(rng, today, services_by_id)
    bookings = _prebook(rng, today, slots, services_by_id, practitioners_by_id)
    return ClinicData(
        seed=seed,
        today=today,
        services=SERVICES,
        practitioners=PRACTITIONERS,
        slots=tuple(slots),
        bookings=bookings,
    )
